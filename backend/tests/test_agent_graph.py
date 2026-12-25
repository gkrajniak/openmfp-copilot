import asyncio
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

import anyio
import httpx2
import pytest
from anthropic import AsyncAnthropic
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatResult
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field, PostgresDsn, SecretStr

from pm_copilot.account.gateway import AccountAccess, AccountGateway
from pm_copilot.agent.checkpoints import postgres_checkpoints
from pm_copilot.agent.graph import (
    AgentEvent,
    AgentSources,
    AgentThread,
    AgentToolCall,
    ConversationNotFoundError,
    CopilotAgent,
    create_chat_model,
    create_chat_models,
)
from pm_copilot.agent.retriever import DocumentChunkRetriever
from pm_copilot.ask.models import TextDelta
from pm_copilot.ask.service import MAX_TOOL_ROUNDS, AnswerUnavailableError
from pm_copilot.config import CLAUDE_MODELS, ClaudeModel, PromptCacheTtl, Settings
from pm_copilot.documents.readme import ReadmeReader
from pm_copilot.documents.repository import ChunkMatch
from pm_copilot.github.client import GitHubClient
from pm_copilot.libraries.models import Organization
from pm_copilot.libraries.repository import KNOWN_LIBRARIES
from pm_copilot.observability import untraced_langfuse
from tests.fakes import FakeSearch, LangfuseSpans, chunk_match

pytestmark = pytest.mark.anyio


class FakeToolCallingModel(FakeMessagesListChatModel):
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> FakeToolCallingModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        return super()._generate(messages, stop, run_manager, **kwargs)


def tool_call(name: str, args: dict[str, Any], call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def agent(
    model: FakeToolCallingModel,
    search: FakeSearch,
    readme: httpx2.Response | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    summary_trigger_tokens: int = 20_000,
    summary_keep_tokens: int = 6_000,
    tracing: LangfuseSpans | None = None,
    model_choices: dict[ClaudeModel, FakeToolCallingModel] | None = None,
    gateway: httpx2.MockTransport | None = None,
) -> CopilotAgent:
    served = readme or httpx2.Response(200, text="# Portal\n")
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: served))
    gateway_http = httpx2.AsyncClient(transport=gateway or httpx2.MockTransport(no_gateway))
    return CopilotAgent(
        model=model,
        retriever=DocumentChunkRetriever(search=search, k=8),
        readmes=ReadmeReader(GitHubClient(http), KNOWN_LIBRARIES),
        libraries=KNOWN_LIBRARIES,
        checkpointer=checkpointer or InMemorySaver(),
        summary_trigger_tokens=summary_trigger_tokens,
        summary_keep_tokens=summary_keep_tokens,
        prompt_cache_ttl="5m",
        langfuse=tracing.langfuse if tracing else untraced_langfuse(),
        callbacks=[CallbackHandler(public_key=tracing.public_key)] if tracing else [],
        model_choices=model_choices,
        account_gateway=AccountGateway(gateway_http, GATEWAY_URL),
    )


GATEWAY_URL = "https://pm.example/gateway/api/clusters/{kcp_path}/graphql"
TOKEN = "portal-id-token"
ACCOUNT = AccountAccess(SecretStr(TOKEN), "root:orgs:sub:a1")


def no_gateway(request: httpx2.Request) -> httpx2.Response:
    raise AssertionError(f"unexpected gateway request {request.url}")


@dataclass
class FakeAccountGateway:
    response: httpx2.Response = field(
        default_factory=lambda: httpx2.Response(
            200,
            json={
                "data": {
                    "ui_platform_mesh_io": {
                        "v1alpha1": {
                            "ContentConfigurations": {
                                "items": [{"metadata": {"name": "httpbin"}, "status": None}]
                            }
                        }
                    }
                }
            },
        )
    )
    requests: list[httpx2.Request] = field(default_factory=list)

    def transport(self) -> httpx2.MockTransport:
        def handle(request: httpx2.Request) -> httpx2.Response:
            self.requests.append(request)
            return self.response

        return httpx2.MockTransport(handle)


def list_account_content_then(answer: str) -> FakeToolCallingModel:
    return FakeToolCallingModel(
        responses=[tool_call("list_account_content", {}), AIMessage(content=answer)]
    )


REQUIREMENTS = chunk_match("portal-ui-lib", "Requirements", "Node.js 22", chunk_index=10)


async def test_agent_answers_from_the_documentation_retrieved_up_front() -> None:
    model = FakeToolCallingModel(responses=[AIMessage(content="Node.js 22.")])
    search = FakeSearch(matches=[REQUIREMENTS])

    answer = await agent(model, search).ask("Which Node.js version?")

    assert answer.answer == "Node.js 22."
    assert answer.tool_calls == []
    assert [document.id for document in answer.sources] == ["openmfp/portal-ui-lib/README#10"]
    assert search.calls == [("Which Node.js version?", 8)]
    [first_call] = model.calls
    question = next(m for m in first_call if isinstance(m, HumanMessage))
    assert question.content == (
        "<documentation>\n"
        '<document source="openmfp/portal-ui-lib/README">\n'
        "openmfp/portal-ui-lib > Requirements\n\nNode.js 22\n</document>\n"
        "</documentation>\n\n"
        "Which Node.js version?"
    )
    assert "with the search_docs tool" in str(first_call[0].content)


async def test_agent_searches_again_and_sends_the_excerpts_back_to_the_model() -> None:
    model = FakeToolCallingModel(
        responses=[
            tool_call("search_docs", {"query": "build openmfp portal-server-lib"}),
            AIMessage(content="Run npm run build."),
        ]
    )
    build = chunk_match("portal-server-lib", "Build", "npm run build", chunk_index=4)
    search = FakeSearch(matches=[build])

    answer = await agent(model, search).ask("How do I build both server libraries?")

    assert answer.answer == "Run npm run build."
    assert answer.tool_calls == [
        AgentToolCall("search_docs", {"query": "build openmfp portal-server-lib"})
    ]
    assert search.calls[1] == ("build openmfp portal-server-lib", 8)
    tool_result = next(m for m in model.calls[1] if isinstance(m, ToolMessage))
    assert tool_result.content == (
        '<document source="openmfp/portal-server-lib/README">\n'
        "openmfp/portal-server-lib > Build\n\nnpm run build\n</document>"
    )


async def test_agent_reports_tool_errors_to_the_model_and_continues() -> None:
    model = FakeToolCallingModel(
        responses=[
            tool_call("get_readme", {"organization": "platform-mesh", "name": "webcomponents"}),
            AIMessage(content="That repository is not covered."),
        ]
    )

    answer = await agent(model, FakeSearch()).ask("What is in platform-mesh/webcomponents?")

    assert answer.answer == "That repository is not covered."
    tool_result = next(m for m in model.calls[1] if isinstance(m, ToolMessage))
    assert tool_result.content == (
        "'platform-mesh/webcomponents' is not a repository the copilot covers"
    )


async def test_agent_reads_a_readme_with_the_get_readme_tool() -> None:
    model = FakeToolCallingModel(
        responses=[
            tool_call("get_readme", {"organization": Organization.PLATFORM_MESH, "name": "portal"}),
            AIMessage(content="It is the Platform Mesh portal."),
        ]
    )

    await agent(model, FakeSearch(), httpx2.Response(200, text="# Platform Mesh Portal\n")).ask(
        "What is platform-mesh/portal?"
    )

    tool_result = next(m for m in model.calls[1] if isinstance(m, ToolMessage))
    assert tool_result.content == "# Platform Mesh Portal\n"


async def test_agent_reads_a_docs_file_with_the_get_document_tool() -> None:
    model = FakeToolCallingModel(
        responses=[
            tool_call(
                "get_document",
                {
                    "organization": Organization.OPENMFP,
                    "name": "portal-ui-lib",
                    "path": "docs/readme-local-setup.md",
                },
            ),
            AIMessage(content="Turn on the development mode."),
        ]
    )

    await agent(
        model, FakeSearch(), httpx2.Response(200, text="# Local extension development\n")
    ).ask("How do I develop locally?")

    tool_result = next(m for m in model.calls[1] if isinstance(m, ToolMessage))
    assert tool_result.content == "# Local extension development\n"


async def test_agent_reports_a_path_outside_the_docs_folder_to_the_model() -> None:
    model = FakeToolCallingModel(
        responses=[
            tool_call(
                "get_document",
                {"organization": "openmfp", "name": "portal", "path": "AGENTS.md"},
            ),
            AIMessage(content="I cannot read that file."),
        ]
    )

    await agent(model, FakeSearch()).ask("What is in AGENTS.md?")

    tool_result = next(m for m in model.calls[1] if isinstance(m, ToolMessage))
    assert str(tool_result.content).startswith("'AGENTS.md' is not a docs/ file")


async def test_agent_answers_without_documentation_when_retrieval_fails() -> None:
    model = FakeToolCallingModel(responses=[AIMessage(content="I could not read the docs.")])

    answer = await agent(model, FakeSearch(error=OSError("connection refused"))).ask("Node?")

    assert answer.sources == []
    question = next(m for m in model.calls[0] if isinstance(m, HumanMessage))
    assert question.content == "Node?"


async def test_agent_gives_up_when_the_model_keeps_calling_tools() -> None:
    model = FakeToolCallingModel(responses=[tool_call("search_docs", {"query": "build"})])

    with pytest.raises(AnswerUnavailableError, match="too many tool calls"):
        await agent(model, FakeSearch()).ask("How do I build it?")

    assert len(model.calls) == MAX_TOOL_ROUNDS + 1


async def test_agent_raises_when_claude_refuses() -> None:
    refusal = AIMessage(content="", response_metadata={"stop_reason": "refusal"})
    model = FakeToolCallingModel(responses=[refusal])

    with pytest.raises(AnswerUnavailableError, match="refusal"):
        await agent(model, FakeSearch()).ask("Something unsafe")


def contents(messages: list[BaseMessage]) -> list[tuple[str, Any]]:
    return [(message.type, message.content) for message in messages[1:]]


async def test_agent_starts_a_new_conversation_without_a_thread_id() -> None:
    model = FakeToolCallingModel(
        responses=[AIMessage(content="Node.js 22."), AIMessage(content="Node.js 22.")]
    )
    copilot = agent(model, FakeSearch())

    first = await copilot.ask("Which Node.js version?")
    second = await copilot.ask("Which Node.js version?")

    assert isinstance(first.thread_id, UUID)
    assert first.thread_id != second.thread_id
    assert contents(model.calls[1]) == [("human", "Which Node.js version?")]


async def test_agent_sends_the_earlier_turns_of_the_thread_to_the_model() -> None:
    model = FakeToolCallingModel(
        responses=[
            tool_call("search_docs", {"query": "portal-ui-lib requirements"}),
            AIMessage(content="Node.js 22."),
            AIMessage(content="Use nvm install 22."),
        ]
    )
    copilot = agent(model, FakeSearch())

    first = await copilot.ask("Which Node.js version?")
    second = await copilot.ask("How do I install it?", first.thread_id)

    assert second.thread_id == first.thread_id
    assert second.answer == "Use nvm install 22."
    assert second.tool_calls == []
    assert [message.type for message in model.calls[2][1:]] == [
        "human",
        "ai",
        "tool",
        "ai",
        "human",
    ]
    assert contents(model.calls[2])[-2:] == [
        ("ai", "Node.js 22."),
        ("human", "How do I install it?"),
    ]


async def test_agent_rejects_a_thread_id_it_did_not_create() -> None:
    model = FakeToolCallingModel(responses=[AIMessage(content="Node.js 22.")])
    unknown = uuid4()

    with pytest.raises(ConversationNotFoundError, match=str(unknown)):
        await agent(model, FakeSearch()).ask("Which Node.js version?", unknown)

    assert model.calls == []


async def test_agent_forgets_a_turn_without_an_answer() -> None:
    refusal = AIMessage(content="", response_metadata={"stop_reason": "refusal"})
    model = FakeToolCallingModel(
        responses=[
            AIMessage(content="Node.js 22."),
            tool_call("search_docs", {"query": "something unsafe"}),
            refusal,
            AIMessage(content="Use nvm install 22."),
        ]
    )
    copilot = agent(model, FakeSearch())
    first = await copilot.ask("Which Node.js version?")

    with pytest.raises(AnswerUnavailableError, match="refusal"):
        await copilot.ask("Something unsafe", first.thread_id)
    await copilot.ask("How do I install it?", first.thread_id)

    assert contents(model.calls[3]) == [
        ("human", "Which Node.js version?"),
        ("ai", "Node.js 22."),
        ("human", "How do I install it?"),
    ]


async def test_agent_forgets_a_turn_that_hit_the_tool_call_limit() -> None:
    looping = [
        tool_call("search_docs", {"query": "build"}, f"call_{n}")
        for n in range(MAX_TOOL_ROUNDS + 1)
    ]
    model = FakeToolCallingModel(
        responses=[
            AIMessage(content="Node.js 22."),
            *looping,
            AIMessage(content="Run npm run build."),
        ]
    )
    copilot = agent(model, FakeSearch())
    first = await copilot.ask("Which Node.js version?")

    with pytest.raises(AnswerUnavailableError, match="too many tool calls"):
        await copilot.ask("How do I build it?", first.thread_id)
    await copilot.ask("How do I build it?", first.thread_id)

    assert contents(model.calls[-1]) == [
        ("human", "Which Node.js version?"),
        ("ai", "Node.js 22."),
        ("human", "How do I build it?"),
    ]


async def test_agent_keeps_conversations_in_postgres_across_restarts(
    test_database_url: str,
) -> None:
    model = FakeToolCallingModel(
        responses=[AIMessage(content="Node.js 22."), AIMessage(content="Use nvm install 22.")]
    )
    database_url = PostgresDsn(test_database_url)

    async with postgres_checkpoints(database_url) as checkpointer:
        first = await agent(model, FakeSearch(), checkpointer=checkpointer).ask(
            "Which Node.js version?"
        )
    async with postgres_checkpoints(database_url) as checkpointer:
        try:
            await agent(model, FakeSearch(), checkpointer=checkpointer).ask(
                "How do I install it?", first.thread_id
            )
        finally:
            await checkpointer.adelete_thread(str(first.thread_id))

    assert contents(model.calls[1]) == [
        ("human", "Which Node.js version?"),
        ("ai", "Node.js 22."),
        ("human", "How do I install it?"),
    ]


LONG_ANSWER = "Node.js 22 is required. " * 25
SUMMARY = "## Goal\nSet up portal-ui-lib.\n\n## Facts given\nNode.js 22."


async def test_agent_summarizes_older_turns_and_keeps_the_newest_verbatim() -> None:
    model = FakeToolCallingModel(
        responses=[
            AIMessage(content=LONG_ANSWER),
            AIMessage(content=LONG_ANSWER),
            AIMessage(content=SUMMARY),
            AIMessage(content="npm 10."),
        ]
    )
    copilot = agent(model, FakeSearch(), summary_trigger_tokens=250, summary_keep_tokens=100)

    first = await copilot.ask("Which Node.js version?")
    await copilot.ask("How do I install it?", first.thread_id)
    third = await copilot.ask("Which npm version?", first.thread_id)

    assert third.answer == "npm 10."
    [summary_request] = model.calls[2]
    assert "## Actions taken" in str(summary_request.content)
    assert "Which Node.js version?" in str(summary_request.content)
    assert "How do I install it?" in str(summary_request.content)
    assert contents(model.calls[3]) == [
        ("human", f"Here is a summary of the conversation to date:\n\n{SUMMARY}"),
        ("human", "Which npm version?"),
    ]


async def test_agent_continues_a_turn_whose_question_was_summarized() -> None:
    readme = chunk_match("portal-ui-lib", "Requirements", "Node.js 22. " * 100, chunk_index=10)
    model = FakeToolCallingModel(
        responses=[
            tool_call("search_docs", {"query": "portal-ui-lib requirements"}),
            AIMessage(content=SUMMARY),
            AIMessage(content="Node.js 22."),
        ]
    )
    copilot = agent(
        model, FakeSearch(matches=[readme]), summary_trigger_tokens=250, summary_keep_tokens=100
    )

    answer = await copilot.ask("Which Node.js version?")

    assert answer.answer == "Node.js 22."
    assert answer.tool_calls == [
        AgentToolCall("search_docs", {"query": "portal-ui-lib requirements"})
    ]
    assert [message.type for message in model.calls[2][1:]] == ["human", "ai", "tool"]
    assert str(model.calls[2][1].content).startswith("Here is a summary")


async def collect(
    copilot: CopilotAgent, question: str, thread_id: UUID | None = None
) -> list[AgentEvent]:
    return [event async for event in copilot.stream(question, thread_id)]


@dataclass
class HangingToolSearch(FakeSearch):
    tool_started: asyncio.Event = field(default_factory=asyncio.Event)

    async def search(self, question: str, limit: int | None) -> list[ChunkMatch]:
        if len(self.calls) == 1:
            self.calls.append((question, limit))
            self.tool_started.set()
            await asyncio.Event().wait()
        return await super().search(question, limit)


async def stop_during_tool_call(
    copilot: CopilotAgent, search: HangingToolSearch
) -> list[AgentEvent]:
    events: list[AgentEvent] = []

    async def consume() -> None:
        async for event in copilot.stream("Which Node.js version?"):
            events.append(event)

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(consume)
        await search.tool_started.wait()
        tasks.cancel_scope.cancel()
    return events


async def test_agent_streams_the_thread_sources_tool_calls_and_text() -> None:
    model = FakeToolCallingModel(
        responses=[
            tool_call("search_docs", {"query": "portal-ui-lib requirements"}),
            AIMessage(content="Node.js 22."),
        ]
    )

    events = await collect(
        agent(model, FakeSearch(matches=[REQUIREMENTS])), "Which Node.js version?"
    )

    [thread, sources, *rest] = events
    assert isinstance(thread, AgentThread)
    assert isinstance(sources, AgentSources)
    assert [document.id for document in sources.documents] == ["openmfp/portal-ui-lib/README#10"]
    assert rest == [
        AgentToolCall("search_docs", {"query": "portal-ui-lib requirements"}),
        TextDelta("Node.js 22."),
    ]


async def test_agent_streams_follow_ups_in_the_same_thread() -> None:
    model = FakeToolCallingModel(
        responses=[AIMessage(content="Node.js 22."), AIMessage(content="Use nvm install 22.")]
    )
    copilot = agent(model, FakeSearch())

    [first, *_] = await collect(copilot, "Which Node.js version?")
    assert isinstance(first, AgentThread)
    events = await collect(copilot, "How do I install it?", first.thread_id)

    assert events[0] == AgentThread(first.thread_id)
    assert events[-1] == TextDelta("Use nvm install 22.")
    assert contents(model.calls[1]) == [
        ("human", "Which Node.js version?"),
        ("ai", "Node.js 22."),
        ("human", "How do I install it?"),
    ]


async def test_agent_stream_rejects_a_thread_id_it_did_not_create() -> None:
    model = FakeToolCallingModel(responses=[AIMessage(content="Node.js 22.")])

    with pytest.raises(ConversationNotFoundError):
        await collect(agent(model, FakeSearch()), "Which Node.js version?", uuid4())

    assert model.calls == []


async def test_agent_stream_forgets_a_refused_turn() -> None:
    refusal = AIMessage(content="", response_metadata={"stop_reason": "refusal"})
    model = FakeToolCallingModel(
        responses=[AIMessage(content="Node.js 22."), refusal, AIMessage(content="Use nvm.")]
    )
    copilot = agent(model, FakeSearch())
    first = await copilot.ask("Which Node.js version?")

    with pytest.raises(AnswerUnavailableError, match="refusal"):
        await collect(copilot, "Something unsafe", first.thread_id)
    await copilot.ask("How do I install it?", first.thread_id)

    assert contents(model.calls[2]) == [
        ("human", "Which Node.js version?"),
        ("ai", "Node.js 22."),
        ("human", "How do I install it?"),
    ]


async def test_agent_keeps_the_streamed_text_when_the_answer_is_stopped() -> None:
    searching = AIMessage(
        content="Let me check the requirements.",
        tool_calls=[{"name": "search_docs", "args": {"query": "requirements"}, "id": "call_1"}],
    )
    model = FakeToolCallingModel(responses=[searching, AIMessage(content="Use nvm.")])
    search = HangingToolSearch()
    copilot = agent(model, search)

    events = await stop_during_tool_call(copilot, search)
    thread = events[0]
    assert isinstance(thread, AgentThread)
    assert TextDelta("Let me check the requirements.") in events
    await copilot.ask("How do I install it?", thread.thread_id)

    assert contents(model.calls[1]) == [
        ("human", "Which Node.js version?"),
        ("ai", "Let me check the requirements."),
        ("human", "How do I install it?"),
    ]


async def test_agent_forgets_a_stopped_turn_without_text() -> None:
    model = FakeToolCallingModel(
        responses=[
            tool_call("search_docs", {"query": "requirements"}),
            AIMessage(content="Use nvm."),
        ]
    )
    search = HangingToolSearch()
    copilot = agent(model, search)

    events = await stop_during_tool_call(copilot, search)
    thread = events[0]
    assert isinstance(thread, AgentThread)
    await copilot.ask("How do I install it?", thread.thread_id)

    assert contents(model.calls[1]) == [("human", "How do I install it?")]


async def test_agent_traces_each_answer_in_the_session_of_its_thread(
    langfuse_capture: LangfuseSpans,
) -> None:
    model = FakeToolCallingModel(
        responses=[AIMessage(content="Node.js 22."), AIMessage(content="Use nvm.")]
    )
    copilot = agent(model, FakeSearch(matches=[REQUIREMENTS]), tracing=langfuse_capture)

    first = await copilot.ask("Which Node.js version?")
    await copilot.ask("How do I install it?", first.thread_id)

    roots = [span for span in langfuse_capture.finished() if span.name == "answer-question"]
    assert [
        (
            span.attributes["langfuse.observation.input"],
            span.attributes["langfuse.observation.output"],
            span.attributes["session.id"],
        )
        for span in roots
        if span.attributes is not None
    ] == [
        ("Which Node.js version?", "Node.js 22.", str(first.thread_id)),
        ("How do I install it?", "Use nvm.", str(first.thread_id)),
    ]


async def test_agent_traces_the_retrieval_and_the_model_call_below_the_answer(
    langfuse_capture: LangfuseSpans,
) -> None:
    model = FakeToolCallingModel(responses=[AIMessage(content="Node.js 22.")])

    await agent(model, FakeSearch(matches=[REQUIREMENTS]), tracing=langfuse_capture).ask(
        "Which Node.js version?"
    )

    spans = langfuse_capture.finished()
    root = langfuse_capture.named("answer-question")
    types = {
        span.attributes["langfuse.observation.type"]
        for span in spans
        if span.attributes is not None and span.context.trace_id == root.context.trace_id
    }
    assert {"retriever", "generation"} <= types


async def test_agent_traces_the_streamed_answer_text(langfuse_capture: LangfuseSpans) -> None:
    model = FakeToolCallingModel(responses=[AIMessage(content="Node.js 22.")])

    await collect(
        agent(model, FakeSearch(matches=[REQUIREMENTS]), tracing=langfuse_capture),
        "Which Node.js version?",
    )

    root = langfuse_capture.named("answer-question")
    assert root.attributes is not None
    assert root.attributes["langfuse.observation.output"] == "Node.js 22."
    assert root.attributes["langfuse.observation.metadata.streaming"] == "true"


def test_chat_model_uses_a_client_without_sdk_spans(settings: Settings) -> None:
    client = AsyncAnthropic(api_key="test-key")

    model = create_chat_model(settings, client)

    assert isinstance(model.async_client, AsyncAnthropic)
    assert model.async_client.open_telemetry["traces"]["enabled"] is False


def claude_message(text: str) -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }


@pytest.mark.parametrize("ttl", ["5m", "1h"])
async def test_agent_marks_the_system_prompt_tools_and_conversation_for_caching(
    settings: Settings, ttl: PromptCacheTtl
) -> None:
    requests: list[dict[str, Any]] = []

    def claude_api(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json=claude_message("Node.js 22."))

    client = AsyncAnthropic(
        api_key="test-key",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(claude_api)),
    )
    model = create_chat_model(settings, client)
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: httpx2.Response(404)))
    copilot = CopilotAgent(
        model=model,
        retriever=DocumentChunkRetriever(search=FakeSearch(matches=[REQUIREMENTS]), k=8),
        readmes=ReadmeReader(GitHubClient(http), KNOWN_LIBRARIES),
        libraries=KNOWN_LIBRARIES,
        checkpointer=InMemorySaver(),
        summary_trigger_tokens=20_000,
        prompt_cache_ttl=ttl,
        langfuse=untraced_langfuse(),
        callbacks=[],
    )

    await copilot.ask("Which Node.js version?")

    [body] = requests
    assert body["cache_control"] == {"type": "ephemeral", "ttl": ttl}
    assert body["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": ttl}
    assert body["tools"][-1]["cache_control"] == {"type": "ephemeral", "ttl": ttl}


async def test_agent_answers_with_the_model_the_question_names() -> None:
    default = FakeToolCallingModel(responses=[AIMessage(content="From Haiku.")])
    sonnet = FakeToolCallingModel(
        responses=[
            tool_call("search_docs", {"query": "node version"}),
            AIMessage(content="From Sonnet."),
        ]
    )
    copilot = agent(
        default, FakeSearch(matches=[REQUIREMENTS]), model_choices={"claude-sonnet-5-5": sonnet}
    )

    answer = await copilot.ask("Which Node.js version?", model="claude-sonnet-5-5")

    assert answer.answer == "From Sonnet."
    assert len(sonnet.calls) == 2
    assert default.calls == []


async def test_agent_switches_models_within_one_conversation() -> None:
    default = FakeToolCallingModel(responses=[AIMessage(content="Node.js 22.")])
    sonnet = FakeToolCallingModel(responses=[AIMessage(content="Use nvm.")])
    copilot = agent(default, FakeSearch(matches=[]), model_choices={"claude-sonnet-5-5": sonnet})

    first = await copilot.ask("Which Node.js version?")
    second = await copilot.ask("How do I install it?", first.thread_id, model="claude-sonnet-5-5")

    assert second.answer == "Use nvm."
    [sonnet_call] = sonnet.calls
    assert contents(sonnet_call) == [
        ("human", "Which Node.js version?"),
        ("ai", "Node.js 22."),
        ("human", "How do I install it?"),
    ]


async def test_agent_streams_with_the_model_the_question_names() -> None:
    default = FakeToolCallingModel(responses=[AIMessage(content="From Haiku.")])
    opus = FakeToolCallingModel(responses=[AIMessage(content="From Opus.")])
    copilot = agent(default, FakeSearch(matches=[]), model_choices={"claude-opus-5-5": opus})

    events = [
        event async for event in copilot.stream("Which Node.js version?", model="claude-opus-5-5")
    ]

    assert "".join(event.text for event in events if isinstance(event, TextDelta)) == "From Opus."
    assert default.calls == []


def test_chat_models_cover_every_allowed_model(settings: Settings) -> None:
    models = create_chat_models(settings, AsyncAnthropic(api_key="test-key"))

    assert list(models) == list(CLAUDE_MODELS)
    assert [model.model for model in models.values()] == list(CLAUDE_MODELS)


async def test_agent_sends_the_requested_model_to_claude_and_still_caches(
    settings: Settings,
) -> None:
    requests: list[dict[str, Any]] = []

    def claude_api(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json=claude_message("Node.js 22."))

    client = AsyncAnthropic(
        api_key="test-key",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(claude_api)),
    )
    models = create_chat_models(settings, client)
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: httpx2.Response(404)))
    copilot = CopilotAgent(
        model=models[settings.anthropic_model],
        retriever=DocumentChunkRetriever(search=FakeSearch(matches=[REQUIREMENTS]), k=8),
        readmes=ReadmeReader(GitHubClient(http), KNOWN_LIBRARIES),
        libraries=KNOWN_LIBRARIES,
        checkpointer=InMemorySaver(),
        summary_trigger_tokens=20_000,
        prompt_cache_ttl="5m",
        langfuse=untraced_langfuse(),
        callbacks=[],
        model_choices=models,
    )

    await copilot.ask("Which Node.js version?")
    await copilot.ask("Which Node.js version?", model="claude-fable-5-2")

    assert [body["model"] for body in requests] == ["claude-haiku-5-5", "claude-fable-5-2"]
    assert requests[1]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}


LONG_THINKING_ANSWER = "Node.js 22. " * 40


def claude_api_with_thinking(
    requests: list[httpx2.Request],
) -> Callable[[httpx2.Request], httpx2.Response]:
    def answer(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        body = json.loads(request.content)
        if "You are summarizing" in json.dumps(body["messages"]):
            return httpx2.Response(200, json=claude_message(SUMMARY))
        message = claude_message(LONG_THINKING_ANSWER)
        message["content"].insert(0, {"type": "thinking", "thinking": "", "signature": "sig"})
        return httpx2.Response(200, json=message)

    return answer


@pytest.mark.parametrize("model_name", CLAUDE_MODELS)
async def test_agent_drops_thinking_blocks_outdated_by_history_edits(
    settings: Settings, model_name: ClaudeModel
) -> None:
    requests: list[httpx2.Request] = []
    client = AsyncAnthropic(
        api_key="test-key",
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(claude_api_with_thinking(requests))
        ),
    )
    models = create_chat_models(settings, client)
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: httpx2.Response(404)))
    copilot = CopilotAgent(
        model=models[settings.anthropic_model],
        retriever=DocumentChunkRetriever(search=FakeSearch(matches=[]), k=8),
        readmes=ReadmeReader(GitHubClient(http), KNOWN_LIBRARIES),
        libraries=KNOWN_LIBRARIES,
        checkpointer=InMemorySaver(),
        summary_trigger_tokens=300,
        summary_keep_tokens=200,
        prompt_cache_ttl="5m",
        langfuse=untraced_langfuse(),
        callbacks=[],
        model_choices=models,
    )

    first = await copilot.ask("Which Node.js version?", model=model_name)
    await copilot.ask("How do I install it?", first.thread_id, model=model_name)
    third = await copilot.ask("Which npm version?", first.thread_id, model=model_name)

    assert third.answer == LONG_THINKING_ANSWER
    bodies = [json.loads(request.content) for request in requests]
    after_summary = bodies[-1]
    assert after_summary["model"] == model_name
    summary, kept_answer, question = after_summary["messages"]
    assert "Here is a summary" in json.dumps(summary)
    assert kept_answer["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig"}
    assert question["content"] == "Which npm version?"
    for request, body in zip(requests, bodies, strict=True):
        assert body["thinking"] == {
            "type": "adaptive",
            "block_binding": {"prefix_mismatch_behavior": "drop_block"},
        }
        assert "thinking-binding-controls-2026-08-01" in request.headers["anthropic-beta"]


async def test_agent_lists_the_open_account_with_the_user_token() -> None:
    gateway = FakeAccountGateway()
    model = list_account_content_then("It has httpbin.")

    answer = await agent(model, FakeSearch(), gateway=gateway.transport()).ask(
        "What is in this account?", account=ACCOUNT
    )

    assert answer.answer == "It has httpbin."
    [request] = gateway.requests
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert "root:orgs:sub:a1" in str(request.url)
    tool_result = next(m for m in model.calls[1] if isinstance(m, ToolMessage))
    assert tool_result.content == (
        "ContentConfigurations in the workspace root:orgs:sub:a1:\n- httpbin: no conditions yet"
    )


async def test_agent_streams_with_the_open_account() -> None:
    gateway = FakeAccountGateway()
    model = list_account_content_then("It has httpbin.")
    copilot = agent(model, FakeSearch(), gateway=gateway.transport())

    events = [event async for event in copilot.stream("What is in a1?", account=ACCOUNT)]

    assert AgentToolCall(name="list_account_content", args={}) in events
    assert len(gateway.requests) == 1


async def test_agent_tells_the_model_when_no_account_is_open() -> None:
    model = list_account_content_then("Open the assistant on an account page.")

    await agent(model, FakeSearch()).ask("What is in this account?")

    tool_result = next(m for m in model.calls[1] if isinstance(m, ToolMessage))
    assert "No Platform Mesh account is open" in str(tool_result.content)


async def test_agent_tells_the_model_when_the_gateway_refuses_the_token() -> None:
    gateway = FakeAccountGateway(httpx2.Response(403))
    model = list_account_content_then("You may not read it.")

    await agent(model, FakeSearch(), gateway=gateway.transport()).ask(
        "What is in this account?", account=ACCOUNT
    )

    tool_result = next(m for m in model.calls[1] if isinstance(m, ToolMessage))
    assert "may not read this account" in str(tool_result.content)


async def test_agent_keeps_the_token_out_of_the_conversation_and_the_traces(
    langfuse_capture: LangfuseSpans,
) -> None:
    checkpointer = InMemorySaver()
    model = list_account_content_then("It has httpbin.")
    copilot = agent(
        model,
        FakeSearch(),
        checkpointer=checkpointer,
        tracing=langfuse_capture,
        gateway=FakeAccountGateway().transport(),
    )

    answer = await copilot.ask("What is in this account?", account=ACCOUNT)

    saved = await checkpointer.aget_tuple({"configurable": {"thread_id": str(answer.thread_id)}})
    assert saved is not None
    assert TOKEN not in repr(saved)
    spans = langfuse_capture.finished()
    assert "list_account_content" in {span.name for span in spans}
    traced = [str(span.attributes) for span in spans]
    assert not [attributes for attributes in traced if TOKEN in attributes]
