from collections.abc import Sequence
from typing import Any

import httpx2
import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatResult
from pydantic import Field

from openmfp_copilot.agent.graph import AgentToolCall, CopilotAgent
from openmfp_copilot.agent.retriever import DocumentChunkRetriever
from openmfp_copilot.ask.service import MAX_TOOL_ROUNDS, AnswerUnavailableError
from openmfp_copilot.documents.readme import ReadmeReader
from openmfp_copilot.github.client import GitHubClient
from openmfp_copilot.libraries.models import Organization
from openmfp_copilot.libraries.repository import KNOWN_LIBRARIES
from tests.fakes import FakeSearch, chunk_match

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
) -> CopilotAgent:
    served = readme or httpx2.Response(200, text="# Portal\n")
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: served))
    return CopilotAgent(
        model=model,
        retriever=DocumentChunkRetriever(search=search, k=8),
        readmes=ReadmeReader(GitHubClient(http), KNOWN_LIBRARIES),
        libraries=KNOWN_LIBRARIES,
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
