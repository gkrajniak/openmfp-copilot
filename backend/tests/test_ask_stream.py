from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Self

import anthropic
import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from openmfp_copilot.api.dependencies import get_anthropic_client
from openmfp_copilot.ask.service import MAX_TOOL_ROUNDS
from tests.fakes import (
    STANDALONE_QUESTION,
    FakeClient,
    FakeConversationApi,
    FakeSearch,
    LangfuseSpans,
    chunk_match,
    get_readme_call,
    parse_events,
    system_text,
)

pytestmark = pytest.mark.usefixtures("fake_search")


@dataclass
class StreamRound:
    chunks: list[str]
    stop_reason: str = "end_turn"
    content: list[object] = field(default_factory=list)


@dataclass
class FakeStream:
    round: StreamRound
    error: Exception | None

    async def __aenter__(self) -> Self:
        if self.error is not None:
            raise self.error
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    @property
    def text_stream(self) -> AsyncIterator[str]:
        return self._texts()

    async def _texts(self) -> AsyncIterator[str]:
        for chunk in self.round.chunks:
            yield chunk

    async def get_final_message(self) -> SimpleNamespace:
        content = self.round.content
        return SimpleNamespace(
            stop_reason=self.round.stop_reason,
            content=content,
            to_param=lambda: {"role": "assistant", "content": content},
        )


@dataclass
class FakeStreamingMessages(FakeConversationApi):
    rounds: list[StreamRound] = field(default_factory=lambda: [StreamRound(["Hello ", "world"])])
    error: Exception | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def parse(self, **kwargs: Any) -> SimpleNamespace:
        return self.rewrite(**kwargs)

    def stream(self, **kwargs: Any) -> FakeStream:
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        current = self.rounds.pop(0) if len(self.rounds) > 1 else self.rounds[0]
        return FakeStream(current, self.error)


@pytest.fixture
def fake_messages(app: FastAPI) -> FakeStreamingMessages:
    messages = FakeStreamingMessages()
    fake_client = FakeClient(messages)
    app.dependency_overrides[get_anthropic_client] = lambda: fake_client
    return messages


def test_ask_stream_sends_text_deltas_then_done(
    client: TestClient, fake_messages: FakeStreamingMessages
) -> None:
    response = client.post("/ask/stream", json={"question": "What is portal-ui-lib?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert parse_events(response.text) == [
        ("sources", []),
        ("delta", {"text": "Hello "}),
        ("delta", {"text": "world"}),
        ("done", {}),
    ]


def test_ask_stream_sends_question_with_configured_model(
    client: TestClient, fake_messages: FakeStreamingMessages
) -> None:
    client.post("/ask/stream", json={"question": "What is portal-ui-lib?"})

    [call] = fake_messages.calls
    assert call["model"] == "claude-haiku-5-5"
    assert call["max_tokens"] == 64_000
    assert call["output_config"] == {"effort": "low"}
    assert call["fallbacks"] == "default"
    assert call["messages"] == [{"role": "user", "content": "What is portal-ui-lib?"}]
    assert "output_format" not in call


def test_ask_stream_offers_its_tools(
    client: TestClient, fake_messages: FakeStreamingMessages
) -> None:
    client.post("/ask/stream", json={"question": "What is portal-ui-lib?"})

    [call] = fake_messages.calls
    assert [tool["name"] for tool in call["tools"]] == ["get_readme", "get_document", "search_docs"]
    assert "with the search_docs tool" in system_text(call)


def test_ask_stream_announces_tool_call_and_streams_answer_after_reading_readme(
    client: TestClient,
    fake_messages: FakeStreamingMessages,
    github_requests: list[httpx2.Request],
) -> None:
    readme_call = get_readme_call("openmfp", "portal-ui-lib")
    fake_messages.rounds = [
        StreamRound(["Let me read the README. "], "tool_use", [readme_call]),
        StreamRound(["It bootstraps ", "the portal."]),
    ]

    response = client.post("/ask/stream", json={"question": "What is portal-ui-lib?"})

    assert parse_events(response.text) == [
        ("sources", []),
        ("delta", {"text": "Let me read the README. "}),
        (
            "tool_call",
            {"name": "get_readme", "input": {"organization": "openmfp", "name": "portal-ui-lib"}},
        ),
        ("delta", {"text": "It bootstraps "}),
        ("delta", {"text": "the portal."}),
        ("done", {}),
    ]
    [request] = github_requests
    assert request.url.path == "/repos/openmfp/portal-ui-lib/readme"
    _, second_call = fake_messages.calls
    assert second_call["messages"] == [
        {"role": "user", "content": "What is portal-ui-lib?"},
        {"role": "assistant", "content": [readme_call]},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": "# portal-ui-lib README",
                }
            ],
        },
    ]


def test_ask_stream_ends_with_error_when_claude_keeps_calling_tools(
    client: TestClient,
    fake_messages: FakeStreamingMessages,
    github_requests: list[httpx2.Request],
) -> None:
    fake_messages.rounds = [
        StreamRound([], "tool_use", [get_readme_call("openmfp", "portal-ui-lib")])
    ]

    response = client.post("/ask/stream", json={"question": "What is portal-ui-lib?"})

    events = parse_events(response.text)
    assert events[-1] == (
        "error",
        {"detail": "Claude did not return an answer: too many tool calls"},
    )
    assert [name for name, _ in events].count("tool_call") == MAX_TOOL_ROUNDS
    assert len(github_requests) == MAX_TOOL_ROUNDS
    assert len(fake_messages.calls) == MAX_TOOL_ROUNDS + 1


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_ask_stream_ends_with_error_when_claude_stops_without_answer(
    client: TestClient, fake_messages: FakeStreamingMessages, stop_reason: str
) -> None:
    fake_messages.rounds = [StreamRound(["Hello ", "world"], stop_reason)]

    response = client.post("/ask/stream", json={"question": "What is portal-ui-lib?"})

    assert parse_events(response.text) == [
        ("sources", []),
        ("delta", {"text": "Hello "}),
        ("delta", {"text": "world"}),
        ("error", {"detail": f"Claude did not return an answer: {stop_reason}"}),
    ]


def test_ask_stream_sends_error_event_when_claude_api_fails(
    client: TestClient, fake_messages: FakeStreamingMessages
) -> None:
    fake_messages.error = anthropic.APIConnectionError(
        request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    )

    response = client.post("/ask/stream", json={"question": "What is portal-ui-lib?"})

    assert response.status_code == 200
    assert parse_events(response.text) == [
        ("sources", []),
        ("error", {"detail": "The Claude API request failed"}),
    ]


def test_ask_stream_rejects_empty_question_without_calling_claude(
    client: TestClient, fake_messages: FakeStreamingMessages
) -> None:
    response = client.post("/ask/stream", json={"question": ""})

    assert response.status_code == 422
    assert fake_messages.calls == []


def test_ask_stream_sends_retrieved_sources_before_the_answer(
    client: TestClient, fake_messages: FakeStreamingMessages, fake_search: FakeSearch
) -> None:
    fake_search.matches = [
        chunk_match("portal-ui-lib", "Requirements", "Node.js 22", chunk_index=10, distance=0.305)
    ]

    response = client.post("/ask/stream", json={"question": "Which Node.js version?"})

    events = parse_events(response.text)
    assert events[0] == (
        "sources",
        [
            {
                "organization": "openmfp",
                "repository": "portal-ui-lib",
                "source_path": "README",
                "chunk_index": 10,
                "heading": "openmfp/portal-ui-lib > Requirements",
                "distance": 0.305,
            }
        ],
    )
    assert fake_messages.calls[0]["messages"][0]["content"].startswith("<documentation>")


def test_ask_stream_answers_without_documentation_when_retrieval_fails(
    client: TestClient, fake_messages: FakeStreamingMessages, fake_search: FakeSearch
) -> None:
    fake_search.error = OSError("connection refused")

    response = client.post("/ask/stream", json={"question": "Which Node.js version?"})

    assert parse_events(response.text) == [
        ("sources", []),
        ("delta", {"text": "Hello "}),
        ("delta", {"text": "world"}),
        ("done", {}),
    ]


def test_ask_stream_continues_the_conversation_with_sources_for_the_rewritten_follow_up(
    client: TestClient, fake_messages: FakeStreamingMessages, fake_search: FakeSearch
) -> None:
    fake_search.matches = [chunk_match("portal-ui-lib", "Configuration", "Set the theme.")]
    history = [{"question": "What is portal-ui-lib for?", "answer": "It builds portal shells."}]

    response = client.post(
        "/ask/stream", json={"question": "How do I configure it?", "history": history}
    )

    assert fake_search.calls == [(STANDALONE_QUESTION, 14)]
    assert parse_events(response.text)[0][0] == "sources"
    [call] = fake_messages.calls
    assert call["messages"][:2] == [
        {"role": "user", "content": "What is portal-ui-lib for?"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "It builds portal shells.",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]
    assert call["messages"][2]["content"].endswith("How do I configure it?")


def test_ask_stream_caches_tools_and_system_prompt_and_the_growing_conversation(
    client: TestClient, fake_messages: FakeStreamingMessages
) -> None:
    client.post("/ask/stream", json={"question": "What is portal-ui-lib?"})

    [call] = fake_messages.calls
    [system_block] = call["system"]
    assert system_block["cache_control"] == {"type": "ephemeral"}
    assert call["cache_control"] == {"type": "ephemeral"}


def test_ask_stream_traces_the_question_and_the_streamed_answer_text(
    client: TestClient, fake_messages: FakeStreamingMessages, langfuse_spans: LangfuseSpans
) -> None:
    client.post("/ask/stream", json={"question": "What is portal-ui-lib?"})

    root = langfuse_spans.named("answer-question")
    assert root.attributes is not None
    assert root.attributes["langfuse.observation.input"] == "What is portal-ui-lib?"
    assert root.attributes["langfuse.observation.output"] == "Hello world"
    assert root.attributes["langfuse.observation.metadata.endpoint"] == '"/ask/stream"'
