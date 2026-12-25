from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from uuid import UUID

import anthropic
import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from pm_copilot.account.gateway import AccountAccess
from pm_copilot.agent.catalog import MODEL_CATALOG
from pm_copilot.agent.graph import (
    AgentAnswer,
    AgentEvent,
    AgentSources,
    AgentThread,
    AgentToolCall,
    ConversationNotFoundError,
    CopilotAgent,
)
from pm_copilot.agent.retriever import to_document
from pm_copilot.api.dependencies import get_copilot_agent
from pm_copilot.ask.models import TextDelta
from pm_copilot.ask.service import AnswerUnavailableError
from pm_copilot.config import CLAUDE_MODELS, ClaudeModel, Settings, get_settings
from pm_copilot.libraries.models import Organization
from tests.fakes import chunk_match, parse_events

BUILD = chunk_match(
    "portal-server-lib",
    "Portal Server Library > Build",
    "npm run build",
    organization=Organization.PLATFORM_MESH,
    chunk_index=2,
    distance=0.519,
)
THREAD_ID = UUID("0b6f3c52-56f7-4a8e-9d2b-3f1c7a9e4d10")


@dataclass
class FakeAgent:
    answer: AgentAnswer = field(
        default_factory=lambda: AgentAnswer(
            thread_id=THREAD_ID,
            answer="Run `npm run build`.",
            sources=[to_document(BUILD)],
            tool_calls=[AgentToolCall("search_docs", {"query": "build openmfp portal-server-lib"})],
        )
    )
    error: Exception | None = None
    questions: list[tuple[str, UUID | None]] = field(default_factory=list)
    models: list[ClaudeModel | None] = field(default_factory=list)
    accounts: list[AccountAccess | None] = field(default_factory=list)

    async def ask(
        self,
        question: str,
        thread_id: UUID | None = None,
        model: ClaudeModel | None = None,
        account: AccountAccess | None = None,
    ) -> AgentAnswer:
        self.questions.append((question, thread_id))
        self.models.append(model)
        self.accounts.append(account)
        if self.error is not None:
            raise self.error
        return self.answer

    async def stream(
        self,
        question: str,
        thread_id: UUID | None = None,
        model: ClaudeModel | None = None,
        account: AccountAccess | None = None,
    ) -> AsyncIterator[AgentEvent]:
        self.questions.append((question, thread_id))
        self.models.append(model)
        self.accounts.append(account)
        yield AgentThread(THREAD_ID)
        if self.error is not None:
            raise self.error
        yield AgentSources([to_document(BUILD)])
        yield AgentToolCall("search_docs", {"query": "build openmfp portal-server-lib"})
        yield TextDelta("Run ")
        yield TextDelta("`npm run build`.")


@pytest.fixture
def fake_agent(app: FastAPI) -> FakeAgent:
    agent = FakeAgent()
    app.dependency_overrides[get_copilot_agent] = lambda: agent
    return agent


def test_agent_ask_returns_answer_sources_and_tool_calls(
    client: TestClient, fake_agent: FakeAgent
) -> None:
    response = client.post("/agent/ask", json={"question": "How do I build both server libraries?"})

    assert response.status_code == 200
    assert fake_agent.questions == [("How do I build both server libraries?", None)]
    assert response.json() == {
        "thread_id": str(THREAD_ID),
        "answer": "Run `npm run build`.",
        "sources": [
            {
                "organization": "platform-mesh",
                "repository": "portal-server-lib",
                "source_path": "README",
                "chunk_index": 2,
                "heading": "platform-mesh/portal-server-lib > Portal Server Library > Build",
                "distance": 0.519,
            }
        ],
        "tool_calls": [
            {"name": "search_docs", "args": {"query": "build openmfp portal-server-lib"}}
        ],
    }


@pytest.mark.parametrize(
    ("error", "detail"),
    [
        (
            AnswerUnavailableError("too many tool calls"),
            "Claude did not return an answer: too many tool calls",
        ),
        (
            anthropic.APIConnectionError(
                request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
            ),
            "The Claude API request failed",
        ),
    ],
)
def test_agent_ask_returns_502_when_no_answer_is_available(
    client: TestClient, fake_agent: FakeAgent, error: Exception, detail: str
) -> None:
    fake_agent.error = error

    response = client.post("/agent/ask", json={"question": "How do I build it?"})

    assert response.status_code == 502
    assert response.json() == {"detail": detail}


def test_agent_ask_rejects_an_empty_question_without_calling_the_agent(
    client: TestClient, fake_agent: FakeAgent
) -> None:
    response = client.post("/agent/ask", json={"question": ""})

    assert response.status_code == 422
    assert fake_agent.questions == []


def test_agent_ask_continues_the_conversation_of_the_given_thread(
    client: TestClient, fake_agent: FakeAgent
) -> None:
    response = client.post(
        "/agent/ask", json={"question": "And the UI libraries?", "thread_id": str(THREAD_ID)}
    )

    assert response.status_code == 200
    assert fake_agent.questions == [("And the UI libraries?", THREAD_ID)]
    assert response.json()["thread_id"] == str(THREAD_ID)


def test_agent_ask_returns_404_for_an_unknown_thread(
    client: TestClient, fake_agent: FakeAgent
) -> None:
    fake_agent.error = ConversationNotFoundError(THREAD_ID)

    response = client.post(
        "/agent/ask", json={"question": "And the UI libraries?", "thread_id": str(THREAD_ID)}
    )

    assert response.status_code == 404
    assert response.json() == {"detail": f"No conversation with thread_id {THREAD_ID}"}


def test_agent_ask_rejects_a_thread_id_that_is_not_a_uuid(
    client: TestClient, fake_agent: FakeAgent
) -> None:
    response = client.post("/agent/ask", json={"question": "Why?", "thread_id": "chat-1"})

    assert response.status_code == 422
    assert fake_agent.questions == []


def test_agent_ask_uses_the_default_model_when_the_request_names_none(
    client: TestClient, fake_agent: FakeAgent
) -> None:
    client.post("/agent/ask", json={"question": "How do I build it?"})

    assert fake_agent.models == [None]


@pytest.mark.parametrize("path", ["/agent/ask", "/agent/ask/stream"])
def test_agent_ask_passes_the_requested_model_to_the_agent(
    client: TestClient, fake_agent: FakeAgent, path: str
) -> None:
    response = client.post(
        path, json={"question": "How do I build it?", "model": "claude-sonnet-5-5"}
    )

    assert response.status_code == 200
    assert fake_agent.models == ["claude-sonnet-5-5"]


@pytest.mark.parametrize("path", ["/agent/ask", "/agent/ask/stream"])
def test_agent_ask_rejects_a_model_outside_the_allow_list(
    client: TestClient, fake_agent: FakeAgent, path: str
) -> None:
    response = client.post(
        path, json={"question": "How do I build it?", "model": "claude-haiku-4-5"}
    )

    assert response.status_code == 422
    assert fake_agent.questions == []


def test_agent_models_lists_the_allowed_models_with_prices_and_the_default(
    client: TestClient,
) -> None:
    response = client.get("/agent/models")

    assert response.status_code == 200
    assert response.json() == {
        "default": "claude-haiku-5-5",
        "models": [
            {
                "id": "claude-haiku-5-5",
                "name": "Claude Haiku 5.5",
                "input_usd_per_mtok": 0.1,
                "output_usd_per_mtok": 0.5,
            },
            {
                "id": "claude-sonnet-5-5",
                "name": "Claude Sonnet 5.5",
                "input_usd_per_mtok": 2.0,
                "output_usd_per_mtok": 10.0,
            },
            {
                "id": "claude-opus-5-5",
                "name": "Claude Opus 5.5",
                "input_usd_per_mtok": 4.0,
                "output_usd_per_mtok": 20.0,
            },
            {
                "id": "claude-fable-5-2",
                "name": "Claude Fable 5.2",
                "input_usd_per_mtok": 8.0,
                "output_usd_per_mtok": 40.0,
            },
        ],
    }


def test_agent_models_reports_the_configured_default(
    app: FastAPI, client: TestClient, settings: Settings
) -> None:
    app.dependency_overrides[get_settings] = lambda: settings.model_copy(
        update={"anthropic_model": "claude-sonnet-5-5"}
    )

    assert client.get("/agent/models").json()["default"] == "claude-sonnet-5-5"


def test_model_catalog_covers_exactly_the_allowed_models() -> None:
    assert tuple(info.id for info in MODEL_CATALOG) == CLAUDE_MODELS


def test_app_creates_the_copilot_agent_at_startup(app: FastAPI, client: TestClient) -> None:
    assert isinstance(app.state.copilot_agent, CopilotAgent)


def test_agent_ask_stream_sends_thread_sources_tool_calls_and_text(
    client: TestClient, fake_agent: FakeAgent
) -> None:
    response = client.post(
        "/agent/ask/stream", json={"question": "How do I build both server libraries?"}
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert fake_agent.questions == [("How do I build both server libraries?", None)]
    assert parse_events(response.text) == [
        ("thread", {"thread_id": str(THREAD_ID)}),
        (
            "sources",
            [
                {
                    "organization": "platform-mesh",
                    "repository": "portal-server-lib",
                    "source_path": "README",
                    "chunk_index": 2,
                    "heading": "platform-mesh/portal-server-lib > Portal Server Library > Build",
                    "distance": 0.519,
                }
            ],
        ),
        (
            "tool_call",
            {"name": "search_docs", "input": {"query": "build openmfp portal-server-lib"}},
        ),
        ("delta", {"text": "Run "}),
        ("delta", {"text": "`npm run build`."}),
        ("done", {}),
    ]


def test_agent_ask_stream_continues_the_conversation_of_the_given_thread(
    client: TestClient, fake_agent: FakeAgent
) -> None:
    client.post(
        "/agent/ask/stream", json={"question": "And the UI libraries?", "thread_id": str(THREAD_ID)}
    )

    assert fake_agent.questions == [("And the UI libraries?", THREAD_ID)]


@pytest.mark.parametrize(
    ("error", "detail"),
    [
        (ConversationNotFoundError(THREAD_ID), f"No conversation with thread_id {THREAD_ID}"),
        (AnswerUnavailableError("refusal"), "Claude did not return an answer: refusal"),
        (
            anthropic.APIConnectionError(
                request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
            ),
            "The Claude API request failed",
        ),
    ],
)
def test_agent_ask_stream_ends_with_an_error_event(
    client: TestClient, fake_agent: FakeAgent, error: Exception, detail: str
) -> None:
    fake_agent.error = error

    response = client.post("/agent/ask/stream", json={"question": "How do I build it?"})

    assert parse_events(response.text)[-1] == ("error", {"detail": detail})


def test_agent_ask_stream_rejects_a_thread_id_that_is_not_a_uuid(
    client: TestClient, fake_agent: FakeAgent
) -> None:
    response = client.post("/agent/ask/stream", json={"question": "Why?", "thread_id": "chat-1"})

    assert response.status_code == 422
    assert fake_agent.questions == []


PORTAL_HEADERS = {"Authorization": "Bearer id-token", "X-PM-Kcp-Path": "root:orgs:sub:a1"}


@pytest.mark.parametrize("path", ["/agent/ask", "/agent/ask/stream"])
def test_agent_passes_the_portal_account_to_the_agent(
    client: TestClient, fake_agent: FakeAgent, path: str
) -> None:
    response = client.post(path, json={"question": "What is in a1?"}, headers=PORTAL_HEADERS)

    assert response.status_code == 200
    [account] = fake_agent.accounts
    assert account is not None
    assert account.kcp_path == "root:orgs:sub:a1"
    assert account.token.get_secret_value() == "id-token"


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer id-token"}, {"X-PM-Kcp-Path": "root:orgs:sub:a1"}],
)
def test_agent_runs_without_an_account_when_the_portal_sends_none(
    client: TestClient, fake_agent: FakeAgent, headers: dict[str, str]
) -> None:
    response = client.post("/agent/ask", json={"question": "What is a1?"}, headers=headers)

    assert response.status_code == 200
    assert fake_agent.accounts == [None]


def test_agent_rejects_a_workspace_outside_the_organizations(
    client: TestClient, fake_agent: FakeAgent
) -> None:
    response = client.post(
        "/agent/ask",
        json={"question": "What is in it?"},
        headers={**PORTAL_HEADERS, "X-PM-Kcp-Path": "root:platform-mesh-system"},
    )

    assert response.status_code == 400
    assert fake_agent.accounts == []


def test_agent_rejects_an_authorization_that_is_not_a_bearer_token(
    client: TestClient, fake_agent: FakeAgent
) -> None:
    response = client.post(
        "/agent/ask",
        json={"question": "What is in it?"},
        headers={**PORTAL_HEADERS, "Authorization": "Basic dXNlcjpwYXNz"},
    )

    assert response.status_code == 401
    assert fake_agent.accounts == []
