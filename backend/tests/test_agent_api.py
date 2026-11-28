from dataclasses import dataclass, field

import anthropic
import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from openmfp_copilot.agent.graph import AgentAnswer, AgentToolCall, CopilotAgent
from openmfp_copilot.agent.retriever import to_document
from openmfp_copilot.api.dependencies import get_copilot_agent
from openmfp_copilot.ask.service import AnswerUnavailableError
from openmfp_copilot.libraries.models import Organization
from tests.fakes import chunk_match

BUILD = chunk_match(
    "portal-server-lib",
    "Portal Server Library > Build",
    "npm run build",
    organization=Organization.PLATFORM_MESH,
    chunk_index=2,
    distance=0.519,
)


@dataclass
class FakeAgent:
    answer: AgentAnswer = field(
        default_factory=lambda: AgentAnswer(
            answer="Run `npm run build`.",
            sources=[to_document(BUILD)],
            tool_calls=[AgentToolCall("search_docs", {"query": "build openmfp portal-server-lib"})],
        )
    )
    error: Exception | None = None
    questions: list[str] = field(default_factory=list)

    async def ask(self, question: str) -> AgentAnswer:
        self.questions.append(question)
        if self.error is not None:
            raise self.error
        return self.answer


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
    assert fake_agent.questions == ["How do I build both server libraries?"]
    assert response.json() == {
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


def test_app_creates_the_copilot_agent_at_startup(app: FastAPI, client: TestClient) -> None:
    assert isinstance(app.state.copilot_agent, CopilotAgent)
