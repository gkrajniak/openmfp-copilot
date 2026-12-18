import json

import httpx2
import pytest
from anthropic import AsyncAnthropic
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openmfp_copilot.api.dependencies import get_anthropic_client
from openmfp_copilot.ask.models import Answer, StandaloneQuestion
from openmfp_copilot.config import Settings
from openmfp_copilot.libraries.models import Organization
from openmfp_copilot.main import create_anthropic_client
from tests.fakes import LangfuseSpans

pytestmark = pytest.mark.usefixtures("fake_search")

ANSWER = Answer(answer="Use portal-ui-lib.", organization=Organization.OPENMFP, confidence="high")
REWRITE = StandaloneQuestion(question="How do I configure portal-ui-lib?")


def message(text: str) -> dict[str, object]:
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


def claude_api(request: httpx2.Request) -> httpx2.Response:
    if request.url.path.endswith("/count_tokens"):
        return httpx2.Response(200, json={"input_tokens": 10})
    body = json.loads(request.content)
    if "confidence" in json.dumps(body["output_config"]):
        return httpx2.Response(200, json=message(ANSWER.model_dump_json()))
    return httpx2.Response(200, json=message(REWRITE.model_dump_json()))


@pytest.fixture
def spans(app: FastAPI) -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    claude = AsyncAnthropic(
        api_key="test-key",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(claude_api)),
        open_telemetry={"tracer_provider": provider},
    )
    app.dependency_overrides[get_anthropic_client] = lambda: claude
    return exporter


def test_ask_traces_claude_calls_but_not_token_counting(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    history = [{"question": "What is portal-ui-lib for?", "answer": "It builds portal shells."}]

    response = client.post("/ask", json={"question": "How do I configure it?", "history": history})

    assert response.status_code == 200
    assert [span.name for span in spans.get_finished_spans()] == [
        "anthropic.messages.create",
        "anthropic.messages.create",
    ]


def test_ask_traces_the_question_and_the_answer_text(
    client: TestClient, spans: InMemorySpanExporter, langfuse_spans: LangfuseSpans
) -> None:
    client.post("/ask", json={"question": "How do I start a portal?"})

    root = langfuse_spans.named("answer-question")
    assert root.parent is None
    assert root.attributes is not None
    assert root.attributes["langfuse.observation.input"] == "How do I start a portal?"
    assert root.attributes["langfuse.observation.output"] == "Use portal-ui-lib."
    assert root.attributes["langfuse.observation.metadata.endpoint"] == '"/ask"'
    assert root.attributes["langfuse.observation.metadata.history_exchanges"] == "0"
    assert root.attributes["langfuse.observation.metadata.confidence"] == '"high"'


def test_anthropic_client_records_message_content(settings: Settings) -> None:
    client = create_anthropic_client(settings)

    assert client.open_telemetry["traces"]["content_mode"] == "content"
