import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from anthropic.types.beta import BetaToolUseBlock, BetaUsage
from langfuse import Langfuse
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from openmfp_copilot.ask.models import StandaloneQuestion
from openmfp_copilot.documents.repository import ChunkMatch, SourceKey
from openmfp_copilot.libraries.models import Organization

STANDALONE_QUESTION = "How do I configure portal-ui-lib?"


@dataclass
class LangfuseSpans:
    langfuse: Langfuse
    exporter: InMemorySpanExporter
    public_key: str

    def finished(self) -> tuple[ReadableSpan, ...]:
        self.langfuse.flush()
        return self.exporter.get_finished_spans()

    def named(self, name: str) -> ReadableSpan:
        [span] = [span for span in self.finished() if span.name == name]
        return span


class FakeClient:
    def __init__(self, messages: object) -> None:
        self.beta = SimpleNamespace(messages=messages)

    def with_options(self, **_: object) -> FakeClient:
        return self


def claude_response(
    stop_reason: str, content: list[BetaToolUseBlock] | None = None, parsed_output: object = None
) -> SimpleNamespace:
    blocks = content or []
    return SimpleNamespace(
        model="claude-haiku-5-5",
        stop_reason=stop_reason,
        content=blocks,
        parsed_output=parsed_output,
        usage=BetaUsage(input_tokens=100, output_tokens=20),
        to_param=lambda: {"role": "assistant", "content": blocks},
    )


def system_text(call: dict[str, Any]) -> str:
    return "".join(block["text"] for block in call["system"])


def message_text(message: Any) -> str:
    content = message["content"]
    if isinstance(content, str):
        return content
    return "".join(block["text"] for block in content)


def get_document_call(
    organization: str, name: str, path: str, tool_use_id: str = "toolu_4"
) -> BetaToolUseBlock:
    return BetaToolUseBlock(
        id=tool_use_id,
        name="get_document",
        input={"organization": organization, "name": name, "path": path},
        type="tool_use",
    )


def get_readme_call(organization: str, name: str, tool_use_id: str = "toolu_1") -> BetaToolUseBlock:
    return BetaToolUseBlock(
        id=tool_use_id,
        name="get_readme",
        input={"organization": organization, "name": name},
        type="tool_use",
    )


@dataclass
class FakeSearch:
    matches: list[ChunkMatch] = field(default_factory=list)
    error: Exception | None = None
    calls: list[tuple[str, int | None]] = field(default_factory=list)

    async def search(self, question: str, limit: int | None) -> list[ChunkMatch]:
        self.calls.append((question, limit))
        if self.error is not None:
            raise self.error
        return self.matches


def chunk_match(
    repository: str,
    heading: str,
    body: str,
    *,
    organization: Organization = Organization.OPENMFP,
    chunk_index: int = 0,
    distance: float = 0.3,
) -> ChunkMatch:
    return ChunkMatch(
        source=SourceKey(organization, repository, "README"),
        chunk_index=chunk_index,
        content=f"{organization}/{repository} > {heading}\n\n{body}",
        distance=distance,
    )


@dataclass
class FakeConversationApi:
    standalone_question: str = STANDALONE_QUESTION
    rewrite_stop_reason: str = "end_turn"
    rewrite_calls: list[dict[str, Any]] = field(default_factory=list)
    count_calls: list[dict[str, Any]] = field(default_factory=list)

    async def count_tokens(self, **kwargs: Any) -> SimpleNamespace:
        self.count_calls.append(kwargs)
        characters = sum(len(str(message["content"])) for message in kwargs["messages"])
        return SimpleNamespace(input_tokens=characters)

    def rewrite(self, **kwargs: Any) -> SimpleNamespace:
        self.rewrite_calls.append(kwargs)
        parsed = (
            StandaloneQuestion(question=self.standalone_question)
            if self.rewrite_stop_reason == "end_turn"
            else None
        )
        return claude_response(self.rewrite_stop_reason, parsed_output=parsed)


def parse_events(body: str) -> list[tuple[str, Any]]:
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in fields:
            events.append((fields["event"], json.loads(fields["data"])))
    return events
