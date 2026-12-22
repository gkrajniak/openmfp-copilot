import argparse
import asyncio
import json
import math
import re
import sys
import time
import tomllib
from collections.abc import AsyncIterator, Iterable, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import anthropic
import httpx2
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.messages.ai import UsageMetadata
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

from pm_copilot.agent.graph import CopilotAgent, create_chat_model, thread_config
from pm_copilot.agent.retriever import DocumentChunkRetriever
from pm_copilot.ask.service import AnswerUnavailableError, build_system_prompt
from pm_copilot.config import PromptCacheTtl, Settings, get_settings
from pm_copilot.db.session import SessionFactory, database_sessions
from pm_copilot.documents.chunking import heading_path
from pm_copilot.documents.embeddings import create_embedder
from pm_copilot.documents.models import DocumentChunk
from pm_copilot.documents.readme import ReadmeReader
from pm_copilot.documents.search import SEARCH_ERRORS, DocumentSearch
from pm_copilot.evals.answer_judge import AnswerJudge, JudgeError, explain, grade
from pm_copilot.evals.cost import usage_cost_usd
from pm_copilot.github.client import GitHubClient
from pm_copilot.libraries.repository import KNOWN_LIBRARIES
from pm_copilot.observability import untraced_langfuse
from pm_copilot.tool_answers import create_client

DEFAULT_QUESTIONS = Path("evals/retrieval_questions.toml")
DEFAULT_FLOW_DIR = Path("../.claude/hillclimb/agent-answers")
VARIANT_NAME = re.compile(r"^(baseline|v[1-9][0-9]*)$")
TRUNCATED_REASON = "max_tokens"
Z_95 = 1.96

STATE = {
    "metrics": [
        {"id": "facts_covered", "label": "Facts covered", "kind": "float", "scale": 1},
        {"id": "no_invented", "label": "No invented", "kind": "float", "scale": 1},
        {"id": "no_contradiction", "label": "No contradict.", "kind": "float", "scale": 1},
    ],
    "perf_fields": [
        {"id": "latency_s", "label": "Latency", "unit": "s"},
        {"id": "tool_calls", "label": "Tool calls"},
    ],
}


@dataclass(frozen=True)
class AnswerCase:
    id: str
    question: str
    kind: str
    expected: tuple[str, ...]
    facts: tuple[str, ...]


@dataclass(frozen=True)
class EvalResources:
    agent: CopilotAgent
    checkpointer: BaseCheckpointSaver[Any]
    judge: AnswerJudge
    sections: dict[str, str]
    system_prompt: str
    agent_model: str


@dataclass
class CostBudget:
    limit_usd: float | None
    cache_ttl: PromptCacheTtl
    spent_usd: float = 0.0
    skipped: int = 0

    @property
    def exhausted(self) -> bool:
        return self.limit_usd is not None and self.spent_usd >= self.limit_usd

    def add_row(self, row: dict[str, Any]) -> None:
        self.spent_usd += sum(row_cost_usd(row, self.cache_ttl))

    def add_error(self, error: dict[str, Any], agent_model: str) -> None:
        self.spent_usd += error_cost_usd(error, agent_model, self.cache_ttl)


class AttemptFailedError(Exception):
    def __init__(self, failure_class: str, detail: str, usage: dict[str, Any] | None = None):
        super().__init__(detail)
        self.failure_class = failure_class
        self.detail = detail
        self.usage = usage


def load_answer_cases(path: Path) -> list[AnswerCase]:
    with path.open("rb") as file:
        data = tomllib.load(file)
    return [
        AnswerCase(
            id=f"q{number:02d}",
            question=entry["question"],
            kind=entry["kind"],
            expected=tuple(entry["expected"]),
            facts=tuple(entry["facts"]),
        )
        for number, entry in enumerate(data["questions"], start=1)
    ]


def select_cases(cases: Sequence[AnswerCase], ids: Sequence[str] | None) -> list[AnswerCase]:
    if not ids:
        return list(cases)
    known = {case.id: case for case in cases}
    unknown = [case_id for case_id in ids if case_id not in known]
    if unknown:
        raise ValueError(f"Unknown case ids: {', '.join(unknown)}")
    return [known[case_id] for case_id in ids]


def anthropic_usage(usage: UsageMetadata) -> dict[str, int]:
    details: dict[str, object] = dict(usage.get("input_token_details", {}))
    counts = {key: value for key, value in details.items() if isinstance(value, int)}
    cache_read = counts.get("cache_read", 0)
    cache_creation = counts.get("ephemeral_5m_input_tokens", 0) + counts.get(
        "ephemeral_1h_input_tokens", 0
    ) or counts.get("cache_creation", 0)
    return {
        "input_tokens": usage["input_tokens"] - cache_read - cache_creation,
        "output_tokens": usage["output_tokens"],
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_creation,
    }


def served_usage(usage_by_model: dict[str, UsageMetadata], requested: str) -> dict[str, int]:
    served = set(usage_by_model)
    if served != {requested}:
        raise AttemptFailedError(
            "model_mismatch",
            f"agent served by {sorted(served)} instead of {requested}",
            {model: anthropic_usage(usage) for model, usage in usage_by_model.items()},
        )
    return anthropic_usage(usage_by_model[requested])


def to_transcript(system_prompt: str, messages: Iterable[BaseMessage]) -> list[dict[str, str]]:
    turns = [{"role": "system", "content": system_prompt}]
    for message in messages:
        if isinstance(message, HumanMessage):
            turns.append({"role": "user", "content": message.text})
        elif isinstance(message, AIMessage):
            if message.text:
                turns.append({"role": "assistant", "content": message.text})
            turns.extend(
                {
                    "role": "tool_call",
                    "name": call["name"],
                    "content": json.dumps(call["args"], indent=2, ensure_ascii=False),
                }
                for call in message.tool_calls
            )
        elif isinstance(message, ToolMessage):
            turns.append(
                {"role": "tool_result", "name": message.name or "", "content": message.text}
            )
    return turns


def judge_documentation(
    sections: dict[str, str], case: AnswerCase, seen: Iterable[str]
) -> list[str]:
    documents = [sections[heading] for heading in case.expected if heading in sections]
    return list(dict.fromkeys([*documents, *seen]))


def mean_with_ci(values: Sequence[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, math.nan
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, Z_95 * math.sqrt(variance / len(values))


async def load_sections(session_factory: SessionFactory, headings: set[str]) -> dict[str, str]:
    async with session_factory() as session:
        contents = (await session.execute(select(DocumentChunk.content))).scalars()
    return {
        heading_path(content): content for content in contents if heading_path(content) in headings
    }


@asynccontextmanager
async def eval_resources(
    settings: Settings, cases: Sequence[AnswerCase], *, proxy: bool = False
) -> AsyncIterator[EvalResources]:
    async with (
        create_client(settings, proxy=proxy) as judge_client,
        create_client(settings, proxy=proxy) as agent_client,
        httpx2.AsyncClient() as github_http,
        database_sessions(settings) as session_factory,
    ):
        headings = {heading for case in cases for heading in case.expected}
        sections = await load_sections(session_factory, headings)
        missing = sorted(headings - set(sections))
        if missing:
            raise ValueError(f"Labeled sections not in the database: {missing}")
        checkpointer = InMemorySaver()
        search = DocumentSearch(create_embedder(settings), session_factory)
        agent = CopilotAgent(
            model=create_chat_model(settings, agent_client),
            retriever=DocumentChunkRetriever(search=search, k=settings.rag_top_k),
            readmes=ReadmeReader(GitHubClient(github_http, settings.github_token), KNOWN_LIBRARIES),
            libraries=KNOWN_LIBRARIES,
            checkpointer=checkpointer,
            summary_trigger_tokens=settings.conversation_token_budget,
            prompt_cache_ttl=settings.prompt_cache_ttl,
            langfuse=untraced_langfuse(),
            callbacks=[],
        )
        yield EvalResources(
            agent=agent,
            checkpointer=checkpointer,
            judge=AnswerJudge(judge_client),
            sections=sections,
            system_prompt=build_system_prompt(KNOWN_LIBRARIES),
            agent_model=settings.anthropic_model,
        )


async def thread_messages(
    checkpointer: BaseCheckpointSaver[Any], thread_id: UUID
) -> list[BaseMessage]:
    saved = await checkpointer.aget_tuple(thread_config(thread_id))
    if saved is None:
        return []
    messages: list[BaseMessage] = saved.checkpoint["channel_values"].get("messages", [])
    return messages


async def run_case(
    resources: EvalResources, case: AnswerCase, rep: int
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    row: dict[str, Any] = {
        "prompt_id": case.id,
        "rep": rep,
        "prompt": case.question,
        "tags": [case.kind],
        "meta": {"facts": list(case.facts)},
    }
    with get_usage_metadata_callback() as usage_callback:
        started = time.perf_counter()
        try:
            answer = await resources.agent.ask(case.question)
        except AnswerUnavailableError as error:
            row["latency_s"] = round(time.perf_counter() - started, 2)
            row["usage"] = served_usage(usage_callback.usage_metadata, resources.agent_model)
            row["model"] = resources.agent_model
            transcript = to_transcript(resources.system_prompt, [HumanMessage(case.question)])
            if error.reason == TRUNCATED_REASON:
                row.update(status="truncated", stop_reason=error.reason, grade={})
            else:
                zero = {"facts_covered": 0.0, "no_invented": 1.0, "no_contradiction": 1.0}
                row.update(status="ok", stop_reason=error.reason, grade=zero)
                row["meta"]["failure"] = str(error)
            return row, transcript
        row["latency_s"] = round(time.perf_counter() - started, 2)
    row["usage"] = served_usage(usage_callback.usage_metadata, resources.agent_model)
    row["model"] = resources.agent_model
    row["tool_calls"] = len(answer.tool_calls)

    messages = await thread_messages(resources.checkpointer, answer.thread_id)
    transcript = to_transcript(resources.system_prompt, messages)
    seen = [document.page_content for document in answer.sources] + [
        message.text for message in messages if isinstance(message, ToolMessage)
    ]
    documentation = judge_documentation(resources.sections, case, seen)
    try:
        judgement = await resources.judge.judge(
            case.question, case.facts, documentation, answer.answer
        )
    except JudgeError as error:
        raise AttemptFailedError("judge_error", str(error), row["usage"]) from error
    row.update(
        status="ok",
        stop_reason="end_turn",
        grade=grade(judgement.verdict),
        explanation=explain(judgement.verdict),
        judge_model=judgement.model,
        judge_usage=asdict(judgement.usage),
    )
    return row, transcript


class RunWriter:
    def __init__(self, variant_dir: Path) -> None:
        self._dir = variant_dir
        (variant_dir / "traces").mkdir(parents=True, exist_ok=True)

    def _read(self, name: str) -> list[dict[str, Any]]:
        path = self._dir / name
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def done(self) -> set[tuple[str, int]]:
        return {(row["prompt_id"], row["rep"]) for row in self.rows()}

    def rows(self) -> list[dict[str, Any]]:
        return self._read("results.jsonl")

    def errors(self) -> list[dict[str, Any]]:
        return self._read("errors.jsonl")

    def write_result(self, row: dict[str, Any], transcript: list[dict[str, str]]) -> None:
        trace = self._dir / "traces" / f"{row['prompt_id']}_rep{row['rep']}.json"
        trace.write_text(json.dumps(transcript, indent=2, ensure_ascii=False))
        with (self._dir / "results.jsonl").open("a") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    def write_error(self, error: dict[str, Any]) -> None:
        with (self._dir / "errors.jsonl").open("a") as file:
            file.write(json.dumps(error, ensure_ascii=False) + "\n")


async def evaluate(
    settings: Settings,
    cases: Sequence[AnswerCase],
    writer: RunWriter,
    reps: int,
    concurrency: int,
    timeout_s: float,
    budget: CostBudget,
    *,
    proxy: bool = False,
) -> None:
    done = writer.done()
    todo = [(case, rep) for case in cases for rep in range(reps) if (case.id, rep) not in done]
    semaphore = asyncio.Semaphore(concurrency)

    async with eval_resources(settings, cases, proxy=proxy) as resources:

        async def attempt(case: AnswerCase, rep: int) -> None:
            async with semaphore:
                if budget.exhausted:
                    budget.skipped += 1
                    print(f"{case.id} rep{rep} skipped: cost cap reached", file=sys.stderr)
                    return
                error: dict[str, Any] | None = None
                try:
                    async with asyncio.timeout(timeout_s):
                        row, transcript = await run_case(resources, case, rep)
                except AttemptFailedError as failure:
                    error = error_row(
                        case, rep, failure.failure_class, failure.detail, failure.usage
                    )
                except TimeoutError:
                    error = error_row(case, rep, "timeout", f"over {timeout_s} s")
                except (anthropic.APIError, *SEARCH_ERRORS) as api_error:
                    error = error_row(case, rep, "api_error", repr(api_error))
                else:
                    writer.write_result(row, transcript)
                    budget.add_row(row)
                if error is not None:
                    writer.write_error(error)
                    budget.add_error(error, resources.agent_model)
                print(f"{case.id} rep{rep} finished", file=sys.stderr)

        await asyncio.gather(*(attempt(case, rep) for case, rep in todo))


def error_row(
    case: AnswerCase,
    rep: int,
    failure_class: str,
    detail: str,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "prompt_id": case.id,
        "rep": rep,
        "failure_class": failure_class,
        "detail": detail,
        "usage": usage,
    }


def row_cost_usd(row: dict[str, Any], cache_ttl: PromptCacheTtl) -> tuple[float, float]:
    agent = usage_cost_usd(row["model"], row["usage"], cache_ttl) if "usage" in row else 0.0
    judge = (
        usage_cost_usd(row["judge_model"], row["judge_usage"], "5m")
        if "judge_usage" in row
        else 0.0
    )
    return agent, judge


def error_cost_usd(error: dict[str, Any], agent_model: str, cache_ttl: PromptCacheTtl) -> float:
    usage = error.get("usage")
    if not usage:
        return 0.0
    if all(isinstance(value, dict) for value in usage.values()):
        return sum(
            usage_cost_usd(model, model_usage, cache_ttl) for model, model_usage in usage.items()
        )
    return usage_cost_usd(agent_model, usage, cache_ttl)


def format_cost(
    rows: Sequence[dict[str, Any]],
    errors: Sequence[dict[str, Any]],
    agent_model: str,
    cache_ttl: PromptCacheTtl,
) -> str:
    costs = [row_cost_usd(row, cache_ttl) for row in rows]
    agent = sum(cost[0] for cost in costs)
    judge = sum(cost[1] for cost in costs)
    failed = sum(error_cost_usd(error, agent_model, cache_ttl) for error in errors)
    return (
        f"cost ${agent + judge + failed:.3f} "
        f"(agent ${agent:.3f}, judge ${judge:.3f}, failed attempts ${failed:.3f})"
    )


def gate_failures(
    rows: Sequence[dict[str, Any]], errors: Sequence[dict[str, Any]], skipped: int
) -> list[str]:
    failures = [
        f"{row['prompt_id']} rep{row['rep']} contradicts the documentation"
        for row in rows
        if row.get("status") == "ok" and row["grade"]["no_contradiction"] < 1
    ]
    done = {(row["prompt_id"], row["rep"]) for row in rows}
    unresolved = sorted({(error["prompt_id"], error["rep"]) for error in errors} - done)
    failures.extend(
        f"{prompt_id} rep{rep} has no answer: the attempt failed" for prompt_id, rep in unresolved
    )
    if skipped:
        failures.append(f"{skipped} attempts skipped because the cost cap was reached")
    return failures


def format_summary(rows: Sequence[dict[str, Any]], errors: Sequence[dict[str, Any]]) -> str:
    scored = sorted(
        (row for row in rows if row.get("status") == "ok"),
        key=lambda row: (row["prompt_id"], row["rep"]),
    )
    lines = []
    for row in scored:
        scores = row["grade"]
        present = round(scores["facts_covered"] * len(row["meta"]["facts"]))
        flags = []
        if scores["no_invented"] < 1:
            flags.append("invented")
        if scores["no_contradiction"] < 1:
            flags.append("contradicted")
        if "failure" in row["meta"]:
            flags.append(row["stop_reason"])
        lines.append(
            f"{row['prompt_id']} rep{row['rep']}  {row['tags'][0]:<10} "
            f"facts {present}/{len(row['meta']['facts'])}  "
            f"{', '.join(flags) or 'ok':<22} {row['prompt']}"
        )
    lines.append("")
    if scored:
        for metric in ("facts_covered", "no_invented", "no_contradiction"):
            mean, half_width = mean_with_ci([row["grade"][metric] for row in scored])
            interval = "" if math.isnan(half_width) else f" ± {half_width:.2f} (95% CI)"
            lines.append(f"{metric:<17} {mean:.2f}{interval}")
        lines.append("")
        for kind in sorted({row["tags"][0] for row in scored}):
            values = [row["grade"]["facts_covered"] for row in scored if row["tags"][0] == kind]
            lines.append(
                f"facts_covered [{kind}]: {sum(values) / len(values):.2f} over {len(values)}"
            )
    truncated = sum(1 for row in rows if row.get("status") == "truncated")
    lines.append(f"scored {len(scored)}, truncated {truncated}, failed attempts {len(errors)}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m pm_copilot.evals.answers",
        description="Answer every labeled question with the LangGraph agent and let a Claude "
        "judge check the answer against the question's key facts.",
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--flow-dir", type=Path, default=DEFAULT_FLOW_DIR)
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--cases", type=lambda value: value.split(","), default=None)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument("--max-cost-usd", type=float, default=None)
    parser.add_argument(
        "--proxy",
        action="store_true",
        help="use the Claude proxy from ANTHROPIC_BASE_URL and ANTHROPIC_AUTH_TOKEN instead of "
        "PM_COPILOT_ANTHROPIC_API_KEY",
    )
    args = parser.parse_args(argv)
    if not VARIANT_NAME.match(args.variant):
        parser.error("--variant must be 'baseline' or v<N>")
    return args


def ensure_state(flow_dir: Path) -> None:
    flow_dir.mkdir(parents=True, exist_ok=True)
    state = flow_dir / "_state.json"
    if not state.exists():
        state.write_text(json.dumps(STATE, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cases = select_cases(load_answer_cases(args.questions), args.cases)
    ensure_state(args.flow_dir)
    writer = RunWriter(args.flow_dir / args.variant)
    settings = get_settings()
    budget = CostBudget(args.max_cost_usd, settings.prompt_cache_ttl)
    asyncio.run(
        evaluate(
            settings,
            cases,
            writer,
            args.reps,
            args.concurrency,
            args.timeout_s,
            budget,
            proxy=args.proxy,
        )
    )
    rows, errors = writer.rows(), writer.errors()
    print(format_summary(rows, errors))
    print(format_cost(rows, errors, settings.anthropic_model, settings.prompt_cache_ttl))
    failures = gate_failures(rows, errors, budget.skipped)
    if failures:
        print("\nFAILED:\n" + "\n".join(f"- {failure}" for failure in failures))
        sys.exit(1)


if __name__ == "__main__":
    main()
