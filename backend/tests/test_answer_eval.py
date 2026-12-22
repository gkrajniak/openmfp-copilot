from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import pytest
from anthropic import AsyncAnthropic
from anthropic.types import ToolUseBlock
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.ai import InputTokenDetails, UsageMetadata

from pm_copilot.evals.answer_judge import (
    SUBMIT_VERDICT,
    AnswerJudge,
    FactVerdict,
    JudgeError,
    Verdict,
    build_judge_prompt,
    check_verdict,
    explain,
    grade,
)
from pm_copilot.evals.answers import (
    DEFAULT_QUESTIONS,
    AnswerCase,
    AttemptFailedError,
    CostBudget,
    RunWriter,
    anthropic_usage,
    format_cost,
    format_summary,
    gate_failures,
    judge_documentation,
    load_answer_cases,
    mean_with_ci,
    parse_args,
    select_cases,
    served_usage,
    to_transcript,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent
CASE = AnswerCase(
    id="q04",
    question="Which port should I start the portal UI on?",
    kind="docs",
    expected=("openmfp/portal-ui-lib > Start your Project",),
    facts=("Port 4300.", "Set FRONTEND_PORT otherwise."),
)


type Outcome = Literal["present", "missing", "contradicted"]


def verdict(*verdicts: Outcome, invented: list[str] | None = None) -> Verdict:
    return Verdict(
        facts=[
            FactVerdict(fact=number, verdict=value, reason=f"reason {number}")
            for number, value in enumerate(verdicts, start=1)
        ],
        invented_details=invented or [],
    )


def usage(input_tokens: int, output_tokens: int, **details: int) -> UsageMetadata:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_token_details": cast(InputTokenDetails, details),
    }


def test_every_labeled_question_has_a_kind_and_facts() -> None:
    cases = load_answer_cases(BACKEND_DIR / DEFAULT_QUESTIONS)

    assert len(cases) == 26
    assert [case.id for case in cases[:2]] == ["q01", "q02"]
    assert {case.kind for case in cases} == {"docs", "partial", "paraphrase"}
    assert all(case.facts and case.expected for case in cases)


def test_select_cases_keeps_the_requested_order_and_rejects_unknown_ids() -> None:
    other = AnswerCase("q01", "?", "docs", (), ("fact",))

    assert select_cases([other, CASE], ["q04", "q01"]) == [CASE, other]
    assert select_cases([other, CASE], None) == [other, CASE]
    with pytest.raises(ValueError, match="q99"):
        select_cases([other, CASE], ["q99"])


def test_grade_scores_fact_coverage_invented_details_and_contradictions() -> None:
    assert grade(verdict("present", "present")) == {
        "facts_covered": 1.0,
        "no_invented": 1.0,
        "no_contradiction": 1.0,
    }
    assert grade(verdict("present", "missing", "contradicted", "missing", invented=["FOO"])) == {
        "facts_covered": 0.25,
        "no_invented": 0.0,
        "no_contradiction": 0.0,
    }


def test_explain_lists_the_verdict_per_fact_and_the_invented_details() -> None:
    explanation = explain(verdict("present", "contradicted", invented=["PORTAL_PORT"]))

    assert explanation == {
        "facts_covered": "1. present: reason 1\n2. contradicted: reason 2",
        "no_invented": "PORTAL_PORT",
        "no_contradiction": "2",
    }


def test_check_verdict_needs_exactly_one_verdict_per_fact() -> None:
    check_verdict(verdict("present", "missing"), 2)
    with pytest.raises(JudgeError, match=r"1\.\.3"):
        check_verdict(verdict("present", "missing"), 3)


def test_judge_prompt_numbers_the_facts_and_wraps_every_part_in_tags() -> None:
    prompt = build_judge_prompt("Which port?", ["Port 4300.", "FRONTEND_PORT."], ["doc a"], "4300")

    assert "<key_facts>\n1. Port 4300.\n2. FRONTEND_PORT.\n</key_facts>" in prompt
    assert "<document>\ndoc a\n</document>" in prompt
    assert prompt.endswith("<answer>\n4300\n</answer>")


class FakeMessages:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.response


def judge_response(model: str, stop_reason: str, verdict: Verdict | None) -> SimpleNamespace:
    content = (
        []
        if verdict is None
        else [
            ToolUseBlock(
                type="tool_use", id="toolu_1", name=SUBMIT_VERDICT, input=verdict.model_dump()
            )
        ]
    )
    return SimpleNamespace(
        model=model,
        stop_reason=stop_reason,
        content=content,
        usage=SimpleNamespace(
            input_tokens=900,
            output_tokens=120,
            cache_read_input_tokens=None,
            cache_creation_input_tokens=None,
        ),
    )


@pytest.mark.anyio
async def test_judge_returns_the_verdict_with_model_and_usage() -> None:
    messages = FakeMessages(
        judge_response("claude-sonnet-5-5", "tool_use", verdict("present", "missing"))
    )
    judge = AnswerJudge(cast(AsyncAnthropic, SimpleNamespace(messages=messages)))

    judgement = await judge.judge(CASE.question, CASE.facts, ["doc"], "Use 4300.")

    assert grade(judgement.verdict)["facts_covered"] == 0.5
    assert judgement.model == "claude-sonnet-5-5"
    assert judgement.usage.input_tokens == 900
    assert judgement.usage.cache_read_input_tokens == 0
    assert [tool["name"] for tool in messages.calls[0]["tools"]] == [SUBMIT_VERDICT]
    assert messages.calls[0]["tools"][0]["strict"] is True


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (judge_response("claude-opus-5-5", "tool_use", verdict("present", "present")), "served by"),
        (judge_response("claude-sonnet-5-5", "max_tokens", None), "max_tokens"),
        (
            judge_response("claude-sonnet-5-5", "tool_use", None),
            f"expected one {SUBMIT_VERDICT} call",
        ),
        (judge_response("claude-sonnet-5-5", "tool_use", verdict("present")), r"1\.\.2"),
    ],
)
async def test_judge_rejects_another_model_a_cut_off_or_missing_answer_and_missing_facts(
    response: SimpleNamespace, reason: str
) -> None:
    judge = AnswerJudge(cast(AsyncAnthropic, SimpleNamespace(messages=FakeMessages(response))))

    with pytest.raises(JudgeError, match=reason):
        await judge.judge(CASE.question, CASE.facts, ["doc"], "Use 4300.")


def test_anthropic_usage_separates_cached_tokens_from_new_input() -> None:
    assert anthropic_usage(usage(1000, 50, cache_read=600, cache_creation=100)) == {
        "input_tokens": 300,
        "output_tokens": 50,
        "cache_read_input_tokens": 600,
        "cache_creation_input_tokens": 100,
    }
    assert (
        anthropic_usage(
            usage(1000, 50, cache_read=0, cache_creation=0, ephemeral_5m_input_tokens=200)
        )["cache_creation_input_tokens"]
        == 200
    )


def test_served_usage_fails_when_another_model_answered() -> None:
    assert (
        served_usage({"claude-haiku-5-5": usage(10, 5)}, "claude-haiku-5-5")["input_tokens"] == 10
    )
    with pytest.raises(AttemptFailedError, match="claude-sonnet-5"):
        served_usage({"claude-sonnet-5": usage(10, 5)}, "claude-haiku-5-5")


def test_transcript_has_one_turn_per_message_and_tool_call() -> None:
    messages = [
        HumanMessage("<documentation>...</documentation>\n\nWhich port?"),
        AIMessage(
            "Let me check.",
            tool_calls=[{"name": "search_docs", "args": {"query": "port"}, "id": "call_1"}],
        ),
        ToolMessage("Port 4300.", name="search_docs", tool_call_id="call_1"),
        AIMessage("Use 4300."),
    ]

    assert to_transcript("system prompt", messages) == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "<documentation>...</documentation>\n\nWhich port?"},
        {"role": "assistant", "content": "Let me check."},
        {"role": "tool_call", "name": "search_docs", "content": '{\n  "query": "port"\n}'},
        {"role": "tool_result", "name": "search_docs", "content": "Port 4300."},
        {"role": "assistant", "content": "Use 4300."},
    ]


def test_judge_documentation_puts_labeled_sections_first_without_duplicates() -> None:
    sections = {"openmfp/portal-ui-lib > Start your Project": "labeled"}

    assert judge_documentation(sections, CASE, ["retrieved", "labeled", "retrieved"]) == [
        "labeled",
        "retrieved",
    ]


def test_mean_with_ci() -> None:
    mean, half_width = mean_with_ci([1.0, 0.0, 1.0, 0.0])

    assert mean == 0.5
    assert half_width == pytest.approx(1.96 * (1 / 3) ** 0.5 / 2)
    assert mean_with_ci([1.0])[0] == 1.0


def scored_row(prompt_id: str, facts_covered: float, **extra: Any) -> dict[str, Any]:
    return {
        "prompt_id": prompt_id,
        "rep": 0,
        "prompt": f"Question {prompt_id}?",
        "tags": ["docs"],
        "status": "ok",
        "stop_reason": "end_turn",
        "grade": {"facts_covered": facts_covered, "no_invented": 1.0, "no_contradiction": 1.0},
        "meta": {"facts": ["a", "b"]},
        **extra,
    }


def test_run_writer_appends_rows_and_resumes_by_case_and_rep(tmp_path: Path) -> None:
    writer = RunWriter(tmp_path / "baseline")
    writer.write_result(scored_row("q01", 1.0), [{"role": "user", "content": "?"}])
    writer.write_error({"prompt_id": "q02", "rep": 0, "failure_class": "timeout"})

    assert writer.done() == {("q01", 0)}
    assert len(writer.errors()) == 1
    assert (tmp_path / "baseline" / "traces" / "q01_rep0.json").exists()


def test_summary_lists_each_case_and_the_averages() -> None:
    rows = [
        scored_row("q01", 1.0),
        scored_row("q02", 0.5),
        {"prompt_id": "q03", "rep": 0, "status": "truncated", "grade": {}},
    ]

    summary = format_summary(rows, [{"prompt_id": "q04"}])

    assert "q01 rep0  docs       facts 2/2" in summary
    assert "q02 rep0  docs       facts 1/2" in summary
    assert "facts_covered     0.75" in summary
    assert "scored 2, truncated 1, failed attempts 1" in summary


HAIKU_MILLION_OUTPUT = {"output_tokens": 1_000_000}


def test_cost_adds_agent_judge_and_failed_attempts() -> None:
    rows = [
        scored_row(
            "q01",
            1.0,
            model="claude-haiku-5-5",
            usage=HAIKU_MILLION_OUTPUT,
            judge_model="claude-sonnet-5-5",
            judge_usage={"input_tokens": 1_000_000},
        ),
        {"prompt_id": "q02", "rep": 0, "status": "truncated", "grade": {}},
    ]
    errors = [
        {"prompt_id": "q03", "rep": 0, "usage": HAIKU_MILLION_OUTPUT},
        {"prompt_id": "q04", "rep": 0, "usage": {"claude-sonnet-5-5": HAIKU_MILLION_OUTPUT}},
        {"prompt_id": "q05", "rep": 0, "usage": None},
    ]

    cost = format_cost(rows, errors, "claude-haiku-5-5", "5m")

    assert cost == "cost $13.000 (agent $0.500, judge $2.000, failed attempts $10.500)"


def test_budget_is_exhausted_once_the_spend_reaches_the_cap() -> None:
    budget = CostBudget(limit_usd=0.6, cache_ttl="5m")
    budget.add_row(scored_row("q01", 1.0, model="claude-haiku-5-5", usage=HAIKU_MILLION_OUTPUT))
    assert not budget.exhausted

    budget.add_error({"usage": HAIKU_MILLION_OUTPUT}, "claude-haiku-5-5")
    assert budget.exhausted
    assert not CostBudget(limit_usd=None, cache_ttl="5m", spent_usd=100.0).exhausted


def test_gate_fails_on_contradictions_unanswered_questions_and_skips() -> None:
    contradicted = scored_row("q01", 1.0)
    contradicted["grade"]["no_contradiction"] = 0.0
    invented = scored_row("q02", 0.5)
    invented["grade"]["no_invented"] = 0.0
    rows = [contradicted, invented, scored_row("q03", 1.0)]
    errors = [{"prompt_id": "q03", "rep": 0}, {"prompt_id": "q04", "rep": 0}]

    assert gate_failures(rows, errors, skipped=2) == [
        "q01 rep0 contradicts the documentation",
        "q04 rep0 has no answer: the attempt failed",
        "2 attempts skipped because the cost cap was reached",
    ]
    assert gate_failures([invented], [], skipped=0) == []


def test_parse_args_uses_the_copilot_key_unless_proxy_is_set() -> None:
    assert parse_args([]).proxy is False
    assert parse_args(["--proxy"]).proxy is True


def test_parse_args_accepts_only_baseline_or_numbered_variants() -> None:
    assert parse_args(["--cases", "q01,q04"]).cases == ["q01", "q04"]
    assert parse_args(["--variant", "v2"]).variant == "v2"
    assert parse_args(["--max-cost-usd", "1"]).max_cost_usd == 1.0
    with pytest.raises(SystemExit):
        parse_args(["--variant", "better-prompt"])
