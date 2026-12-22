from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from anthropic import AsyncAnthropic
from anthropic.types import TextBlock, ToolUseBlock

from pm_copilot.docs_keeper.code import CodeTools
from pm_copilot.docs_keeper.review import Finding
from pm_copilot.docs_keeper.rewrite import (
    REWRITE_SYSTEM_PROMPT,
    SUBMIT_FACT_CHECK,
    CodeContext,
    DocsRewriter,
    FactCheck,
    RewriteError,
    build_check_prompt,
    build_rewrite_prompt,
)
from pm_copilot.docs_keeper.rules import REWRITE_RULES
from pm_copilot.docs_keeper.verify import ClaimVerdict, CodeCheck, CodeCheckResult

pytestmark = pytest.mark.anyio

MODEL = "claude-opus-5-5"
TITLE = "openmfp/portal-ui-lib"
ORIGINAL = "# Start\nRun `npm start` on port 4300.\n"
FINDING = Finding(
    rule=2,
    section="openmfp/portal-ui-lib > Start",
    problem="'Start' does not name the task.",
    suggestion="Rename it to 'Start the portal locally'.",
)
WRONG_PORT = ClaimVerdict(
    claim="The portal runs on port 4300.",
    verdict="contradicted",
    evidence=["src/main.ts:12"],
    correction="The default port is 4200.",
)
CODE_CHECK = CodeCheck(claims=[WRONG_PORT])
CODE = CodeContext(CodeTools(Path(".")), "")
PASSED = FactCheck(missing_facts=[], invented_details=[])
MISSING_PORT = FactCheck(missing_facts=["The portal runs on port 4300."], invented_details=[])


def usage() -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=1000,
        output_tokens=500,
        cache_read_input_tokens=None,
        cache_creation_input_tokens=None,
    )


def rewrite_response(text: str, model: str = MODEL, stop_reason: str = "end_turn") -> Any:
    return SimpleNamespace(
        model=model,
        stop_reason=stop_reason,
        content=[TextBlock(type="text", text=text)],
        usage=usage(),
    )


def check_response(check: FactCheck) -> Any:
    submit = ToolUseBlock(
        type="tool_use", id="toolu_1", name=SUBMIT_FACT_CHECK, input=check.model_dump()
    )
    return SimpleNamespace(model=MODEL, stop_reason="tool_use", content=[submit], usage=usage())


class FakeMessages:
    def __init__(self, rewrites: list[Any], checks: list[Any]) -> None:
        self.rewrites = rewrites
        self.checks = checks
        self.stream_calls: list[dict[str, Any]] = []
        self.create_calls: list[dict[str, Any]] = []

    @asynccontextmanager
    async def stream(self, **kwargs: Any) -> AsyncIterator[Any]:
        self.stream_calls.append(kwargs)
        response = self.rewrites.pop(0)

        async def get_final_message() -> Any:
            return response

        yield SimpleNamespace(get_final_message=get_final_message)

    async def create(self, **kwargs: Any) -> Any:
        self.create_calls.append(kwargs)
        return self.checks.pop(0)


class FakeVerifier:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    async def verify(
        self, title: str, markdown: str, tools: CodeTools, library_directory: str
    ) -> CodeCheckResult:
        self.calls.append((title, markdown, library_directory))
        return CodeCheckResult(CODE_CHECK, MODEL, [usage_dict()], tool_calls=3)


def usage_dict() -> dict[str, int]:
    return {"input_tokens": 1000, "output_tokens": 500}


def rewriter(
    messages: FakeMessages, max_rounds: int = 3, verifier: FakeVerifier | None = None
) -> DocsRewriter:
    return DocsRewriter(
        cast(AsyncAnthropic, SimpleNamespace(messages=messages)),
        MODEL,
        max_rounds,
        cast(Any, verifier or FakeVerifier()),
    )


def test_rewrite_prompt_lists_all_six_rules() -> None:
    for rule in REWRITE_RULES:
        assert f"{rule.number}. {rule.title}: {rule.description}" in REWRITE_SYSTEM_PROMPT


def test_first_round_prompt_has_the_original_the_findings_and_the_code_corrections() -> None:
    prompt = build_rewrite_prompt(ORIGINAL, [FINDING], CODE_CHECK, "", None)

    assert prompt.startswith(f"<original>\n{ORIGINAL}\n</original>")
    assert f"- Rule 2, {FINDING.section}: {FINDING.problem} Fix: {FINDING.suggestion}" in prompt
    assert (
        "<code_check>\n- The original says: The portal runs on port 4300.\n"
        "  The code says: The default port is 4200. (src/main.ts:12)\n</code_check>"
    ) in prompt
    assert "<previous_rewrite>" not in prompt


def test_prompts_say_so_when_the_code_contradicts_nothing() -> None:
    confirmed = CodeCheck(
        claims=[WRONG_PORT.model_copy(update={"verdict": "confirmed", "correction": ""})]
    )

    assert "No contradictions found." in build_rewrite_prompt(ORIGINAL, [], confirmed, "", None)
    assert "<code_corrections>\nNone\n" in build_check_prompt(ORIGINAL, confirmed, "x")


def test_fact_check_prompt_lists_the_code_corrections() -> None:
    prompt = build_check_prompt(ORIGINAL, CODE_CHECK, "# Start\nPort 4200.")

    assert "The code says: The default port is 4200. (src/main.ts:12)" in prompt
    assert prompt.endswith("<rewrite>\n# Start\nPort 4200.\n</rewrite>")


async def test_rewrite_ends_after_one_round_when_the_fact_check_passes() -> None:
    messages = FakeMessages(
        [rewrite_response("# Start the portal locally\n")], [check_response(PASSED)]
    )

    result = await rewriter(messages).rewrite(TITLE, ORIGINAL, [FINDING], CODE)

    assert result.markdown == "# Start the portal locally\n"
    assert result.rounds == 1
    assert result.check.passed
    assert result.code_check == CODE_CHECK
    assert result.code_tool_calls == 3
    assert [call.step for call in result.calls] == ["verify", "rewrite", "check"]
    assert [tool["name"] for tool in messages.create_calls[0]["tools"]] == [SUBMIT_FACT_CHECK]


async def test_rewrite_fails_when_the_fact_check_gives_no_answer() -> None:
    no_answer = SimpleNamespace(model=MODEL, stop_reason="end_turn", content=[], usage=usage())
    messages = FakeMessages([rewrite_response("# Start\n")], [no_answer])

    with pytest.raises(RewriteError, match="stop reason end_turn"):
        await rewriter(messages).rewrite(TITLE, ORIGINAL, [FINDING], CODE)


async def test_rewrite_checks_the_original_against_the_code_once_before_rewriting() -> None:
    verifier = FakeVerifier()
    messages = FakeMessages(
        [rewrite_response("one"), rewrite_response("two")],
        [check_response(MISSING_PORT), check_response(PASSED)],
    )

    await rewriter(messages, verifier=verifier).rewrite(
        TITLE, ORIGINAL, [], CodeContext(CodeTools(Path(".")), "libs/portal-ui-lib")
    )

    assert verifier.calls == [(TITLE, ORIGINAL, "libs/portal-ui-lib")]
    first_rewrite = messages.stream_calls[0]["messages"][0]["content"]
    assert "The code says: The default port is 4200." in first_rewrite


async def test_rewrite_retries_with_the_fact_check_until_it_passes() -> None:
    messages = FakeMessages(
        [rewrite_response("# Start\nRun `npm start`."), rewrite_response("# Start\nPort 4300.")],
        [check_response(MISSING_PORT), check_response(PASSED)],
    )

    result = await rewriter(messages).rewrite(TITLE, ORIGINAL, [FINDING], CODE)

    assert result.rounds == 2
    assert result.markdown == "# Start\nPort 4300.\n"
    retry = messages.stream_calls[1]["messages"][0]["content"]
    assert "<previous_rewrite>\n# Start\nRun `npm start`.\n\n</previous_rewrite>" in retry
    assert "- Missing: The portal runs on port 4300." in retry


async def test_rewrite_stops_at_the_round_limit_and_reports_the_open_problems() -> None:
    messages = FakeMessages(
        [rewrite_response("one"), rewrite_response("two")],
        [check_response(MISSING_PORT), check_response(MISSING_PORT)],
    )

    result = await rewriter(messages, max_rounds=2).rewrite(TITLE, ORIGINAL, [], CODE)

    assert result.rounds == 2
    assert result.check == MISSING_PORT
    assert len(result.calls) == 5


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (rewrite_response("text", model="claude-haiku-5-5"), "served by"),
        (rewrite_response("text", stop_reason="max_tokens"), "max_tokens"),
        (rewrite_response("  "), "empty"),
    ],
)
async def test_rewrite_rejects_another_model_a_cut_off_and_an_empty_answer(
    response: Any, reason: str
) -> None:
    with pytest.raises(RewriteError, match=reason):
        await rewriter(FakeMessages([response], [])).rewrite(TITLE, ORIGINAL, [], CODE)
