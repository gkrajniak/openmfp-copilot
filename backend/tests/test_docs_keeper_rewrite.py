from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, cast

import pytest
from anthropic import AsyncAnthropic
from anthropic.types import TextBlock

from pm_copilot.docs_keeper.review import Finding
from pm_copilot.docs_keeper.rewrite import (
    REWRITE_SYSTEM_PROMPT,
    DocsRewriter,
    FactCheck,
    RewriteError,
    build_rewrite_prompt,
)
from pm_copilot.docs_keeper.rules import REWRITE_RULES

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
    return SimpleNamespace(model=MODEL, stop_reason="end_turn", parsed_output=check, usage=usage())


class FakeMessages:
    def __init__(self, rewrites: list[Any], checks: list[Any]) -> None:
        self.rewrites = rewrites
        self.checks = checks
        self.stream_calls: list[dict[str, Any]] = []
        self.parse_calls: list[dict[str, Any]] = []

    @asynccontextmanager
    async def stream(self, **kwargs: Any) -> AsyncIterator[Any]:
        self.stream_calls.append(kwargs)
        response = self.rewrites.pop(0)

        async def get_final_message() -> Any:
            return response

        yield SimpleNamespace(get_final_message=get_final_message)

    async def parse(self, **kwargs: Any) -> Any:
        self.parse_calls.append(kwargs)
        return self.checks.pop(0)


def rewriter(messages: FakeMessages, max_rounds: int = 3) -> DocsRewriter:
    return DocsRewriter(cast(AsyncAnthropic, SimpleNamespace(messages=messages)), MODEL, max_rounds)


def test_rewrite_prompt_lists_all_six_rules() -> None:
    for rule in REWRITE_RULES:
        assert f"{rule.number}. {rule.title}: {rule.description}" in REWRITE_SYSTEM_PROMPT


def test_first_round_prompt_has_the_original_and_the_findings_only() -> None:
    prompt = build_rewrite_prompt(ORIGINAL, [FINDING], "", None)

    assert prompt.startswith(f"<original>\n{ORIGINAL}\n</original>")
    assert f"- Rule 2, {FINDING.section}: {FINDING.problem} Fix: {FINDING.suggestion}" in prompt
    assert "<previous_rewrite>" not in prompt


async def test_rewrite_ends_after_one_round_when_the_fact_check_passes() -> None:
    messages = FakeMessages(
        [rewrite_response("# Start the portal locally\n")], [check_response(PASSED)]
    )

    result = await rewriter(messages).rewrite(TITLE, ORIGINAL, [FINDING])

    assert result.markdown == "# Start the portal locally\n"
    assert result.rounds == 1
    assert result.check.passed
    assert [call.step for call in result.calls] == ["rewrite", "check"]


async def test_rewrite_retries_with_the_fact_check_until_it_passes() -> None:
    messages = FakeMessages(
        [rewrite_response("# Start\nRun `npm start`."), rewrite_response("# Start\nPort 4300.")],
        [check_response(MISSING_PORT), check_response(PASSED)],
    )

    result = await rewriter(messages).rewrite(TITLE, ORIGINAL, [FINDING])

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

    result = await rewriter(messages, max_rounds=2).rewrite(TITLE, ORIGINAL, [])

    assert result.rounds == 2
    assert result.check == MISSING_PORT
    assert len(result.calls) == 4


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
        await rewriter(FakeMessages([response], [])).rewrite(TITLE, ORIGINAL, [])
