from typing import Any

import pytest
from anthropic.types import TextBlock, ToolUseBlock
from anthropic.types.beta import BetaToolUseBlock
from pydantic import BaseModel, SecretStr

from pm_copilot.config import Settings
from pm_copilot.tool_answers import (
    ANTHROPIC_API_URL,
    AnswerToolError,
    answer_from,
    answer_tool,
    create_client,
)


class Verdict(BaseModel):
    passed: bool
    notes: list[str]


def call(name: str, tool_input: dict[str, object]) -> ToolUseBlock:
    return ToolUseBlock(type="tool_use", id="toolu_1", name=name, input=tool_input)


def test_answer_tool_is_strict_with_the_model_schema() -> None:
    tool = answer_tool("submit_verdict", "Submit the verdict.", Verdict)

    schema: dict[str, Any] = dict(tool["input_schema"])

    assert tool["strict"] is True
    assert schema["properties"].keys() == {"passed", "notes"}
    assert schema["additionalProperties"] is False


def test_answer_from_reads_the_one_answer_call_of_either_sdk_type() -> None:
    beta = BetaToolUseBlock(
        type="tool_use", id="toolu_2", name="submit_verdict", input={"passed": True, "notes": []}
    )
    content = [TextBlock(type="text", text="Done."), call("list_files", {"path": ""}), beta]

    assert answer_from(content, "submit_verdict", Verdict) == Verdict(passed=True, notes=[])


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (
            [TextBlock(type="text", text='{"passed": true}')],
            "expected one submit_verdict call, got 0",
        ),
        (
            [call("submit_verdict", {"passed": True, "notes": []})] * 2,
            "expected one submit_verdict call, got 2",
        ),
        ([call("submit_verdict", {"passed": "maybe"})], "invalid submit_verdict input"),
    ],
)
def test_answer_from_rejects_a_missing_repeated_or_invalid_answer(
    content: list[object], reason: str
) -> None:
    with pytest.raises(AnswerToolError, match=reason):
        answer_from(content, "submit_verdict", Verdict)


def test_client_without_proxy_uses_the_copilot_key_and_the_anthropic_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:6655")
    settings = Settings(_env_file=None, anthropic_api_key=SecretStr("sk-test"))

    client = create_client(settings, proxy=False)

    assert str(client.base_url).rstrip("/") == ANTHROPIC_API_URL
    assert client.api_key == "sk-test"


def test_client_without_proxy_needs_the_copilot_key() -> None:
    with pytest.raises(SystemExit, match="or use --proxy"):
        create_client(Settings(_env_file=None, anthropic_api_key=None), proxy=False)


def test_proxy_client_uses_the_session_url_and_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:6655")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "proxy-token")

    client = create_client(Settings(_env_file=None, anthropic_api_key=None), proxy=True)

    assert str(client.base_url).rstrip("/") == "http://localhost:6655"
    assert client.auth_token == "proxy-token"
    assert client.api_key is None


def test_proxy_client_needs_the_session_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    with pytest.raises(SystemExit, match="--proxy needs"):
        create_client(Settings(_env_file=None, anthropic_api_key=None), proxy=True)
