import os
from collections.abc import Sequence

from anthropic import AsyncAnthropic, transform_schema
from anthropic.types import ToolParam, ToolUseBlock
from anthropic.types.beta import BetaToolUseBlock
from pydantic import BaseModel, ValidationError

from pm_copilot.config import Settings

ANTHROPIC_API_URL = "https://api.anthropic.com"
PROXY_URL_VARIABLE = "ANTHROPIC_BASE_URL"
PROXY_TOKEN_VARIABLE = "ANTHROPIC_AUTH_TOKEN"


class AnswerToolError(Exception):
    pass


def answer_tool(name: str, description: str, model: type[BaseModel]) -> ToolParam:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": transform_schema(model),
    }


def answer_instruction(name: str) -> str:
    return f"give your answer only by calling the {name} tool, once, with the complete answer."


def answer_calls(content: Sequence[object], name: str) -> list[ToolUseBlock | BetaToolUseBlock]:
    return [
        block
        for block in content
        if isinstance(block, (ToolUseBlock, BetaToolUseBlock)) and block.name == name
    ]


def answer_from[Answer: BaseModel](
    content: Sequence[object], name: str, model: type[Answer]
) -> Answer:
    calls = answer_calls(content, name)
    if len(calls) != 1:
        raise AnswerToolError(f"expected one {name} call, got {len(calls)}")
    try:
        return model.model_validate(calls[0].input)
    except ValidationError as error:
        raise AnswerToolError(f"invalid {name} input: {error}") from error


def create_client(settings: Settings, *, proxy: bool) -> AsyncAnthropic:
    if proxy:
        url, token = os.environ.get(PROXY_URL_VARIABLE), os.environ.get(PROXY_TOKEN_VARIABLE)
        if not url or not token:
            raise SystemExit(
                f"--proxy needs {PROXY_URL_VARIABLE} and {PROXY_TOKEN_VARIABLE} in the environment"
            )
        return AsyncAnthropic(api_key=None, auth_token=token, base_url=url)
    if settings.anthropic_api_key is None:
        raise SystemExit("Set PM_COPILOT_ANTHROPIC_API_KEY, or use --proxy")
    return AsyncAnthropic(
        api_key=settings.anthropic_api_key.get_secret_value(), base_url=ANTHROPIC_API_URL
    )
