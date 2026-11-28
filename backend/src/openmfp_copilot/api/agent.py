from typing import Any

import anthropic
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from openmfp_copilot.api.ask import API_FAILURE_DETAIL
from openmfp_copilot.api.dependencies import CopilotAgentDep
from openmfp_copilot.ask.models import AskRequest
from openmfp_copilot.ask.service import AnswerUnavailableError

router = APIRouter(tags=["agent"])


class AgentSource(BaseModel):
    organization: str
    repository: str
    source_path: str
    chunk_index: int
    heading: str
    distance: float


class AgentToolCallResponse(BaseModel):
    name: str
    args: dict[str, Any]


class AgentAskResponse(BaseModel):
    answer: str
    sources: list[AgentSource]
    tool_calls: list[AgentToolCallResponse]


@router.post("/agent/ask", responses={status.HTTP_502_BAD_GATEWAY: {"description": "No answer"}})
async def agent_ask(request: AskRequest, agent: CopilotAgentDep) -> AgentAskResponse:
    try:
        result = await agent.ask(request.question)
    except AnswerUnavailableError as error:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(error)) from error
    except anthropic.APIError as error:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, API_FAILURE_DETAIL) from error
    return AgentAskResponse(
        answer=result.answer,
        sources=[AgentSource.model_validate(document.metadata) for document in result.sources],
        tool_calls=[
            AgentToolCallResponse(name=call.name, args=call.args) for call in result.tool_calls
        ],
    )
