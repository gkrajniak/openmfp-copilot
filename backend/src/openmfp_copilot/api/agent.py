from typing import Any
from uuid import UUID

import anthropic
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from openmfp_copilot.agent.graph import ConversationNotFoundError
from openmfp_copilot.api.ask import API_FAILURE_DETAIL
from openmfp_copilot.api.dependencies import CopilotAgentDep
from openmfp_copilot.ask.models import AskRequest
from openmfp_copilot.ask.service import AnswerUnavailableError

router = APIRouter(tags=["agent"])


class AgentAskRequest(AskRequest):
    thread_id: UUID | None = None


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
    thread_id: UUID
    answer: str
    sources: list[AgentSource]
    tool_calls: list[AgentToolCallResponse]


@router.post(
    "/agent/ask",
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Unknown conversation"},
        status.HTTP_502_BAD_GATEWAY: {"description": "No answer"},
    },
)
async def agent_ask(request: AgentAskRequest, agent: CopilotAgentDep) -> AgentAskResponse:
    try:
        result = await agent.ask(request.question, request.thread_id)
    except ConversationNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(error)) from error
    except AnswerUnavailableError as error:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(error)) from error
    except anthropic.APIError as error:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, API_FAILURE_DETAIL) from error
    return AgentAskResponse(
        thread_id=result.thread_id,
        answer=result.answer,
        sources=[AgentSource.model_validate(document.metadata) for document in result.sources],
        tool_calls=[
            AgentToolCallResponse(name=call.name, args=call.args) for call in result.tool_calls
        ],
    )
