from collections.abc import AsyncIterator
from typing import Annotated, Any
from uuid import UUID

import anthropic
from fastapi import APIRouter, Depends, Header, HTTPException, status
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, SecretStr

from pm_copilot.account.gateway import AccountAccess, InvalidKcpPathError
from pm_copilot.agent.catalog import MODEL_CATALOG
from pm_copilot.agent.graph import (
    AgentSources,
    AgentThread,
    AgentToolCall,
    ConversationNotFoundError,
)
from pm_copilot.api.ask import API_FAILURE_DETAIL
from pm_copilot.api.dependencies import CopilotAgentDep, SettingsDep
from pm_copilot.ask.models import AskRequest, TextDelta
from pm_copilot.ask.service import AnswerUnavailableError
from pm_copilot.config import ClaudeModel

router = APIRouter(tags=["agent"])

BEARER_PREFIX = "Bearer "


def account_access(
    authorization: Annotated[str | None, Header()] = None,
    x_pm_kcp_path: Annotated[str | None, Header()] = None,
) -> AccountAccess | None:
    if not authorization or not x_pm_kcp_path:
        return None
    if not authorization.startswith(BEARER_PREFIX) or not authorization[len(BEARER_PREFIX) :]:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Expected a bearer token")
    try:
        return AccountAccess(SecretStr(authorization[len(BEARER_PREFIX) :]), x_pm_kcp_path)
    except InvalidKcpPathError as error:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(error)) from error


AccountAccessDep = Annotated[AccountAccess | None, Depends(account_access)]


class AgentAskRequest(AskRequest):
    thread_id: UUID | None = None
    model: ClaudeModel | None = None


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


class AgentModel(BaseModel):
    id: ClaudeModel
    name: str
    input_usd_per_mtok: float
    output_usd_per_mtok: float


class AgentModelsResponse(BaseModel):
    default: ClaudeModel
    models: list[AgentModel]


@router.get("/agent/models")
async def agent_models(settings: SettingsDep) -> AgentModelsResponse:
    return AgentModelsResponse(
        default=settings.anthropic_model,
        models=[AgentModel.model_validate(info, from_attributes=True) for info in MODEL_CATALOG],
    )


@router.post(
    "/agent/ask",
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Unknown conversation"},
        status.HTTP_502_BAD_GATEWAY: {"description": "No answer"},
    },
)
async def agent_ask(
    request: AgentAskRequest, agent: CopilotAgentDep, account: AccountAccessDep
) -> AgentAskResponse:
    try:
        result = await agent.ask(request.question, request.thread_id, request.model, account)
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


@router.post("/agent/ask/stream", response_class=EventSourceResponse)
async def agent_ask_stream(
    request: AgentAskRequest, agent: CopilotAgentDep, account: AccountAccessDep
) -> AsyncIterator[ServerSentEvent]:
    try:
        async for event in agent.stream(
            request.question, request.thread_id, request.model, account
        ):
            match event:
                case AgentThread(thread_id=thread_id):
                    yield ServerSentEvent(event="thread", data={"thread_id": str(thread_id)})
                case AgentSources(documents=documents):
                    yield ServerSentEvent(
                        event="sources",
                        data=[
                            AgentSource.model_validate(document.metadata).model_dump()
                            for document in documents
                        ],
                    )
                case AgentToolCall(name=name, args=args):
                    yield ServerSentEvent(event="tool_call", data={"name": name, "input": args})
                case TextDelta(text=text):
                    yield ServerSentEvent(event="delta", data={"text": text})
    except (ConversationNotFoundError, AnswerUnavailableError) as error:
        yield ServerSentEvent(event="error", data={"detail": str(error)})
        return
    except anthropic.APIError:
        yield ServerSentEvent(event="error", data={"detail": API_FAILURE_DETAIL})
        return
    yield ServerSentEvent(event="done", data={})
