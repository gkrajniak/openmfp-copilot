from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

import anthropic
from fastapi import APIRouter, HTTPException, status
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel

from openmfp_copilot.agent.catalog import MODEL_CATALOG
from openmfp_copilot.agent.graph import (
    AgentSources,
    AgentThread,
    AgentToolCall,
    ConversationNotFoundError,
)
from openmfp_copilot.api.ask import API_FAILURE_DETAIL
from openmfp_copilot.api.dependencies import CopilotAgentDep, SettingsDep
from openmfp_copilot.ask.models import AskRequest, TextDelta
from openmfp_copilot.ask.service import AnswerUnavailableError
from openmfp_copilot.config import ClaudeModel

router = APIRouter(tags=["agent"])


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
async def agent_ask(request: AgentAskRequest, agent: CopilotAgentDep) -> AgentAskResponse:
    try:
        result = await agent.ask(request.question, request.thread_id, request.model)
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
    request: AgentAskRequest, agent: CopilotAgentDep
) -> AsyncIterator[ServerSentEvent]:
    try:
        async for event in agent.stream(request.question, request.thread_id, request.model):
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
