from collections.abc import AsyncIterator

import anthropic
from fastapi import APIRouter, HTTPException, status
from fastapi.sse import EventSourceResponse, ServerSentEvent

from openmfp_copilot.api.dependencies import AskServiceDep
from openmfp_copilot.ask.models import Answer, ConversationRequest, Sources, TextDelta, ToolCall
from openmfp_copilot.ask.service import AnswerUnavailableError
from openmfp_copilot.documents.chunking import heading_path

router = APIRouter(tags=["ask"])

API_FAILURE_DETAIL = "The Claude API request failed"


@router.post("/ask", responses={status.HTTP_502_BAD_GATEWAY: {"description": "No answer"}})
async def ask(request: ConversationRequest, service: AskServiceDep) -> Answer:
    try:
        return await service.ask(request.question, request.history)
    except AnswerUnavailableError as error:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(error)) from error
    except anthropic.APIError as error:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, API_FAILURE_DETAIL) from error


@router.post("/ask/stream", response_class=EventSourceResponse)
async def ask_stream(
    request: ConversationRequest, service: AskServiceDep
) -> AsyncIterator[ServerSentEvent]:
    try:
        async for event in service.stream(request.question, request.history):
            match event:
                case Sources(chunks=chunks):
                    yield ServerSentEvent(
                        event="sources",
                        data=[
                            {
                                "organization": chunk.source.organization,
                                "repository": chunk.source.repository,
                                "source_path": chunk.source.source_path,
                                "chunk_index": chunk.chunk_index,
                                "heading": heading_path(chunk.content),
                                "distance": chunk.distance,
                            }
                            for chunk in chunks
                        ],
                    )
                case TextDelta(text=text):
                    yield ServerSentEvent(event="delta", data={"text": text})
                case ToolCall(name=name, input=tool_input):
                    yield ServerSentEvent(
                        event="tool_call", data={"name": name, "input": tool_input}
                    )
    except AnswerUnavailableError as error:
        yield ServerSentEvent(event="error", data={"detail": str(error)})
        return
    except anthropic.APIError:
        yield ServerSentEvent(event="error", data={"detail": API_FAILURE_DETAIL})
        return
    yield ServerSentEvent(event="done", data={})
