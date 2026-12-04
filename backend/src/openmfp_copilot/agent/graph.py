import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.tools import ToolException, tool
from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver

from openmfp_copilot.ask.service import (
    FALLBACK_BETA,
    MAX_TOKENS,
    MAX_TOOL_ROUNDS,
    AnswerUnavailableError,
    build_system_prompt,
)
from openmfp_copilot.ask.tools import (
    GET_README_TOOL_NAME,
    NO_MATCHES,
    SEARCH_DOCS_TOOL_NAME,
    ReadmeToolInput,
    SearchDocsToolInput,
)
from openmfp_copilot.config import Settings
from openmfp_copilot.documents.readme import ReadmeReader, ReadmeUnavailableError
from openmfp_copilot.documents.search import SEARCH_ERRORS
from openmfp_copilot.libraries.models import Library, Organization

MAX_MODEL_CALLS = MAX_TOOL_ROUNDS + 1
UNAVAILABLE_STOP_REASONS = ("refusal", "max_tokens")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentToolCall:
    name: str
    args: dict[str, Any]


class ConversationNotFoundError(Exception):
    def __init__(self, thread_id: UUID) -> None:
        super().__init__(f"No conversation with thread_id {thread_id}")
        self.thread_id = thread_id


@dataclass(frozen=True)
class AgentAnswer:
    thread_id: UUID
    answer: str
    sources: list[Document]
    tool_calls: list[AgentToolCall]


def create_chat_model(settings: Settings) -> ChatAnthropic:
    model = ChatAnthropic(
        model=settings.anthropic_model,
        max_tokens=MAX_TOKENS,
        output_config={"effort": settings.anthropic_effort},
        betas=[FALLBACK_BETA],
        model_kwargs={"fallbacks": "default"},
    )
    if settings.anthropic_api_key is not None:
        model.anthropic_api_key = settings.anthropic_api_key
    return model


def format_documents(documents: Sequence[Document]) -> str:
    return "\n\n".join(
        f'<document source="{document.metadata["organization"]}/'
        f'{document.metadata["repository"]}/{document.metadata["source_path"]}">\n'
        f"{document.page_content}\n</document>"
        for document in documents
    )


def build_prompt(question: str, documents: Sequence[Document]) -> str:
    if not documents:
        return question
    return f"<documentation>\n{format_documents(documents)}\n</documentation>\n\n{question}"


def build_tools(retriever: BaseRetriever, readmes: ReadmeReader) -> list[BaseTool]:
    @tool(
        SEARCH_DOCS_TOOL_NAME,
        description=(
            "Search the documentation of the covered repositories by meaning and return the "
            "most relevant excerpts, most relevant first. Use it when the excerpts given with "
            "the question do not cover it, and search once per part when a question involves "
            "several repositories or topics."
        ),
        args_schema=SearchDocsToolInput,
    )
    async def search_docs(query: str) -> str:
        try:
            documents = await retriever.ainvoke(query)
        except SEARCH_ERRORS as error:
            raise ToolException("The documentation search failed") from error
        return format_documents(documents) if documents else NO_MATCHES

    @tool(
        GET_README_TOOL_NAME,
        description=(
            "Read the whole README of one covered repository from GitHub, as markdown. "
            "Use it when the excerpts and search_docs do not give enough context."
        ),
        args_schema=ReadmeToolInput,
    )
    async def get_readme(organization: Organization, name: str) -> str:
        try:
            return await readmes.read(organization, name)
        except ReadmeUnavailableError as error:
            raise ToolException(str(error)) from error

    tools: list[BaseTool] = [search_docs, get_readme]
    for copilot_tool in tools:
        copilot_tool.handle_tool_error = True
    return tools


def thread_config(thread_id: UUID) -> RunnableConfig:
    return {"configurable": {"thread_id": str(thread_id)}}


def messages_from(messages: Sequence[BaseMessage], first_id: str) -> list[BaseMessage]:
    for index, message in enumerate(messages):
        if message.id == first_id:
            return list(messages[index:])
    return []


class CopilotAgent:
    def __init__(
        self,
        model: BaseChatModel,
        retriever: BaseRetriever,
        readmes: ReadmeReader,
        libraries: Sequence[Library],
        checkpointer: BaseCheckpointSaver[Any],
    ) -> None:
        self._retriever = retriever
        self._checkpointer = checkpointer
        self._graph = create_agent(
            model,
            tools=build_tools(retriever, readmes),
            system_prompt=build_system_prompt(libraries),
            middleware=[ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS, exit_behavior="error")],
            checkpointer=checkpointer,
        )

    async def ask(self, question: str, thread_id: UUID | None = None) -> AgentAnswer:
        if thread_id is None:
            thread_id = uuid4()
        elif await self._checkpointer.aget_tuple(thread_config(thread_id)) is None:
            raise ConversationNotFoundError(thread_id)
        config = thread_config(thread_id)
        sources = await self._retrieve(question)
        prompt = HumanMessage(build_prompt(question, sources), id=str(uuid4()))
        try:
            turn = await self._run(prompt, config)
        except Exception:
            await self._forget(prompt, config)
            raise
        return AgentAnswer(
            thread_id=thread_id,
            answer=turn[-1].text,
            sources=sources,
            tool_calls=[
                AgentToolCall(name=call["name"], args=call["args"])
                for message in turn
                if isinstance(message, AIMessage)
                for call in message.tool_calls
            ],
        )

    async def _run(self, prompt: HumanMessage, config: RunnableConfig) -> list[BaseMessage]:
        try:
            result = await self._graph.ainvoke({"messages": [prompt]}, config)
        except ModelCallLimitExceededError as error:
            raise AnswerUnavailableError("too many tool calls") from error

        turn = messages_from(result["messages"], str(prompt.id))
        final = turn[-1]
        if not isinstance(final, AIMessage):
            raise AnswerUnavailableError("no answer")
        stop_reason = final.response_metadata.get("stop_reason")
        if stop_reason in UNAVAILABLE_STOP_REASONS:
            raise AnswerUnavailableError(stop_reason)
        return turn

    async def _forget(self, prompt: HumanMessage, config: RunnableConfig) -> None:
        state = await self._graph.aget_state(config)
        turn = messages_from(state.values.get("messages", []), str(prompt.id))
        if turn:
            await self._graph.aupdate_state(
                config, {"messages": [RemoveMessage(id=str(message.id)) for message in turn]}
            )

    async def _retrieve(self, question: str) -> list[Document]:
        try:
            return await self._retriever.ainvoke(question)
        except SEARCH_ERRORS:
            logger.warning("Retrieval failed; answering without documentation", exc_info=True)
            return []
