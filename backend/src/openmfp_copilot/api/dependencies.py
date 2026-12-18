from collections.abc import AsyncIterator
from typing import Annotated, cast

from anthropic import AsyncAnthropic
from fastapi import Depends, Request
from langfuse import Langfuse
from sqlalchemy.ext.asyncio import AsyncSession

from openmfp_copilot.agent.graph import CopilotAgent
from openmfp_copilot.ask.service import AskService
from openmfp_copilot.ask.tools import ToolExecutor
from openmfp_copilot.config import Settings, get_settings
from openmfp_copilot.db.session import SessionFactory
from openmfp_copilot.documents.embeddings import Embedder
from openmfp_copilot.documents.search import DocumentSearch
from openmfp_copilot.github.client import GitHubClient
from openmfp_copilot.libraries.repository import InMemoryLibraryRepository


def get_library_repository(request: Request) -> InMemoryLibraryRepository:
    return cast(InMemoryLibraryRepository, request.app.state.library_repository)


def get_anthropic_client(request: Request) -> AsyncAnthropic:
    return cast(AsyncAnthropic, request.app.state.anthropic_client)


def get_github_client(request: Request) -> GitHubClient:
    return cast(GitHubClient, request.app.state.github_client)


def get_langfuse(request: Request) -> Langfuse:
    return cast(Langfuse, request.app.state.langfuse)


def get_copilot_agent(request: Request) -> CopilotAgent:
    return cast(CopilotAgent, request.app.state.copilot_agent)


def get_embedder(request: Request) -> Embedder:
    return cast(Embedder, request.app.state.embedder)


def get_document_search(request: Request) -> DocumentSearch:
    session_factory = cast(SessionFactory, request.app.state.session_factory)
    return DocumentSearch(get_embedder(request), session_factory)


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    session_factory = cast(SessionFactory, request.app.state.session_factory)
    async with session_factory() as session:
        yield session


SettingsDep = Annotated[Settings, Depends(get_settings)]
LibraryRepositoryDep = Annotated[InMemoryLibraryRepository, Depends(get_library_repository)]
AnthropicClientDep = Annotated[AsyncAnthropic, Depends(get_anthropic_client)]
GitHubClientDep = Annotated[GitHubClient, Depends(get_github_client)]
SessionDep = Annotated[AsyncSession, Depends(get_session)]
DocumentSearchDep = Annotated[DocumentSearch, Depends(get_document_search)]
CopilotAgentDep = Annotated[CopilotAgent, Depends(get_copilot_agent)]
LangfuseDep = Annotated[Langfuse, Depends(get_langfuse)]


def get_ask_service(
    client: AnthropicClientDep,
    github: GitHubClientDep,
    settings: SettingsDep,
    repository: LibraryRepositoryDep,
    search: DocumentSearchDep,
    langfuse: LangfuseDep,
) -> AskService:
    libraries = repository.list()
    return AskService(
        client=client,
        model=settings.anthropic_model,
        effort=settings.anthropic_effort,
        libraries=libraries,
        tools=ToolExecutor(github, libraries, search, settings.rag_top_k),
        search=search,
        top_k=settings.rag_top_k,
        token_budget=settings.conversation_token_budget,
        langfuse=langfuse,
    )


AskServiceDep = Annotated[AskService, Depends(get_ask_service)]
