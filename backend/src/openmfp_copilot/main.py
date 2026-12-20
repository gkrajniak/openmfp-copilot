from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from typing import Any

import httpx2
from anthropic import AsyncAnthropic, OpenTelemetryOptions
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.base import BaseCheckpointSaver

from openmfp_copilot.agent.checkpoints import postgres_checkpoints
from openmfp_copilot.agent.graph import CopilotAgent, create_chat_models
from openmfp_copilot.agent.retriever import DocumentChunkRetriever
from openmfp_copilot.api import agent, ask, health, libraries
from openmfp_copilot.config import Settings, get_settings
from openmfp_copilot.db.session import database_sessions
from openmfp_copilot.documents.embeddings import create_embedder
from openmfp_copilot.documents.readme import ReadmeReader
from openmfp_copilot.documents.search import DocumentSearch
from openmfp_copilot.github.client import GitHubClient
from openmfp_copilot.libraries.repository import (
    KNOWN_LIBRARIES,
    InMemoryLibraryRepository,
)
from openmfp_copilot.mcp_server.http import create_http_app
from openmfp_copilot.mcp_server.server import ServerResources
from openmfp_copilot.observability import langchain_callbacks, langfuse_tracing

TRACE_CONTENT: OpenTelemetryOptions = {"traces": {"content_mode": "content"}}


def create_anthropic_client(settings: Settings) -> AsyncAnthropic:
    if settings.anthropic_api_key is None:
        return AsyncAnthropic(open_telemetry=TRACE_CONTENT)
    return AsyncAnthropic(
        api_key=settings.anthropic_api_key.get_secret_value(), open_telemetry=TRACE_CONTENT
    )


def mcp_resources(app: FastAPI, settings: Settings) -> ServerResources:
    return ServerResources(
        readmes=ReadmeReader(app.state.github_client, KNOWN_LIBRARIES),
        search=DocumentSearch(app.state.embedder, app.state.session_factory),
        top_k=settings.rag_top_k,
    )


def create_copilot_agent(
    app: FastAPI, settings: Settings, checkpointer: BaseCheckpointSaver[Any]
) -> CopilotAgent:
    search = DocumentSearch(app.state.embedder, app.state.session_factory)
    models = create_chat_models(settings, app.state.anthropic_client)
    return CopilotAgent(
        model=models[settings.anthropic_model],
        model_choices=models,
        retriever=DocumentChunkRetriever(search=search, k=settings.rag_top_k),
        readmes=ReadmeReader(app.state.github_client, KNOWN_LIBRARIES),
        libraries=KNOWN_LIBRARIES,
        checkpointer=checkpointer,
        summary_trigger_tokens=settings.conversation_token_budget,
        prompt_cache_ttl=settings.prompt_cache_ttl,
        langfuse=app.state.langfuse,
        callbacks=langchain_callbacks(settings),
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    mcp_app = create_http_app(lambda: nullcontext(mcp_resources(app, settings)))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with langfuse_tracing(settings) as langfuse:
            async with (
                create_anthropic_client(settings) as anthropic_client,
                httpx2.AsyncClient() as github_http,
                database_sessions(settings) as session_factory,
                postgres_checkpoints(settings.database_url) as checkpointer,
            ):
                app.state.langfuse = langfuse
                app.state.anthropic_client = anthropic_client
                app.state.github_client = GitHubClient(github_http, settings.github_token)
                app.state.session_factory = session_factory
                app.state.embedder = create_embedder(settings)
                app.state.copilot_agent = create_copilot_agent(app, settings, checkpointer)
                async with mcp_app.router.lifespan_context(mcp_app):
                    yield

    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    app.state.library_repository = InMemoryLibraryRepository(KNOWN_LIBRARIES)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(libraries.router)
    app.include_router(ask.router)
    app.include_router(agent.router)
    app.router.routes.extend(mcp_app.routes)
    return app


app = create_app()
