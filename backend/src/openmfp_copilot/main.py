from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext

import httpx2
from anthropic import AsyncAnthropic
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from openmfp_copilot.api import ask, health, libraries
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


def create_anthropic_client(settings: Settings) -> AsyncAnthropic:
    if settings.anthropic_api_key is None:
        return AsyncAnthropic()
    return AsyncAnthropic(api_key=settings.anthropic_api_key.get_secret_value())


def mcp_resources(app: FastAPI, settings: Settings) -> ServerResources:
    return ServerResources(
        readmes=ReadmeReader(app.state.github_client, KNOWN_LIBRARIES),
        search=DocumentSearch(app.state.embedder, app.state.session_factory),
        top_k=settings.rag_top_k,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    mcp_app = create_http_app(lambda: nullcontext(mcp_resources(app, settings)))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with (
            create_anthropic_client(settings) as anthropic_client,
            httpx2.AsyncClient() as github_http,
            database_sessions(settings) as session_factory,
        ):
            app.state.anthropic_client = anthropic_client
            app.state.github_client = GitHubClient(github_http)
            app.state.session_factory = session_factory
            app.state.embedder = create_embedder(settings)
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
    app.router.routes.extend(mcp_app.routes)
    return app


app = create_app()
