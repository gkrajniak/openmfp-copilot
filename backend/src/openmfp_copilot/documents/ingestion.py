import hashlib
from dataclasses import dataclass

from openmfp_copilot.db.session import SessionFactory
from openmfp_copilot.documents.chunking import HEADING_SEPARATOR, split_markdown
from openmfp_copilot.documents.embeddings import Embedder
from openmfp_copilot.documents.repository import (
    DocumentChunkRepository,
    EmbeddedChunk,
    SourceFingerprint,
    SourceKey,
)
from openmfp_copilot.github.client import GitHubClient
from openmfp_copilot.libraries.models import Library

README_SOURCE = "README"


@dataclass(frozen=True)
class IngestionResult:
    unchanged: bool
    chunks: int = 0


@dataclass(frozen=True)
class LibraryIngestionResult:
    sources: dict[str, IngestionResult]
    removed: list[str]


def source_title(library: Library, source_path: str) -> str:
    title = f"{library.organization}/{library.name}"
    if source_path == README_SOURCE:
        return title
    return f"{title}{HEADING_SEPARATOR}{source_path}"


class Ingestion:
    def __init__(
        self, github: GitHubClient, embedder: Embedder, session_factory: SessionFactory
    ) -> None:
        self._github = github
        self._embedder = embedder
        self._session_factory = session_factory

    async def ingest_library(
        self, library: Library, *, force: bool = False
    ) -> LibraryIngestionResult:
        documents = await self._fetch_documents(library)
        sources = {
            source_path: await self._ingest_source(library, source_path, markdown, force=force)
            for source_path, markdown in documents.items()
        }
        async with self._session_factory() as session, session.begin():
            removed = await DocumentChunkRepository(session).remove_sources_except(
                library.organization, library.name, documents.keys()
            )
        return LibraryIngestionResult(sources=sources, removed=removed)

    async def _fetch_documents(self, library: Library) -> dict[str, str]:
        owner, repo = library.organization, library.github_repository
        documents = {README_SOURCE: await self._github.get_readme(owner, repo, library.directory)}
        prefix = library.path_in_repository("")
        for path in await self._github.list_markdown_files(owner, repo, library.docs_directory):
            documents[path.removeprefix(prefix)] = await self._github.get_file(owner, repo, path)
        return documents

    async def _ingest_source(
        self, library: Library, source_path: str, markdown: str, *, force: bool
    ) -> IngestionResult:
        source = SourceKey(library.organization, library.name, source_path)
        fingerprint = SourceFingerprint(
            content_sha256=hashlib.sha256(markdown.encode()).hexdigest(),
            embedding_model=self._embedder.model,
        )
        if not force and await self._stored_fingerprint(source) == fingerprint:
            return IngestionResult(unchanged=True)

        sections = split_markdown(markdown, source_title(library, source_path))
        texts = [section.text for section in sections]
        embeddings = await self._embedder.embed_documents(texts)
        chunks = [
            EmbeddedChunk(content=text, embedding=embedding)
            for text, embedding in zip(texts, embeddings, strict=True)
        ]
        async with self._session_factory() as session, session.begin():
            await DocumentChunkRepository(session).replace(source, fingerprint, chunks)
        return IngestionResult(unchanged=False, chunks=len(chunks))

    async def _stored_fingerprint(self, source: SourceKey) -> SourceFingerprint | None:
        async with self._session_factory() as session:
            return await DocumentChunkRepository(session).fingerprint(source)
