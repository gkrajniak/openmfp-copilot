from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from sqlalchemy.exc import SQLAlchemyError
from voyageai.error import VoyageError

from openmfp_copilot.db.session import SessionFactory
from openmfp_copilot.documents.embeddings import Embedder
from openmfp_copilot.documents.repository import ChunkMatch, DocumentChunkRepository

SEARCH_ERRORS = (VoyageError, SQLAlchemyError, OSError)


@runtime_checkable
class ChunkSearch(Protocol):
    async def search(self, question: str, limit: int | None) -> list[ChunkMatch]: ...


class DocumentSearch:
    def __init__(self, embedder: Embedder, session_factory: SessionFactory) -> None:
        self._embedder = embedder
        self._session_factory = session_factory

    async def search(self, question: str, limit: int | None) -> list[ChunkMatch]:
        embedding = await self._embedder.embed_query(question)
        async with self._session_factory() as session:
            return await DocumentChunkRepository(session).nearest(embedding, limit)


def format_documentation(matches: Sequence[ChunkMatch]) -> str:
    return "\n\n".join(
        f'<document source="{match.source.organization}/{match.source.repository}/'
        f'{match.source.source_path}">\n{match.content}\n</document>'
        for match in matches
    )
