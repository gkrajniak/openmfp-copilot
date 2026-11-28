from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, PositiveInt

from openmfp_copilot.documents.chunking import heading_path
from openmfp_copilot.documents.repository import ChunkMatch
from openmfp_copilot.documents.search import ChunkSearch


def to_document(match: ChunkMatch) -> Document:
    source = match.source
    return Document(
        id=f"{source.organization}/{source.repository}/{source.source_path}#{match.chunk_index}",
        page_content=match.content,
        metadata={
            "organization": str(source.organization),
            "repository": source.repository,
            "source_path": source.source_path,
            "chunk_index": match.chunk_index,
            "heading": heading_path(match.content),
            "distance": match.distance,
        },
    )


class DocumentChunkRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    search: ChunkSearch
    k: PositiveInt

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        raise NotImplementedError("DocumentChunkRetriever is async only; use ainvoke()")

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        return [to_document(match) for match in await self.search.search(query, self.k)]
