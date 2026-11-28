import pytest
from langchain_core.documents import Document

from openmfp_copilot.agent.retriever import DocumentChunkRetriever
from openmfp_copilot.documents.search import ChunkSearch, DocumentSearch
from openmfp_copilot.libraries.models import Organization
from tests.fakes import FakeSearch, chunk_match

pytestmark = pytest.mark.anyio


def retriever(search: FakeSearch, k: int = 8) -> DocumentChunkRetriever:
    return DocumentChunkRetriever(search=search, k=k)


async def test_retriever_returns_chunks_as_langchain_documents() -> None:
    search = FakeSearch(
        matches=[
            chunk_match(
                "portal-server-lib",
                "Build",
                "npm run build",
                organization=Organization.PLATFORM_MESH,
                chunk_index=2,
                distance=0.519,
            )
        ]
    )

    documents = await retriever(search, k=5).ainvoke("build portal-server-lib")

    assert search.calls == [("build portal-server-lib", 5)]
    assert documents == [
        Document(
            id="platform-mesh/portal-server-lib/README#2",
            page_content="platform-mesh/portal-server-lib > Build\n\nnpm run build",
            metadata={
                "organization": "platform-mesh",
                "repository": "portal-server-lib",
                "source_path": "README",
                "chunk_index": 2,
                "heading": "platform-mesh/portal-server-lib > Build",
                "distance": 0.519,
            },
        )
    ]


def test_document_search_and_the_fake_satisfy_the_search_protocol() -> None:
    assert issubclass(DocumentSearch, ChunkSearch)
    assert isinstance(FakeSearch(), ChunkSearch)


async def test_retriever_returns_no_documents_when_nothing_matches() -> None:
    assert await retriever(FakeSearch()).ainvoke("kubernetes") == []


def test_retriever_is_async_only() -> None:
    with pytest.raises(NotImplementedError, match="use ainvoke"):
        retriever(FakeSearch()).invoke("build")


def test_retriever_rejects_a_non_positive_k() -> None:
    with pytest.raises(ValueError, match="greater than 0"):
        retriever(FakeSearch(), k=0)
