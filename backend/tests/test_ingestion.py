from dataclasses import dataclass, field
from typing import Any, cast

import httpx2
import pytest
from sqlalchemy import select
from voyageai.client_async import AsyncClient

from openmfp_copilot.db.session import SessionFactory
from openmfp_copilot.documents.embeddings import Embedder
from openmfp_copilot.documents.ingestion import (
    Ingestion,
    IngestionResult,
    LibraryIngestionResult,
)
from openmfp_copilot.documents.models import EMBEDDING_DIMENSIONS, DocumentChunk, DocumentSource
from openmfp_copilot.github.client import (
    DocumentNotFoundError,
    GitHubClient,
    IncompleteFileListError,
    ReadmeNotFoundError,
)
from openmfp_copilot.ingest import parse_args
from openmfp_copilot.libraries.models import Library
from openmfp_copilot.libraries.repository import KNOWN_LIBRARIES

pytestmark = pytest.mark.anyio


def known_library(organization: str, name: str) -> Library:
    return next(
        library
        for library in KNOWN_LIBRARIES
        if (library.organization, library.name) == (organization, name)
    )


PORTAL_UI_LIB = known_library("openmfp", "portal-ui-lib")
README = "# Portal UI Library\nAngular library.\n## Install\nnpm install @openmfp/portal-ui-lib\n"
README_SHA256 = "364c23a410c63037eca2c828c037f70309ebd07949f6171ad1d3ae35ed1b0872"


@dataclass
class FakeVoyage:
    texts: list[str] = field(default_factory=list)

    async def embed(self, texts: list[str], **kwargs: Any) -> Any:
        self.texts += texts

        def one_hot(position: int) -> list[float]:
            vector = [0.0] * EMBEDDING_DIMENSIONS
            vector[position] = 1.0
            return vector

        return type("Result", (), {"embeddings": [one_hot(i) for i in range(len(texts))]})


@dataclass
class Setup:
    session_factory: SessionFactory
    voyage: FakeVoyage = field(default_factory=FakeVoyage)
    requests: list[httpx2.Request] = field(default_factory=list)

    async def ingest(
        self,
        response: httpx2.Response | None = None,
        *,
        library: Library = PORTAL_UI_LIB,
        model: str = "voyage-4",
        force: bool = False,
    ) -> IngestionResult:
        result = await self.ingest_library(response, library=library, model=model, force=force)
        return result.sources["README"]

    async def ingest_library(
        self,
        readme: httpx2.Response | None = None,
        *,
        library: Library = PORTAL_UI_LIB,
        files: dict[str, httpx2.Response] | None = None,
        tree: httpx2.Response | None = None,
        model: str = "voyage-4",
        force: bool = False,
    ) -> LibraryIngestionResult:
        files = files or {}
        listing = tree or httpx2.Response(
            200,
            json={
                "truncated": False,
                "tree": [{"path": path, "type": "blob"} for path in files]
                + [{"path": "src/README.md", "type": "blob"}, {"path": "docs", "type": "tree"}],
            },
        )

        def serve(request: httpx2.Request) -> httpx2.Response:
            self.requests.append(request)
            path = request.url.path
            if "/git/trees/" in path:
                return listing
            if "/contents/" in path:
                return files[path.split("/contents/", 1)[1]]
            return readme or httpx2.Response(200, text=README)

        http = httpx2.AsyncClient(transport=httpx2.MockTransport(serve))
        embedder = Embedder(cast(AsyncClient, self.voyage), model)
        ingestion = Ingestion(GitHubClient(http), embedder, self.session_factory)
        return await ingestion.ingest_library(library, force=force)

    async def source_paths(self) -> list[tuple[str, str]]:
        async with self.session_factory() as session:
            rows = await session.execute(
                select(DocumentSource.repository, DocumentSource.source_path)
            )
        return sorted((repository, source_path) for repository, source_path in rows)

    async def chunk_ids(self) -> list[int]:
        async with self.session_factory() as session:
            return list(
                (await session.scalars(select(DocumentChunk.id).order_by(DocumentChunk.id))).all()
            )


@pytest.fixture
def setup(session_factory: SessionFactory) -> Setup:
    return Setup(session_factory)


async def test_ingest_readme_stores_one_embedded_chunk_per_section(setup: Setup) -> None:
    result = await setup.ingest()

    assert result == IngestionResult(unchanged=False, chunks=2)
    expected = [
        "openmfp/portal-ui-lib > Portal UI Library\n\nAngular library.",
        "openmfp/portal-ui-lib > Portal UI Library > Install\n\nnpm install @openmfp/portal-ui-lib",
    ]
    assert setup.voyage.texts == expected
    async with setup.session_factory() as session:
        rows = (
            await session.execute(
                select(
                    DocumentChunk.repository,
                    DocumentChunk.source_path,
                    DocumentChunk.chunk_index,
                    DocumentChunk.content,
                ).order_by(DocumentChunk.chunk_index)
            )
        ).all()
    assert [tuple(row) for row in rows] == [
        ("portal-ui-lib", "README", 0, expected[0]),
        ("portal-ui-lib", "README", 1, expected[1]),
    ]


async def test_ingest_readme_stores_a_monorepo_library_under_its_own_name(setup: Setup) -> None:
    await setup.ingest(library=known_library("platform-mesh", "portal-ui-lib"))

    readme_request, tree_request = setup.requests
    assert readme_request.url.path == "/repos/platform-mesh/ui/readme/libs/portal-ui-lib"
    assert tree_request.url.path == "/repos/platform-mesh/ui/git/trees/HEAD"
    assert setup.voyage.texts[0].startswith("platform-mesh/portal-ui-lib > Portal UI Library\n")
    async with setup.session_factory() as session:
        source = (await session.scalars(select(DocumentSource))).one()
    assert (source.organization, source.repository, source.source_path) == (
        "platform-mesh",
        "portal-ui-lib",
        "README",
    )


async def test_ingest_readme_records_sha256_of_the_readme_and_the_model(setup: Setup) -> None:
    await setup.ingest()

    async with setup.session_factory() as session:
        source = (await session.scalars(select(DocumentSource))).one()
    assert (source.repository, source.source_path) == ("portal-ui-lib", "README")
    assert source.content_sha256 == README_SHA256
    assert source.embedding_model == "voyage-4"
    assert source.ingested_at is not None


async def test_ingest_readme_skips_unchanged_readme_without_embedding(setup: Setup) -> None:
    await setup.ingest()
    ids_before = await setup.chunk_ids()
    setup.voyage.texts.clear()

    result = await setup.ingest()

    assert result == IngestionResult(unchanged=True)
    assert setup.voyage.texts == []
    assert await setup.chunk_ids() == ids_before


async def test_ingest_readme_reingests_when_readme_changes(setup: Setup) -> None:
    await setup.ingest()

    result = await setup.ingest(httpx2.Response(200, text=README + "## License\nApache-2.0\n"))

    assert result == IngestionResult(unchanged=False, chunks=3)


async def test_ingest_readme_reingests_when_embedding_model_changes(setup: Setup) -> None:
    await setup.ingest()

    result = await setup.ingest(model="voyage-4-large")

    assert result == IngestionResult(unchanged=False, chunks=2)


async def test_ingest_readme_reingests_unchanged_readme_when_forced(setup: Setup) -> None:
    await setup.ingest()
    ids_before = await setup.chunk_ids()

    result = await setup.ingest(force=True)

    assert result == IngestionResult(unchanged=False, chunks=2)
    assert await setup.chunk_ids() != ids_before


async def test_ingest_readme_keeps_existing_chunks_when_readme_is_missing(setup: Setup) -> None:
    await setup.ingest()
    ids_before = await setup.chunk_ids()
    setup.voyage.texts.clear()

    with pytest.raises(ReadmeNotFoundError):
        await setup.ingest(httpx2.Response(404))

    assert setup.voyage.texts == []
    assert await setup.chunk_ids() == ids_before


async def test_ingest_library_stores_each_docs_file_as_its_own_source(setup: Setup) -> None:
    files = {
        "libs/portal-ui-lib/docs/readme-generic-ui.md": httpx2.Response(
            200, text="# Generic UI\nReuse the components.\n"
        ),
        "libs/portal-ui-lib/docs/guides/setup.md": httpx2.Response(200, text="# Setup\nRun it.\n"),
        "libs/portal-server-lib/docs/other.md": httpx2.Response(200, text="# Other\n"),
        "docs/workspace.md": httpx2.Response(200, text="# Workspace\n"),
    }

    result = await setup.ingest_library(
        library=known_library("platform-mesh", "portal-ui-lib"), files=files
    )

    assert result == LibraryIngestionResult(
        sources={
            "README": IngestionResult(unchanged=False, chunks=2),
            "docs/guides/setup.md": IngestionResult(unchanged=False, chunks=1),
            "docs/readme-generic-ui.md": IngestionResult(unchanged=False, chunks=1),
        },
        removed=[],
    )
    assert setup.voyage.texts[2:] == [
        "platform-mesh/portal-ui-lib > docs/guides/setup.md > Setup\n\nRun it.",
        "platform-mesh/portal-ui-lib > docs/readme-generic-ui.md > Generic UI\n\n"
        "Reuse the components.",
    ]
    assert await setup.source_paths() == [
        ("portal-ui-lib", "README"),
        ("portal-ui-lib", "docs/guides/setup.md"),
        ("portal-ui-lib", "docs/readme-generic-ui.md"),
    ]


async def test_ingest_library_removes_documents_that_are_gone_from_github(setup: Setup) -> None:
    guide = {"docs/guide.md": httpx2.Response(200, text="# Guide\nText.\n")}
    await setup.ingest_library(files=guide)
    ids_before = await setup.chunk_ids()

    result = await setup.ingest_library()

    assert result.removed == ["docs/guide.md"]
    assert result.sources == {"README": IngestionResult(unchanged=True)}
    assert await setup.source_paths() == [("portal-ui-lib", "README")]
    assert len(await setup.chunk_ids()) == len(ids_before) - 1


async def test_ingest_library_changes_nothing_when_a_docs_file_cannot_be_read(
    setup: Setup,
) -> None:
    await setup.ingest()
    ids_before = await setup.chunk_ids()
    setup.voyage.texts.clear()

    with pytest.raises(DocumentNotFoundError):
        await setup.ingest_library(
            httpx2.Response(200, text=README + "## License\nApache-2.0\n"),
            files={"docs/guide.md": httpx2.Response(404)},
        )

    assert setup.voyage.texts == []
    assert await setup.chunk_ids() == ids_before


async def test_ingest_library_fails_on_an_incomplete_file_list(setup: Setup) -> None:
    with pytest.raises(IncompleteFileListError):
        await setup.ingest_library(tree=httpx2.Response(200, json={"truncated": True, "tree": []}))

    assert await setup.source_paths() == []


def test_ingest_command_accepts_force_flag() -> None:
    assert parse_args([]).force is False
    assert parse_args(["--force"]).force is True
