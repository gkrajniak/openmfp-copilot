import argparse
import asyncio
import logging
import sys

import httpx2
from voyageai.error import InvalidRequestError

from openmfp_copilot.config import Settings, get_settings
from openmfp_copilot.db.session import database_sessions
from openmfp_copilot.documents.embeddings import create_embedder
from openmfp_copilot.documents.ingestion import Ingestion
from openmfp_copilot.github.client import (
    DocumentNotFoundError,
    GitHubClient,
    IncompleteFileListError,
    ReadmeNotFoundError,
)
from openmfp_copilot.libraries.repository import KNOWN_LIBRARIES

logger = logging.getLogger("openmfp_copilot.ingest")


INGESTION_ERRORS = (
    ReadmeNotFoundError,
    DocumentNotFoundError,
    IncompleteFileListError,
    httpx2.HTTPStatusError,
    InvalidRequestError,
)


async def ingest_all(settings: Settings, *, force: bool) -> int:
    ingested = unchanged = removed = failures = 0
    async with httpx2.AsyncClient() as http, database_sessions(settings) as session_factory:
        github = GitHubClient(http, settings.github_token)
        ingestion = Ingestion(github, create_embedder(settings), session_factory)
        for library in KNOWN_LIBRARIES:
            name = f"{library.organization}/{library.name}"
            try:
                result = await ingestion.ingest_library(library, force=force)
            except INGESTION_ERRORS as error:
                failures += 1
                logger.error("%s: failed: %s", name, error)
                continue
            for source_path, source in result.sources.items():
                if source.unchanged:
                    unchanged += 1
                    logger.info("%s/%s: unchanged, skipped", name, source_path)
                else:
                    ingested += 1
                    logger.info("%s/%s: %d chunks", name, source_path, source.chunks)
            for source_path in result.removed:
                removed += 1
                logger.info("%s/%s: removed, no longer on GitHub", name, source_path)
    logger.info(
        "%d libraries, %d failed; documents: %d ingested, %d unchanged, %d removed",
        len(KNOWN_LIBRARIES),
        failures,
        ingested,
        unchanged,
        removed,
    )
    return failures


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m openmfp_copilot.ingest",
        description=(
            "Embed the README and the docs/ files of every known library and store the chunks."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-ingest documents even when their content and embedding model are unchanged",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(format="%(levelname)s %(message)s")
    logger.setLevel(logging.INFO)
    failures = asyncio.run(ingest_all(get_settings(), force=args.force))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
