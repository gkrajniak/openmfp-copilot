import re
from collections.abc import Awaitable, Iterable

import httpx2

from openmfp_copilot.github.client import DocumentNotFoundError, GitHubClient, ReadmeNotFoundError
from openmfp_copilot.libraries.models import DOCS_DIRECTORY, Library, Organization

DOCS_FILE_PATTERN = re.compile(
    rf"^{DOCS_DIRECTORY}/([A-Za-z0-9_-][A-Za-z0-9._-]*/)*[A-Za-z0-9_-][A-Za-z0-9._-]*\.md$"
)


class ReadmeUnavailableError(Exception):
    pass


class ReadmeReader:
    def __init__(self, github: GitHubClient, libraries: Iterable[Library]) -> None:
        self._github = github
        self._libraries = {(library.organization, library.name): library for library in libraries}

    async def read(self, organization: Organization, name: str) -> str:
        library = self._library(organization, name)
        return await self._fetch(
            organization,
            name,
            self._github.get_readme(organization, library.github_repository, library.directory),
        )

    async def read_document(self, organization: Organization, name: str, path: str) -> str:
        library = self._library(organization, name)
        if not DOCS_FILE_PATTERN.fullmatch(path):
            raise ReadmeUnavailableError(
                f"'{path}' is not a {DOCS_DIRECTORY}/ file; give a path such as "
                f"'{DOCS_DIRECTORY}/guide.md' from the source of a search result"
            )
        return await self._fetch(
            organization,
            name,
            self._github.get_file(
                organization, library.github_repository, library.path_in_repository(path)
            ),
        )

    def _library(self, organization: Organization, name: str) -> Library:
        library = self._libraries.get((organization, name))
        if library is None:
            raise ReadmeUnavailableError(
                f"'{organization}/{name}' is not a repository the copilot covers"
            )
        return library

    async def _fetch(self, organization: Organization, name: str, request: Awaitable[str]) -> str:
        try:
            return await request
        except (ReadmeNotFoundError, DocumentNotFoundError) as error:
            raise ReadmeUnavailableError(str(error)) from error
        except httpx2.HTTPStatusError as error:
            raise ReadmeUnavailableError(
                f"GitHub returned status {error.response.status_code} for '{organization}/{name}'"
            ) from error
        except httpx2.HTTPError as error:
            raise ReadmeUnavailableError(
                f"GitHub request for '{organization}/{name}' failed"
            ) from error
