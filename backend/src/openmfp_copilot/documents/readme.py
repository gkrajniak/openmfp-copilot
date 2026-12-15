from collections.abc import Iterable

import httpx2

from openmfp_copilot.github.client import GitHubClient, ReadmeNotFoundError
from openmfp_copilot.libraries.models import Library, Organization


class ReadmeUnavailableError(Exception):
    pass


class ReadmeReader:
    def __init__(self, github: GitHubClient, libraries: Iterable[Library]) -> None:
        self._github = github
        self._libraries = {(library.organization, library.name): library for library in libraries}

    async def read(self, organization: Organization, name: str) -> str:
        library = self._libraries.get((organization, name))
        if library is None:
            raise ReadmeUnavailableError(
                f"'{organization}/{name}' is not a repository the copilot covers"
            )
        try:
            return await self._github.get_readme(
                organization, library.github_repository, library.directory
            )
        except ReadmeNotFoundError as error:
            raise ReadmeUnavailableError(str(error)) from error
        except httpx2.HTTPStatusError as error:
            raise ReadmeUnavailableError(
                f"GitHub returned status {error.response.status_code} for '{organization}/{name}'"
            ) from error
        except httpx2.HTTPError as error:
            raise ReadmeUnavailableError(
                f"GitHub request for '{organization}/{name}' failed"
            ) from error
