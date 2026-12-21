from dataclasses import dataclass, field

import httpx2
import pytest
from pydantic import SecretStr

from pm_copilot.github.client import (
    DocumentNotFoundError,
    GitHubClient,
    IncompleteFileListError,
    ReadmeNotFoundError,
)

pytestmark = pytest.mark.anyio


@dataclass
class FakeGitHub:
    response: httpx2.Response
    requests: list[httpx2.Request] = field(default_factory=list)

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.response

    async def get_readme(
        self, owner: str = "openmfp", repo: str = "portal-ui-lib", directory: str = ""
    ) -> str:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(self)) as http:
            return await GitHubClient(http).get_readme(owner, repo, directory)

    def client(self, token: SecretStr | None = None) -> GitHubClient:
        return GitHubClient(httpx2.AsyncClient(transport=httpx2.MockTransport(self)), token)


async def test_get_readme_returns_raw_markdown() -> None:
    github = FakeGitHub(httpx2.Response(200, text="# Portal UI Lib\n"))

    assert await github.get_readme() == "# Portal UI Lib\n"


async def test_get_readme_requests_raw_readme_from_github_api() -> None:
    github = FakeGitHub(httpx2.Response(200, text="# Portal\n"))

    await github.get_readme(owner="platform-mesh", repo="portal")

    [request] = github.requests
    assert request.method == "GET"
    assert str(request.url) == "https://api.github.com/repos/platform-mesh/portal/readme"
    assert request.headers["Accept"] == "application/vnd.github.raw+json"
    assert request.headers["X-GitHub-Api-Version"] == "2022-11-28"
    assert request.headers["User-Agent"] == "platform-mesh-copilot"


async def test_get_readme_requests_readme_of_a_directory() -> None:
    github = FakeGitHub(httpx2.Response(200, text="# Portal UI Library\n"))

    await github.get_readme(owner="platform-mesh", repo="ui", directory="libs/portal-ui-lib")

    [request] = github.requests
    assert str(request.url) == (
        "https://api.github.com/repos/platform-mesh/ui/readme/libs/portal-ui-lib"
    )


async def test_get_readme_names_the_directory_when_its_readme_is_missing() -> None:
    github = FakeGitHub(httpx2.Response(404))

    with pytest.raises(ReadmeNotFoundError) as error:
        await github.get_readme(owner="platform-mesh", repo="ui", directory="apps/missing")

    assert str(error.value) == (
        "Repository 'platform-mesh/ui' in 'apps/missing' has no README or does not exist"
    )


async def test_get_readme_raises_not_found_for_missing_readme() -> None:
    github = FakeGitHub(httpx2.Response(404))

    with pytest.raises(ReadmeNotFoundError) as error:
        await github.get_readme(repo="does-not-exist")

    assert error.value.owner == "openmfp"
    assert error.value.repo == "does-not-exist"


async def test_get_readme_raises_on_rate_limit() -> None:
    github = FakeGitHub(httpx2.Response(403, headers={"X-RateLimit-Remaining": "0"}))

    with pytest.raises(httpx2.HTTPStatusError) as error:
        await github.get_readme()

    assert error.value.response.status_code == 403


async def test_requests_send_the_token_only_when_one_is_configured() -> None:
    github = FakeGitHub(httpx2.Response(200, text="# Readme\n"))

    await github.client().get_readme("openmfp", "portal")
    await github.client(SecretStr("ghp_example")).get_readme("openmfp", "portal")

    without_token, with_token = github.requests
    assert "Authorization" not in without_token.headers
    assert with_token.headers["Authorization"] == "Bearer ghp_example"


async def test_get_file_requests_the_raw_file_from_the_contents_api() -> None:
    github = FakeGitHub(httpx2.Response(200, text="# Luigi context\n"))

    text = await github.client().get_file(
        "openmfp", "portal-ui-lib", "docs/readme-luigi-context.md"
    )

    assert text == "# Luigi context\n"
    [request] = github.requests
    assert str(request.url) == (
        "https://api.github.com/repos/openmfp/portal-ui-lib/contents/docs/readme-luigi-context.md"
    )
    assert request.headers["Accept"] == "application/vnd.github.raw+json"


async def test_get_file_raises_not_found_for_a_missing_file() -> None:
    github = FakeGitHub(httpx2.Response(404))

    with pytest.raises(DocumentNotFoundError) as error:
        await github.client().get_file("openmfp", "portal", "docs/gone.md")

    assert str(error.value) == "Repository 'openmfp/portal' has no file 'docs/gone.md'"


async def test_list_markdown_files_returns_markdown_blobs_under_the_directory() -> None:
    tree = {
        "truncated": False,
        "tree": [
            {"path": "libs/portal-ui-lib/docs", "type": "tree"},
            {"path": "libs/portal-ui-lib/docs/b.md", "type": "blob"},
            {"path": "libs/portal-ui-lib/docs/guides/a.md", "type": "blob"},
            {"path": "libs/portal-ui-lib/docs/logo.png", "type": "blob"},
            {"path": "libs/portal-ui-lib/docs-old/c.md", "type": "blob"},
            {"path": "docs/root.md", "type": "blob"},
        ],
    }
    github = FakeGitHub(httpx2.Response(200, json=tree))

    paths = await github.client().list_markdown_files(
        "platform-mesh", "ui", "libs/portal-ui-lib/docs"
    )

    assert paths == ["libs/portal-ui-lib/docs/b.md", "libs/portal-ui-lib/docs/guides/a.md"]
    [request] = github.requests
    assert str(request.url) == (
        "https://api.github.com/repos/platform-mesh/ui/git/trees/HEAD?recursive=1"
    )


async def test_list_markdown_files_refuses_a_truncated_file_list() -> None:
    github = FakeGitHub(httpx2.Response(200, json={"truncated": True, "tree": []}))

    with pytest.raises(IncompleteFileListError):
        await github.client().list_markdown_files("platform-mesh", "ui", "docs")
