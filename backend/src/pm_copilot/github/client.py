from urllib.parse import quote

import httpx2
from pydantic import SecretStr

GITHUB_API_URL = "https://api.github.com"
GITHUB_API_VERSION = "2022-11-28"
USER_AGENT = "platform-mesh-copilot"
RAW_MEDIA_TYPE = "application/vnd.github.raw+json"
JSON_MEDIA_TYPE = "application/vnd.github+json"


class ReadmeNotFoundError(Exception):
    def __init__(self, owner: str, repo: str, directory: str = "") -> None:
        location = f"'{owner}/{repo}'" + (f" in '{directory}'" if directory else "")
        super().__init__(f"Repository {location} has no README or does not exist")
        self.owner = owner
        self.repo = repo
        self.directory = directory


class DocumentNotFoundError(Exception):
    def __init__(self, owner: str, repo: str, path: str) -> None:
        super().__init__(f"Repository '{owner}/{repo}' has no file '{path}'")
        self.owner = owner
        self.repo = repo
        self.path = path


class IncompleteFileListError(Exception):
    def __init__(self, owner: str, repo: str) -> None:
        super().__init__(f"GitHub returned an incomplete file list for '{owner}/{repo}'")
        self.owner = owner
        self.repo = repo


class GitHubClient:
    def __init__(self, http: httpx2.AsyncClient, token: SecretStr | None = None) -> None:
        self._http = http
        self._token = token

    async def get_readme(self, owner: str, repo: str, directory: str = "") -> str:
        url = f"{GITHUB_API_URL}/repos/{owner}/{repo}/readme"
        response = await self._get(
            f"{url}/{quote(directory)}" if directory else url, RAW_MEDIA_TYPE
        )
        if response.status_code == httpx2.codes.NOT_FOUND:
            raise ReadmeNotFoundError(owner, repo, directory)
        response.raise_for_status()
        return response.text

    async def get_file(self, owner: str, repo: str, path: str) -> str:
        response = await self._get(
            f"{GITHUB_API_URL}/repos/{owner}/{repo}/contents/{quote(path)}", RAW_MEDIA_TYPE
        )
        if response.status_code == httpx2.codes.NOT_FOUND:
            raise DocumentNotFoundError(owner, repo, path)
        response.raise_for_status()
        return response.text

    async def list_markdown_files(self, owner: str, repo: str, directory: str) -> list[str]:
        response = await self._get(
            f"{GITHUB_API_URL}/repos/{owner}/{repo}/git/trees/HEAD?recursive=1", JSON_MEDIA_TYPE
        )
        response.raise_for_status()
        tree = response.json()
        if tree.get("truncated"):
            raise IncompleteFileListError(owner, repo)
        prefix = f"{directory}/" if directory else ""
        return sorted(
            entry["path"]
            for entry in tree["tree"]
            if entry["type"] == "blob"
            and entry["path"].startswith(prefix)
            and entry["path"].endswith(".md")
        )

    async def _get(self, url: str, accept: str) -> httpx2.Response:
        headers = {
            "Accept": accept,
            "X-GitHub-Api-Version": GITHUB_API_VERSION,
            "User-Agent": USER_AGENT,
        }
        if self._token is not None:
            headers["Authorization"] = f"Bearer {self._token.get_secret_value()}"
        return await self._http.get(url, headers=headers)
