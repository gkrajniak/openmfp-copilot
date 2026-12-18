from dataclasses import dataclass, field
from typing import cast

import httpx2
import pytest
from anthropic.types.beta import BetaToolUseBlock

from openmfp_copilot.ask.tools import NO_MATCHES, ToolExecutor
from openmfp_copilot.documents.search import DocumentSearch
from openmfp_copilot.github.client import GitHubClient
from openmfp_copilot.libraries.models import Organization
from openmfp_copilot.libraries.repository import KNOWN_LIBRARIES
from tests.fakes import FakeSearch, chunk_match, get_document_call, get_readme_call

pytestmark = pytest.mark.anyio


@dataclass
class FakeGitHub:
    response: httpx2.Response = field(default_factory=lambda: httpx2.Response(200, text="# Readme"))
    requests: list[httpx2.Request] = field(default_factory=list)

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.response

    def executor(self, search: FakeSearch | None = None) -> ToolExecutor:
        http = httpx2.AsyncClient(transport=httpx2.MockTransport(self))
        documents = cast(DocumentSearch, search or FakeSearch())
        return ToolExecutor(GitHubClient(http), KNOWN_LIBRARIES, documents, 8)


def search_docs_call(query: object) -> BetaToolUseBlock:
    return BetaToolUseBlock(
        id="toolu_3", name="search_docs", input={"query": query}, type="tool_use"
    )


def test_get_readme_definition_is_strict_and_limited_to_known_repositories() -> None:
    [definition, _, _] = FakeGitHub().executor().definitions

    assert definition["name"] == "get_readme"
    assert definition.get("strict") is True
    schema = definition["input_schema"]
    assert schema.get("additionalProperties") is False
    assert schema.get("required") == ["organization", "name"]
    assert schema.get("properties") == {
        "organization": {
            "type": "string",
            "enum": ["openmfp", "platform-mesh"],
            "description": "GitHub organization that owns the repository.",
        },
        "name": {
            "type": "string",
            "enum": [
                "create-micro-frontend",
                "generic-resource-ui",
                "iam-ui",
                "marketplace-ui",
                "portal",
                "portal-server-lib",
                "portal-ui-lib",
                "ui",
                "webcomponents",
            ],
            "description": "Repository name, e.g. portal-ui-lib.",
        },
    }


async def test_get_readme_returns_readme_as_tool_result() -> None:
    github = FakeGitHub(httpx2.Response(200, text="# Portal UI Library\n"))

    result = await github.executor().run(get_readme_call("openmfp", "portal-ui-lib"))

    assert result == {
        "type": "tool_result",
        "tool_use_id": "toolu_1",
        "content": "# Portal UI Library\n",
    }
    [request] = github.requests
    assert request.url.path == "/repos/openmfp/portal-ui-lib/readme"


async def test_get_readme_reads_a_monorepo_library_from_its_directory() -> None:
    github = FakeGitHub()

    await github.executor().run(get_readme_call("platform-mesh", "portal-ui-lib"))

    [request] = github.requests
    assert request.url.path == "/repos/platform-mesh/ui/readme/libs/portal-ui-lib"


async def test_get_readme_rejects_repository_outside_scope_without_calling_github() -> None:
    github = FakeGitHub()

    result = await github.executor().run(get_readme_call("platform-mesh", "webcomponents"))

    assert result == {
        "type": "tool_result",
        "tool_use_id": "toolu_1",
        "content": "'platform-mesh/webcomponents' is not a repository the copilot covers",
        "is_error": True,
    }
    assert github.requests == []


async def test_get_readme_reports_missing_readme_as_error() -> None:
    github = FakeGitHub(httpx2.Response(404))

    result = await github.executor().run(get_readme_call("openmfp", "portal"))

    assert result.get("is_error") is True
    assert result.get("content") == "Repository 'openmfp/portal' has no README or does not exist"


async def test_get_readme_reports_github_failure_as_error() -> None:
    github = FakeGitHub(httpx2.Response(403, headers={"X-RateLimit-Remaining": "0"}))

    result = await github.executor().run(get_readme_call("openmfp", "portal"))

    assert result.get("is_error") is True
    assert result.get("content") == "GitHub returned status 403 for 'openmfp/portal'"


def test_get_document_definition_is_strict_and_asks_for_the_path() -> None:
    [readme, definition, _] = FakeGitHub().executor().definitions

    assert definition["name"] == "get_document"
    assert definition.get("strict") is True
    schema = definition["input_schema"]
    assert schema.get("additionalProperties") is False
    assert schema.get("required") == ["organization", "name", "path"]
    readme_properties = cast(dict[str, object], readme["input_schema"].get("properties"))
    assert schema.get("properties") == {
        **readme_properties,
        "path": {
            "type": "string",
            "description": "Path of the docs/ file, e.g. docs/readme-local-setup.md.",
        },
    }


async def test_get_document_returns_the_docs_file_as_tool_result() -> None:
    github = FakeGitHub(httpx2.Response(200, text="# Local extension development\n"))

    result = await github.executor().run(
        get_document_call("openmfp", "portal-ui-lib", "docs/readme-local-setup.md")
    )

    assert result == {
        "type": "tool_result",
        "tool_use_id": "toolu_4",
        "content": "# Local extension development\n",
    }
    [request] = github.requests
    assert request.url.path == "/repos/openmfp/portal-ui-lib/contents/docs/readme-local-setup.md"


async def test_get_document_reads_a_monorepo_file_below_the_library_directory() -> None:
    github = FakeGitHub()

    await github.executor().run(
        get_document_call("platform-mesh", "portal-ui-lib", "docs/readme-generic-ui.md")
    )

    [request] = github.requests
    assert request.url.path == (
        "/repos/platform-mesh/ui/contents/libs/portal-ui-lib/docs/readme-generic-ui.md"
    )


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "AGENTS.md",
        "docs/../AGENTS.md",
        "docs/./guide.md",
        "/docs/guide.md",
        "docs/guide.txt",
        "docs/.hidden.md",
        "docs/",
        "src/docs/guide.md",
        "docs\\guide.md",
        "docs/guide.md?ref=evil",
    ],
)
async def test_get_document_reads_only_markdown_files_in_the_docs_folder(path: str) -> None:
    github = FakeGitHub()

    result = await github.executor().run(get_document_call("openmfp", "portal-ui-lib", path))

    assert result.get("is_error") is True
    assert str(result.get("content")).startswith(f"'{path}' is not a docs/ file")
    assert github.requests == []


async def test_get_document_reads_files_in_docs_subfolders() -> None:
    github = FakeGitHub()

    result = await github.executor().run(
        get_document_call("openmfp", "portal", "docs/guides/v1.2/setup_local.md")
    )

    assert result.get("is_error") is None
    [request] = github.requests
    assert request.url.path == "/repos/openmfp/portal/contents/docs/guides/v1.2/setup_local.md"


async def test_get_document_rejects_repository_outside_scope_without_calling_github() -> None:
    github = FakeGitHub()

    result = await github.executor().run(
        get_document_call("platform-mesh", "webcomponents", "docs/guide.md")
    )

    assert result.get("is_error") is True
    assert result.get("content") == (
        "'platform-mesh/webcomponents' is not a repository the copilot covers"
    )
    assert github.requests == []


async def test_get_document_reports_a_missing_file_as_error() -> None:
    github = FakeGitHub(httpx2.Response(404))

    result = await github.executor().run(
        get_document_call("openmfp", "portal-ui-lib", "docs/gone.md")
    )

    assert result.get("is_error") is True
    assert result.get("content") == "Repository 'openmfp/portal-ui-lib' has no file 'docs/gone.md'"


async def test_get_document_reports_invalid_input_as_error() -> None:
    call = BetaToolUseBlock(
        id="toolu_4",
        name="get_document",
        input={"organization": "openmfp", "name": "portal"},
        type="tool_use",
    )

    result = await FakeGitHub().executor().run(call)

    assert result.get("is_error") is True
    assert str(result.get("content")).startswith("Invalid input for get_document")


async def test_run_reports_invalid_input_as_error() -> None:
    result = await FakeGitHub().executor().run(get_readme_call("sap", "portal"))

    assert result.get("is_error") is True
    assert str(result.get("content")).startswith("Invalid input for get_readme")


async def test_run_reports_unknown_tool_as_error() -> None:
    call = BetaToolUseBlock(id="toolu_2", name="delete_repo", input={}, type="tool_use")

    result = await FakeGitHub().executor().run(call)

    assert result == {
        "type": "tool_result",
        "tool_use_id": "toolu_2",
        "content": "Unknown tool 'delete_repo'",
        "is_error": True,
    }


def test_search_docs_definition_is_strict_and_names_the_result_count() -> None:
    [_, _, definition] = FakeGitHub().executor().definitions

    assert definition["name"] == "search_docs"
    assert definition.get("strict") is True
    assert "8 most relevant excerpts" in definition.get("description", "")
    schema = definition["input_schema"]
    assert schema.get("required") == ["query"]
    assert schema.get("additionalProperties") is False


async def test_search_docs_returns_matching_excerpts_as_documents() -> None:
    search = FakeSearch(
        matches=[
            chunk_match("portal-server-lib", "Build", "npm run build"),
            chunk_match(
                "portal-server-lib",
                "Project setup",
                "npm install",
                organization=Organization.PLATFORM_MESH,
            ),
        ]
    )

    result = await FakeGitHub().executor(search).run(search_docs_call("build portal-server-lib"))

    assert search.calls == [("build portal-server-lib", 8)]
    assert result == {
        "type": "tool_result",
        "tool_use_id": "toolu_3",
        "content": (
            '<document source="openmfp/portal-server-lib/README">\n'
            "openmfp/portal-server-lib > Build\n\nnpm run build\n</document>\n\n"
            '<document source="platform-mesh/portal-server-lib/README">\n'
            "platform-mesh/portal-server-lib > Project setup\n\nnpm install\n</document>"
        ),
    }


async def test_search_docs_says_when_nothing_matches() -> None:
    result = await FakeGitHub().executor(FakeSearch()).run(search_docs_call("kubernetes"))

    assert result.get("content") == NO_MATCHES
    assert "is_error" not in result


async def test_search_docs_reports_a_failed_search_as_error() -> None:
    search = FakeSearch(error=OSError("connection refused"))

    result = await FakeGitHub().executor(search).run(search_docs_call("build"))

    assert result.get("is_error") is True
    assert result.get("content") == "The documentation search failed"


async def test_search_docs_rejects_an_empty_query() -> None:
    result = await FakeGitHub().executor().run(search_docs_call(""))

    assert result.get("is_error") is True
    assert str(result.get("content")).startswith("Invalid input for search_docs")
