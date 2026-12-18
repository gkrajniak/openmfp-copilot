from collections.abc import Iterable

from anthropic.types.beta import BetaToolParam, BetaToolResultBlockParam, BetaToolUseBlock
from pydantic import BaseModel, Field, ValidationError

from openmfp_copilot.documents.readme import ReadmeReader, ReadmeUnavailableError
from openmfp_copilot.documents.search import SEARCH_ERRORS, DocumentSearch, format_documentation
from openmfp_copilot.github.client import GitHubClient
from openmfp_copilot.libraries.models import Library, Organization

GET_README_TOOL_NAME = "get_readme"
GET_DOCUMENT_TOOL_NAME = "get_document"
SEARCH_DOCS_TOOL_NAME = "search_docs"
NO_MATCHES = "No documentation matched the query."


class ToolError(Exception):
    pass


class ReadmeToolInput(BaseModel):
    organization: Organization
    name: str


class DocumentToolInput(BaseModel):
    organization: Organization
    name: str
    path: str


class SearchDocsToolInput(BaseModel):
    query: str = Field(min_length=1)


def build_get_readme_tool(libraries: Iterable[Library]) -> BetaToolParam:
    libraries = list(libraries)
    return {
        "name": GET_README_TOOL_NAME,
        "description": (
            "Read the README of one repository the copilot covers, as markdown from GitHub. "
            "Use it before answering a question about a repository's purpose, setup, "
            "configuration or API. When a question involves several repositories, call it "
            "for each of them in parallel."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "organization": {
                    "type": "string",
                    "enum": sorted({library.organization.value for library in libraries}),
                    "description": "GitHub organization that owns the repository.",
                },
                "name": {
                    "type": "string",
                    "enum": sorted({library.name for library in libraries}),
                    "description": "Repository name, e.g. portal-ui-lib.",
                },
            },
            "required": ["organization", "name"],
            "additionalProperties": False,
        },
    }


def build_get_document_tool(libraries: Iterable[Library]) -> BetaToolParam:
    libraries = list(libraries)
    return {
        "name": GET_DOCUMENT_TOOL_NAME,
        "description": (
            "Read one whole file from the docs/ folder of a repository the copilot covers, as "
            "markdown from GitHub. Use it when an excerpt comes from a docs/ file and the answer "
            "needs the rest of that file, such as the steps around it. The path is the part "
            "after organization/name in the excerpt's source, e.g. docs/readme-local-setup.md "
            "for openmfp/portal-ui-lib/docs/readme-local-setup.md."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "organization": {
                    "type": "string",
                    "enum": sorted({library.organization.value for library in libraries}),
                    "description": "GitHub organization that owns the repository.",
                },
                "name": {
                    "type": "string",
                    "enum": sorted({library.name for library in libraries}),
                    "description": "Repository name, e.g. portal-ui-lib.",
                },
                "path": {
                    "type": "string",
                    "description": "Path of the docs/ file, e.g. docs/readme-local-setup.md.",
                },
            },
            "required": ["organization", "name", "path"],
            "additionalProperties": False,
        },
    }


def build_search_docs_tool(top_k: int) -> BetaToolParam:
    return {
        "name": SEARCH_DOCS_TOOL_NAME,
        "description": (
            f"Search the documentation of the covered repositories by meaning and return the "
            f"{top_k} most relevant excerpts, most relevant first. Use it when the excerpts "
            "given with the question do not cover it, and search once per part when a "
            "question involves several repositories or topics. Phrase the query the way "
            "documentation would describe the topic."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to look for, e.g. 'build portal-server-lib'.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    }


class ToolExecutor:
    def __init__(
        self,
        github: GitHubClient,
        libraries: Iterable[Library],
        search: DocumentSearch,
        top_k: int,
    ) -> None:
        libraries = list(libraries)
        self._readmes = ReadmeReader(github, libraries)
        self._search = search
        self._top_k = top_k
        self.definitions: list[BetaToolParam] = [
            build_get_readme_tool(libraries),
            build_get_document_tool(libraries),
            build_search_docs_tool(top_k),
        ]

    async def run(self, tool_use: BetaToolUseBlock) -> BetaToolResultBlockParam:
        try:
            content = await self._dispatch(tool_use)
        except ToolError as error:
            return {
                "type": "tool_result",
                "tool_use_id": tool_use.id,
                "content": str(error),
                "is_error": True,
            }
        return {"type": "tool_result", "tool_use_id": tool_use.id, "content": content}

    async def _dispatch(self, tool_use: BetaToolUseBlock) -> str:
        if tool_use.name == GET_README_TOOL_NAME:
            return await self._get_readme(tool_use.input)
        if tool_use.name == GET_DOCUMENT_TOOL_NAME:
            return await self._get_document(tool_use.input)
        if tool_use.name == SEARCH_DOCS_TOOL_NAME:
            return await self._search_docs(tool_use.input)
        raise ToolError(f"Unknown tool '{tool_use.name}'")

    async def _search_docs(self, raw_input: object) -> str:
        try:
            tool_input = SearchDocsToolInput.model_validate(raw_input)
        except ValidationError as error:
            raise ToolError(f"Invalid input for {SEARCH_DOCS_TOOL_NAME}: {error}") from error
        try:
            matches = await self._search.search(tool_input.query, self._top_k)
        except SEARCH_ERRORS as error:
            raise ToolError("The documentation search failed") from error
        return format_documentation(matches) if matches else NO_MATCHES

    async def _get_document(self, raw_input: object) -> str:
        try:
            tool_input = DocumentToolInput.model_validate(raw_input)
        except ValidationError as error:
            raise ToolError(f"Invalid input for {GET_DOCUMENT_TOOL_NAME}: {error}") from error
        try:
            return await self._readmes.read_document(
                tool_input.organization, tool_input.name, tool_input.path
            )
        except ReadmeUnavailableError as error:
            raise ToolError(str(error)) from error

    async def _get_readme(self, raw_input: object) -> str:
        try:
            tool_input = ReadmeToolInput.model_validate(raw_input)
        except ValidationError as error:
            raise ToolError(f"Invalid input for {GET_README_TOOL_NAME}: {error}") from error

        try:
            return await self._readmes.read(tool_input.organization, tool_input.name)
        except ReadmeUnavailableError as error:
            raise ToolError(str(error)) from error
