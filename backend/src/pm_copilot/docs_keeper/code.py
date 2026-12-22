import re
from dataclasses import dataclass
from pathlib import Path

import anyio
from anthropic.types.beta import BetaToolParam, BetaToolResultBlockParam, BetaToolUseBlock
from pydantic import BaseModel, Field, ValidationError

from pm_copilot.libraries.models import Library

LIST_FILES_TOOL_NAME = "list_files"
READ_FILE_TOOL_NAME = "read_file"
SEARCH_CODE_TOOL_NAME = "search_code"
SKIPPED_DIRECTORIES = frozenset({".git", "node_modules", "dist", "coverage", ".angular", ".nx"})
MAX_READ_LINES = 400
MAX_SEARCH_MATCHES = 60
MAX_SEARCHED_FILE_BYTES = 1_000_000
MAX_LISTED_ENTRIES = 300
EVIDENCE = re.compile(r"^(?P<path>[^:]+):(?P<start>\d+)(?:-(?P<end>\d+))?$")


class CodeToolError(Exception):
    pass


class CloneError(Exception):
    pass


def clone_url(library: Library) -> str:
    return f"https://github.com/{library.organization}/{library.github_repository}.git"


async def shallow_clone(library: Library, destination: Path) -> None:
    result = await anyio.run_process(
        ["git", "clone", "--quiet", "--depth", "1", clone_url(library), str(destination)],
        check=False,
    )
    if result.returncode != 0:
        raise CloneError(
            f"git clone of {clone_url(library)} failed: {result.stderr.decode().strip()}"
        )


class ListFilesInput(BaseModel):
    path: str


class ReadFileInput(BaseModel):
    path: str = Field(min_length=1)
    start_line: int = Field(ge=1)


class SearchCodeInput(BaseModel):
    pattern: str = Field(min_length=1)
    path: str


def _path_property(description: str) -> dict[str, str]:
    return {"type": "string", "description": description}


CODE_TOOL_DEFINITIONS: list[BetaToolParam] = [
    {
        "name": LIST_FILES_TOOL_NAME,
        "description": (
            "List the files and folders in one folder of the repository, relative to the "
            "repository root. Folders end with '/'. Use '' for the root."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"path": _path_property("Folder relative to the repository root.")},
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": READ_FILE_TOOL_NAME,
        "description": (
            f"Read up to {MAX_READ_LINES} lines of one file, starting at start_line, with line "
            "numbers. Cite evidence as path:line or path:start-end from these numbers."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "path": _path_property("File relative to the repository root."),
                "start_line": {"type": "integer", "description": "First line to read, from 1."},
            },
            "required": ["path", "start_line"],
            "additionalProperties": False,
        },
    },
    {
        "name": SEARCH_CODE_TOOL_NAME,
        "description": (
            "Search the files under a folder for a regular expression (Python syntax, case "
            f"sensitive) and return up to {MAX_SEARCH_MATCHES} matches as path:line: text. Use "
            "it to find where an environment variable, script, option or name is defined."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regular expression to find."},
                "path": _path_property("Folder to search, relative to the root; '' for all."),
            },
            "required": ["pattern", "path"],
            "additionalProperties": False,
        },
    },
]


@dataclass(frozen=True)
class EvidenceProblem:
    reference: str
    reason: str


class CodeTools:
    def __init__(self, root: Path) -> None:
        self._root = root.resolve()

    async def run(self, tool_use: BetaToolUseBlock) -> BetaToolResultBlockParam:
        try:
            content = await anyio.to_thread.run_sync(self._dispatch, tool_use)
        except CodeToolError as error:
            return {
                "type": "tool_result",
                "tool_use_id": tool_use.id,
                "content": str(error),
                "is_error": True,
            }
        return {"type": "tool_result", "tool_use_id": tool_use.id, "content": content}

    def check_evidence(self, reference: str) -> EvidenceProblem | None:
        match = EVIDENCE.fullmatch(reference.strip())
        if match is None:
            return EvidenceProblem(reference, "not in the form path:line or path:start-end")
        try:
            file = self._resolve(match["path"])
        except CodeToolError as error:
            return EvidenceProblem(reference, str(error))
        if not file.is_file():
            return EvidenceProblem(reference, "no such file")
        line_count = len(file.read_text(errors="replace").splitlines())
        last = int(match["end"] or match["start"])
        if int(match["start"]) < 1 or last > line_count or last < int(match["start"]):
            return EvidenceProblem(reference, f"the file has {line_count} lines")
        return None

    def _dispatch(self, tool_use: BetaToolUseBlock) -> str:
        try:
            if tool_use.name == LIST_FILES_TOOL_NAME:
                return self._list_files(ListFilesInput.model_validate(tool_use.input))
            if tool_use.name == READ_FILE_TOOL_NAME:
                return self._read_file(ReadFileInput.model_validate(tool_use.input))
            if tool_use.name == SEARCH_CODE_TOOL_NAME:
                return self._search_code(SearchCodeInput.model_validate(tool_use.input))
        except ValidationError as error:
            raise CodeToolError(f"Invalid input for {tool_use.name}: {error}") from error
        raise CodeToolError(f"Unknown tool '{tool_use.name}'")

    def _resolve(self, path: str) -> Path:
        resolved = (self._root / path.strip().lstrip("/")).resolve()
        if not resolved.is_relative_to(self._root):
            raise CodeToolError(f"'{path}' is outside the repository")
        return resolved

    def _relative(self, path: Path) -> str:
        return path.relative_to(self._root).as_posix()

    def _list_files(self, tool_input: ListFilesInput) -> str:
        folder = self._resolve(tool_input.path)
        if not folder.is_dir():
            raise CodeToolError(f"'{tool_input.path}' is not a folder")
        entries = sorted(
            f"{entry.name}/" if entry.is_dir() else entry.name
            for entry in folder.iterdir()
            if entry.name not in SKIPPED_DIRECTORIES
        )
        listed = entries[:MAX_LISTED_ENTRIES]
        more = len(entries) - len(listed)
        return "\n".join(listed + ([f"... and {more} more"] if more else [])) or "(empty)"

    def _read_file(self, tool_input: ReadFileInput) -> str:
        file = self._resolve(tool_input.path)
        if not file.is_file():
            raise CodeToolError(f"'{tool_input.path}' is not a file")
        lines = file.read_text(errors="replace").splitlines()
        if tool_input.start_line > max(len(lines), 1):
            raise CodeToolError(f"'{tool_input.path}' has only {len(lines)} lines")
        first = tool_input.start_line
        shown = lines[first - 1 : first - 1 + MAX_READ_LINES]
        numbered = [f"{number}: {line}" for number, line in enumerate(shown, start=first)]
        rest = len(lines) - (first - 1 + len(shown))
        if rest > 0:
            numbered.append(f"... {rest} more lines; read again from line {first + len(shown)}")
        return f"{self._relative(file)} ({len(lines)} lines)\n" + "\n".join(numbered)

    def _search_code(self, tool_input: SearchCodeInput) -> str:
        try:
            pattern = re.compile(tool_input.pattern)
        except re.error as error:
            raise CodeToolError(f"Invalid regular expression: {error}") from error
        folder = self._resolve(tool_input.path)
        if not folder.is_dir():
            raise CodeToolError(f"'{tool_input.path}' is not a folder")
        matches: list[str] = []
        for file in sorted(self._files_under(folder)):
            for number, line in enumerate(file.read_text(errors="replace").splitlines(), 1):
                if pattern.search(line):
                    matches.append(f"{self._relative(file)}:{number}: {line.strip()}")
                    if len(matches) == MAX_SEARCH_MATCHES:
                        return "\n".join([*matches, "... more matches; narrow the pattern"])
        return "\n".join(matches) or "No matches."

    def _files_under(self, folder: Path) -> list[Path]:
        files: list[Path] = []
        for current, directories, names in folder.walk():
            directories[:] = [name for name in directories if name not in SKIPPED_DIRECTORIES]
            for name in names:
                file = current / name
                if file.is_symlink() or file.stat().st_size > MAX_SEARCHED_FILE_BYTES:
                    continue
                if b"\0" in file.read_bytes()[:1024]:
                    continue
                files.append(file)
        return files
