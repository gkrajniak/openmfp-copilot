from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from anthropic import AsyncAnthropic
from anthropic.types.beta import BetaToolUseBlock

from pm_copilot.docs_keeper.code import (
    MAX_READ_LINES,
    CodeTools,
    clone_url,
)
from pm_copilot.docs_keeper.verify import (
    SUBMIT_CODE_CHECK,
    ClaimVerdict,
    CodeCheck,
    CodeVerifier,
    VerifyError,
    build_verify_prompt,
    evidence_problems,
)
from pm_copilot.libraries.repository import KNOWN_LIBRARIES

pytestmark = pytest.mark.anyio

MODEL = "claude-opus-5-5"
MAIN_TS = "import { PortalModule } from '@openmfp/portal-server-lib';\nconst port = 4200;\n"


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.ts").write_text(MAIN_TS)
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.js").write_text("const port = 4200;\n")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\0\0port")
    return tmp_path


def tool_use(name: str, **tool_input: object) -> BetaToolUseBlock:
    return BetaToolUseBlock(id="toolu_1", name=name, input=tool_input, type="tool_use")


async def run(tools: CodeTools, name: str, **tool_input: object) -> Any:
    return await tools.run(tool_use(name, **tool_input))


def test_clone_url_uses_the_repository_of_a_monorepo_library() -> None:
    library = next(lib for lib in KNOWN_LIBRARIES if lib.directory == "libs/portal-ui-lib")

    assert clone_url(library) == "https://github.com/platform-mesh/ui.git"


async def test_list_files_marks_folders_and_skips_dependencies(repository: Path) -> None:
    result = await run(CodeTools(repository), "list_files", path="")

    assert result["content"] == "logo.png\nsrc/"


async def test_read_file_numbers_the_lines(repository: Path) -> None:
    result = await run(CodeTools(repository), "read_file", path="src/main.ts", start_line=2)

    assert result["content"] == "src/main.ts (2 lines)\n2: const port = 4200;"


async def test_read_file_says_where_to_continue_a_long_file(repository: Path) -> None:
    (repository / "long.ts").write_text("x\n" * (MAX_READ_LINES + 5))

    result = await run(CodeTools(repository), "read_file", path="long.ts", start_line=1)

    assert result["content"].endswith(
        f"... 5 more lines; read again from line {MAX_READ_LINES + 1}"
    )


async def test_search_code_skips_dependencies_and_binary_files(repository: Path) -> None:
    result = await run(CodeTools(repository), "search_code", pattern=r"\bport\b", path="")

    assert result["content"] == "src/main.ts:2: const port = 4200;"


@pytest.mark.parametrize(
    ("name", "tool_input", "message"),
    [
        ("read_file", {"path": "../secret.txt", "start_line": 1}, "outside the repository"),
        ("list_files", {"path": "src/../../"}, "outside the repository"),
        ("read_file", {"path": "src/main.ts", "start_line": 9}, "has only 2 lines"),
        ("search_code", {"pattern": "(", "path": ""}, "Invalid regular expression"),
        ("read_file", {"path": "src/main.ts"}, "Invalid input"),
        ("delete_file", {"path": "src/main.ts"}, "Unknown tool"),
    ],
)
async def test_tools_report_bad_input_as_tool_errors(
    repository: Path, name: str, tool_input: dict[str, object], message: str
) -> None:
    result = await run(CodeTools(repository), name, **tool_input)

    assert result["is_error"] is True
    assert message in result["content"]


@pytest.mark.parametrize(
    ("reference", "reason"),
    [
        ("src/main.ts:2", None),
        ("src/main.ts:1-2", None),
        ("src/main.ts:3", "the file has 2 lines"),
        ("src/main.ts:2-1", "the file has 2 lines"),
        ("src/missing.ts:1", "no such file"),
        ("src/main.ts", "not in the form"),
        ("../etc/passwd:1", "outside the repository"),
    ],
)
def test_check_evidence_needs_an_existing_file_and_line(
    repository: Path, reference: str, reason: str | None
) -> None:
    problem = CodeTools(repository).check_evidence(reference)

    if reason is None:
        assert problem is None
    else:
        assert problem is not None
        assert reason in problem.reason


def verdict(verdict: str, evidence: list[str], correction: str = "") -> ClaimVerdict:
    return ClaimVerdict.model_validate(
        {
            "claim": "The default port is 4300.",
            "verdict": verdict,
            "evidence": evidence,
            "correction": correction,
        }
    )


def test_evidence_problems_need_evidence_and_a_correction(repository: Path) -> None:
    check = CodeCheck(
        claims=[
            verdict("confirmed", []),
            verdict("contradicted", ["src/main.ts:2"]),
            verdict("not_found", []),
        ]
    )

    assert evidence_problems(check, CodeTools(repository)) == [
        "'The default port is 4300.': a confirmed verdict needs evidence",
        "'The default port is 4300.': a contradicted verdict needs a correction",
    ]


def test_verify_prompt_names_the_library_folder_of_a_monorepo() -> None:
    prompt = build_verify_prompt("platform-mesh/portal-ui-lib", "# Doc", "libs/portal-ui-lib")

    assert prompt.startswith("The library lives in the folder 'libs/portal-ui-lib'")
    assert prompt.endswith('<document title="platform-mesh/portal-ui-lib">\n# Doc\n</document>')


def submit(check: CodeCheck) -> BetaToolUseBlock:
    return tool_use(SUBMIT_CODE_CHECK, **check.model_dump())


def response(stop_reason: str, content: list[Any]) -> Any:
    return SimpleNamespace(
        model=MODEL,
        stop_reason=stop_reason,
        content=content,
        usage=SimpleNamespace(
            input_tokens=3000,
            output_tokens=200,
            cache_read_input_tokens=2500,
            cache_creation_input_tokens=None,
        ),
        to_param=lambda: {"role": "assistant", "content": "..."},
    )


class FakeMessages:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


def verifier(messages: FakeMessages, max_turns: int = 40) -> CodeVerifier:
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    return CodeVerifier(cast(AsyncAnthropic, client), MODEL, max_turns)


CONTRADICTED = CodeCheck(
    claims=[verdict("contradicted", ["src/main.ts:2"], "The code uses port 4200.")]
)


async def test_verify_reads_the_code_with_tools_then_returns_the_verdicts(
    repository: Path,
) -> None:
    messages = FakeMessages(
        [
            response("tool_use", [tool_use("search_code", pattern=r"\bport\b", path="src")]),
            response("tool_use", [submit(CONTRADICTED)]),
        ]
    )

    result = await verifier(messages).verify("title", "# Doc", CodeTools(repository), "")

    assert result.check == CONTRADICTED
    assert result.tool_calls == 1
    assert [usage["cache_read_input_tokens"] for usage in result.usage] == [2500, 2500]
    tool_result = messages.calls[1]["messages"][-1]["content"][0]
    assert tool_result["content"] == "src/main.ts:2: const port = 4200;"
    assert messages.calls[0]["tools"][-1]["name"] == SUBMIT_CODE_CHECK
    assert messages.calls[0]["cache_control"] == {"type": "ephemeral"}


async def test_verify_sends_invalid_evidence_back_to_be_fixed(repository: Path) -> None:
    wrong_line = CodeCheck(claims=[verdict("contradicted", ["src/main.ts:7"], "Port 4200.")])
    messages = FakeMessages(
        [
            response("tool_use", [submit(wrong_line)]),
            response("tool_use", [submit(CONTRADICTED)]),
        ]
    )

    result = await verifier(messages).verify("title", "# Doc", CodeTools(repository), "")

    assert result.check == CONTRADICTED
    rejected = messages.calls[1]["messages"][-1]["content"][0]
    assert rejected["is_error"] is True
    assert "evidence src/main.ts:7: the file has 2 lines" in rejected["content"]


async def test_verify_runs_lookups_sent_with_a_rejected_answer(repository: Path) -> None:
    invalid = tool_use(SUBMIT_CODE_CHECK, claims="none")
    messages = FakeMessages(
        [
            response("tool_use", [tool_use("list_files", path=""), invalid]),
            response("tool_use", [submit(CONTRADICTED)]),
        ]
    )

    result = await verifier(messages).verify("title", "# Doc", CodeTools(repository), "")

    assert result.check == CONTRADICTED
    assert result.tool_calls == 1
    lookup, rejected = messages.calls[1]["messages"][-1]["content"]
    assert "is_error" not in lookup
    assert "do not match the schema" in rejected["content"]


async def test_verify_gives_up_after_the_turn_limit(repository: Path) -> None:
    messages = FakeMessages(
        [response("tool_use", [tool_use("list_files", path="")]) for _ in range(2)]
    )

    with pytest.raises(VerifyError, match="within 2 turns"):
        await verifier(messages, max_turns=2).verify("title", "# Doc", CodeTools(repository), "")


async def test_verify_rejects_a_cut_off_answer(repository: Path) -> None:
    with pytest.raises(VerifyError, match="max_tokens"):
        await verifier(FakeMessages([response("max_tokens", [])])).verify(
            "title", "# Doc", CodeTools(repository), ""
        )
