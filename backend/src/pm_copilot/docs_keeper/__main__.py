import argparse
import asyncio
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import httpx2

from pm_copilot.config import CLAUDE_MODELS, Settings, get_settings
from pm_copilot.docs_keeper.code import CodeTools, shallow_clone
from pm_copilot.docs_keeper.review import DocsReviewer, DocumentReview
from pm_copilot.docs_keeper.rewrite import (
    DEFAULT_MAX_ROUNDS,
    CodeContext,
    DocsRewriter,
    RewriteResult,
)
from pm_copilot.docs_keeper.rules import REVIEW_RULES
from pm_copilot.docs_keeper.verify import DEFAULT_MAX_VERIFY_TURNS, CodeCheck, CodeVerifier
from pm_copilot.documents.chunking import split_markdown
from pm_copilot.documents.ingestion import fetch_library_documents, source_title
from pm_copilot.evals.cost import usage_cost_usd
from pm_copilot.github.client import GitHubClient
from pm_copilot.libraries.models import Library
from pm_copilot.libraries.repository import KNOWN_LIBRARIES
from pm_copilot.tool_answers import create_client


def find_library(key: str) -> Library:
    for library in KNOWN_LIBRARIES:
        if f"{library.organization}/{library.name}" == key:
            return library
    known = ", ".join(f"{library.organization}/{library.name}" for library in KNOWN_LIBRARIES)
    raise SystemExit(f"Unknown library '{key}'. Known libraries: {known}")


def review_cost(reviews: Sequence[DocumentReview]) -> float:
    return sum(usage_cost_usd(review.model, review.usage, "5m") for review in reviews)


def format_findings(review: DocumentReview) -> list[str]:
    if not review.findings:
        return ["No findings.", ""]
    titles = {rule.number: rule.title for rule in REVIEW_RULES}
    lines = []
    for finding in sorted(review.findings, key=lambda finding: finding.rule):
        lines += [
            f"- **Rule {finding.rule} ({titles[finding.rule]})**, `{finding.section}`",
            f"  - Problem: {finding.problem}",
            f"  - Fix: {finding.suggestion}",
        ]
    return [*lines, ""]


def format_report(library: Library, reviews: Sequence[DocumentReview]) -> str:
    lines = [f"# Docs review: {library.organization}/{library.name}", ""]
    for review in reviews:
        lines += [f"## {review.title}", "", *format_findings(review)]
    findings = sum(len(review.findings) for review in reviews)
    lines.append(f"{len(reviews)} documents, {findings} findings, ${review_cost(reviews):.4f}")
    return "\n".join(lines)


def format_code_check(code_check: CodeCheck, tool_calls: int) -> list[str]:
    verdicts = [claim.verdict for claim in code_check.claims]
    lines = [
        f"{len(verdicts)} claims, {tool_calls} code lookups: "
        f"{verdicts.count('confirmed')} confirmed, {verdicts.count('contradicted')} contradicted "
        f"and corrected, {verdicts.count('not_found')} not found in the code.",
        "",
    ]
    for claim in code_check.corrections:
        lines += [
            f"- **Corrected:** {claim.claim}",
            f"  - The code says: {claim.correction}",
            f"  - Evidence: {', '.join(f'`{reference}`' for reference in claim.evidence)}",
        ]
    not_found = [claim.claim for claim in code_check.claims if claim.verdict == "not_found"]
    if not_found:
        lines += ["", "Not found in the code, kept as written:", ""]
        lines += [f"- {claim}" for claim in not_found]
    return [*lines, ""]


def format_rewrite_report(
    before: DocumentReview, result: RewriteResult, after: DocumentReview, output: Path
) -> str:
    check = result.check
    cost = review_cost([before, after]) + sum(
        usage_cost_usd(call.model, call.usage, "5m") for call in result.calls
    )
    lines = [
        f"# Docs rewrite: {before.title}",
        "",
        f"Written to `{output}` after {result.rounds} rounds.",
        "",
        "## Checked against the source code",
        "",
        *format_code_check(result.code_check, result.code_tool_calls),
        "## Fact check of the last round",
        "",
    ]
    if check.passed:
        lines += ["Passed: every fact kept, nothing invented.", ""]
    else:
        lines += [f"- Missing: {fact}" for fact in check.missing_facts]
        lines += [f"- Invented: {detail}" for detail in check.invented_details]
        lines.append("")
    lines += ["## Findings on the rewrite", "", *format_findings(after)]
    lines.append(
        f"Findings: {len(before.findings)} before, {len(after.findings)} after; ${cost:.4f}"
    )
    return "\n".join(lines)


async def library_documents(settings: Settings, library: Library) -> dict[str, str]:
    async with httpx2.AsyncClient() as http:
        return await fetch_library_documents(GitHubClient(http, settings.github_token), library)


async def review_library(settings: Settings, library: Library, model: str, *, proxy: bool) -> str:
    async with create_client(settings, proxy=proxy) as client:
        documents = await library_documents(settings, library)
        reviewer = DocsReviewer(client, model)
        reviews = []
        for source_path, markdown in documents.items():
            title = source_title(library, source_path)
            reviews.append(await reviewer.review(title, split_markdown(markdown, title)))
    return format_report(library, reviews)


async def rewrite_document(
    settings: Settings,
    library: Library,
    source_path: str,
    output: Path,
    model: str,
    max_rounds: int,
    max_verify_turns: int,
    *,
    proxy: bool,
) -> tuple[str, str]:
    async with create_client(settings, proxy=proxy) as client:
        documents = await library_documents(settings, library)
        if source_path not in documents:
            raise SystemExit(f"No '{source_path}' in {library.organization}/{library.name}")
        original = documents[source_path]
        title = source_title(library, source_path)
        reviewer = DocsReviewer(client, model)
        before = await reviewer.review(title, split_markdown(original, title))
        with tempfile.TemporaryDirectory(prefix="docs-keeper-") as directory:
            clone = Path(directory) / library.github_repository
            await shallow_clone(library, clone)
            verifier = CodeVerifier(client, model, max_verify_turns)
            result = await DocsRewriter(client, model, max_rounds, verifier).rewrite(
                title,
                original,
                before.findings,
                CodeContext(CodeTools(clone), library.directory),
            )
        after = await reviewer.review(title, split_markdown(result.markdown, title))
    return result.markdown, format_rewrite_report(before, result, after, output)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m pm_copilot.docs_keeper",
        description="Review and rewrite documentation against the copilot-ready rules.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    review = commands.add_parser(
        "review", help="review the README and docs/ files of one library; changes nothing"
    )
    review.add_argument("library", help="organization/name, for example openmfp/portal-ui-lib")
    review.add_argument("--model", choices=CLAUDE_MODELS, default=None)
    review.add_argument(
        "--proxy",
        action="store_true",
        help="use the Claude proxy from ANTHROPIC_BASE_URL and ANTHROPIC_AUTH_TOKEN instead of "
        "PM_COPILOT_ANTHROPIC_API_KEY",
    )
    rewrite = commands.add_parser(
        "rewrite",
        help="check one document against the source code, rewrite it, check that it keeps "
        "every fact, and write it to a file",
    )
    rewrite.add_argument("library", help="organization/name, for example openmfp/portal-ui-lib")
    rewrite.add_argument("source", help="README or a docs/ path such as docs/guide.md")
    rewrite.add_argument("--out", type=Path, required=True, help="file to write the rewrite to")
    rewrite.add_argument("--model", choices=CLAUDE_MODELS, default=None)
    rewrite.add_argument("--max-rounds", type=int, default=DEFAULT_MAX_ROUNDS)
    rewrite.add_argument("--max-verify-turns", type=int, default=DEFAULT_MAX_VERIFY_TURNS)
    rewrite.add_argument(
        "--proxy",
        action="store_true",
        help="use the Claude proxy from ANTHROPIC_BASE_URL and ANTHROPIC_AUTH_TOKEN instead of "
        "PM_COPILOT_ANTHROPIC_API_KEY",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    settings = get_settings()
    library = find_library(args.library)
    model = args.model or settings.anthropic_model
    if args.command == "review":
        report = asyncio.run(review_library(settings, library, model, proxy=args.proxy))
    else:
        markdown, report = asyncio.run(
            rewrite_document(
                settings,
                library,
                args.source,
                args.out,
                model,
                args.max_rounds,
                args.max_verify_turns,
                proxy=args.proxy,
            )
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown)
    sys.stdout.write(report + "\n")


if __name__ == "__main__":
    main()
