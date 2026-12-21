from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class DocsRule:
    number: int
    title: str
    description: str


REVIEW_RULES: tuple[DocsRule, ...] = (
    DocsRule(
        1,
        "One procedure per task",
        "A document that explains how to do a task gives the whole task as one numbered "
        "procedure in one place, instead of spreading the steps over several files or unrelated "
        "sections. A step that is a topic of its own, such as a configuration file to edit, "
        "gets its own subheading that names the step and the task, for example '### Step 2 of "
        "setting up the portal: copy the Luigi assets in angular.json', so a developer who "
        "asks about only that step still finds it.",
    ),
    DocsRule(
        2,
        "Headings name the topic",
        "Every heading, also on subsections, names its topic in the words a developer would "
        "search for, such as 'Run the portal locally with a local micro frontend' instead of "
        "'Setup' or 'Step 2'.",
    ),
    DocsRule(
        3,
        "Screenshots as text",
        "Information shown only in a screenshot or image, such as form fields, values or "
        "settings, is also written out as text, for example as a table.",
    ),
    DocsRule(
        4,
        "Sections read alone",
        "Each section repeats enough context (which library, which task, which setting) to be "
        "understood on its own, without the sections before it, because the copilot retrieves "
        "sections one by one.",
    ),
    DocsRule(
        5,
        "Clear, correct wording",
        "The wording is unambiguous and free of typos, broken sentences, and leftover "
        "placeholders.",
    ),
)

KEEP_EVERY_FACT = DocsRule(
    6,
    "Keep every fact",
    "A rewrite keeps every fact of the original, such as commands, configuration keys, values, "
    "versions, file paths, links, requirements and warnings, and invents nothing. The only "
    "facts it changes are the ones the source code contradicts, and it states what the code "
    "says instead.",
)

REWRITE_RULES: tuple[DocsRule, ...] = (*REVIEW_RULES, KEEP_EVERY_FACT)


def format_rules(rules: Sequence[DocsRule]) -> str:
    return "\n".join(f"{rule.number}. {rule.title}: {rule.description}" for rule in rules)
