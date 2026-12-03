from collections.abc import Sequence

from anthropic.types.beta import (
    BetaCacheControlEphemeralParam,
    BetaMessageParam,
    BetaTextBlockParam,
)

from openmfp_copilot.ask.models import Exchange

CACHE_UNTIL_HERE: BetaCacheControlEphemeralParam = {"type": "ephemeral"}

REWRITE_SYSTEM_PROMPT = (
    "You turn a developer's follow-up question about the OpenMFP and Platform Mesh libraries "
    "into a standalone question for a documentation search. Use the earlier conversation in "
    "<conversation> tags to replace references such as 'it', 'that library' or 'the second "
    "option' with what they refer to. Keep the developer's meaning and wording otherwise, and "
    "do not answer the question. If the question in <follow_up> tags already stands on its "
    "own, return it unchanged."
)


def exchange_messages(exchange: Exchange) -> list[BetaMessageParam]:
    return [
        {"role": "user", "content": exchange.question},
        {"role": "assistant", "content": exchange.answer},
    ]


def cached_text(text: str) -> BetaTextBlockParam:
    return {"type": "text", "text": text, "cache_control": CACHE_UNTIL_HERE}


def history_messages(history: Sequence[Exchange]) -> list[BetaMessageParam]:
    if not history:
        return []
    *earlier, last = history
    return [
        *(message for exchange in earlier for message in exchange_messages(exchange)),
        {"role": "user", "content": last.question},
        {"role": "assistant", "content": [cached_text(last.answer)]},
    ]


def build_rewrite_prompt(question: str, history: Sequence[Exchange]) -> str:
    conversation = "\n\n".join(
        f"<question>\n{exchange.question}\n</question>\n<answer>\n{exchange.answer}\n</answer>"
        for exchange in history
    )
    return (
        f"<conversation>\n{conversation}\n</conversation>\n\n<follow_up>\n{question}\n</follow_up>"
    )
