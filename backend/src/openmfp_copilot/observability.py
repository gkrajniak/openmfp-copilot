from collections.abc import Iterator
from contextlib import contextmanager

from langchain_core.callbacks import BaseCallbackHandler
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

from openmfp_copilot.config import Settings

UNTRACED_KEY = "untraced"


class MissingLangfuseKeysError(Exception):
    def __init__(self) -> None:
        super().__init__(
            "Tracing needs OPENMFP_COPILOT_LANGFUSE_PUBLIC_KEY and "
            "OPENMFP_COPILOT_LANGFUSE_SECRET_KEY: create an API key pair in the "
            "project settings of Langfuse"
        )


def create_langfuse(settings: Settings) -> Langfuse:
    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        raise MissingLangfuseKeysError()
    tracing_enabled = settings.environment != "test"
    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
        tracing_enabled=tracing_enabled,
        environment=settings.environment,
    )


@contextmanager
def langfuse_tracing(settings: Settings) -> Iterator[Langfuse]:
    langfuse = create_langfuse(settings)
    try:
        yield langfuse
    finally:
        langfuse.shutdown()


def untraced_langfuse() -> Langfuse:
    return Langfuse(
        public_key=UNTRACED_KEY,
        secret_key=UNTRACED_KEY,
        tracing_enabled=False,
    )


def langchain_callbacks(settings: Settings) -> list[BaseCallbackHandler]:
    return [CallbackHandler(public_key=settings.langfuse_public_key)]
