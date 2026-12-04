from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import PostgresDsn
from sqlalchemy import make_url


def psycopg_conninfo(database_url: PostgresDsn) -> str:
    return (
        make_url(str(database_url))
        .set(drivername="postgresql")
        .render_as_string(hide_password=False)
    )


@asynccontextmanager
async def postgres_checkpoints(database_url: PostgresDsn) -> AsyncIterator[AsyncPostgresSaver]:
    async with AsyncConnectionPool(
        psycopg_conninfo(database_url),
        connection_class=AsyncConnection[DictRow],
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=False,
    ) as pool:
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()
        yield checkpointer
