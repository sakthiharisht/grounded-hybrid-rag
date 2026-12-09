import os
from collections.abc import Iterator

import pytest

from grounded_rag.retrieval.sqlite_store import SqliteStore
from grounded_rag.retrieval.store import ChunkStore


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def store(request: pytest.FixtureRequest) -> Iterator[ChunkStore]:
    if request.param == "sqlite":
        sqlite_store = SqliteStore()
        yield sqlite_store
        sqlite_store.close()
        return

    dsn = os.environ.get("GHR_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("GHR_TEST_DATABASE_URL is not set")
    import psycopg
    from psycopg.conninfo import conninfo_to_dict

    if not str(conninfo_to_dict(dsn).get("dbname", "")).endswith("_test"):
        pytest.fail(
            "GHR_TEST_DATABASE_URL must name a database ending in _test; its tables are dropped"
        )

    from grounded_rag.retrieval.pg_store import PgStore

    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, documents, ghr_meta CASCADE")
    pg_store = PgStore(dsn)
    yield pg_store
    pg_store.close()
