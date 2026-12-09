import os
from collections.abc import Callable, Iterator
from datetime import date

import pytest

from grounded_rag.ingestion.loaders import RawDocument, Section
from grounded_rag.models import DocumentMeta, Status
from grounded_rag.retrieval.sqlite_store import SqliteStore
from grounded_rag.retrieval.store import ChunkStore

DocFactory = Callable[..., RawDocument]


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
    from grounded_rag.retrieval.pg_store import PgStore

    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, documents, ghr_meta CASCADE")
    pg_store = PgStore(dsn)
    yield pg_store
    pg_store.close()


@pytest.fixture
def make_doc() -> DocFactory:
    def factory(
        doc_id: str,
        body: str,
        *,
        tenant: str = "acme",
        roles: tuple[str, ...] = ("employee",),
        status: Status = "active",
        effective: date = date(2026, 1, 1),
        title: str | None = None,
        heading: tuple[str, ...] = (),
    ) -> RawDocument:
        meta = DocumentMeta(
            doc_id=doc_id,
            tenant_id=tenant,
            allowed_roles=roles,
            effective_date=effective,
            status=status,
            source_uri=f"kb://{tenant}/{doc_id}",
            title=title or doc_id.replace("-", " ").title(),
        )
        return RawDocument(meta=meta, sections=[Section(heading_path=heading, body=body)])

    return factory
