"""Postgres + pgvector backend.

Both searches are a single parameterised statement whose WHERE clause carries the
tenant and role predicates, so Postgres never ranks a row the caller cannot see.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import psycopg
from numpy.typing import NDArray
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from grounded_rag.models import Chunk, DocumentMeta, Principal, ScoredChunk
from grounded_rag.retrieval.store import (
    EmbedderMismatchError,
    require_k,
    require_matching_chunks,
    require_principal,
)
from grounded_rag.text import content_terms

DIM = 384

_SCHEMA = (
    "CREATE EXTENSION IF NOT EXISTS vector",
    "CREATE TABLE IF NOT EXISTS ghr_meta (key text PRIMARY KEY, value text NOT NULL)",
    """
    CREATE TABLE IF NOT EXISTS documents (
        tenant_id text NOT NULL,
        doc_id text NOT NULL,
        doc_hash text NOT NULL,
        meta jsonb NOT NULL,
        PRIMARY KEY (tenant_id, doc_id)
    )""",
    f"""
    CREATE TABLE IF NOT EXISTS chunks (
        tenant_id text NOT NULL,
        doc_id text NOT NULL,
        chunk_id text NOT NULL,
        allowed_roles text[] NOT NULL CHECK (cardinality(allowed_roles) > 0),
        heading_path text[] NOT NULL,
        text text NOT NULL,
        search_text text NOT NULL,
        tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', search_text)) STORED,
        embedding vector({DIM}) NOT NULL,
        PRIMARY KEY (tenant_id, doc_id, chunk_id),
        FOREIGN KEY (tenant_id, doc_id) REFERENCES documents ON DELETE CASCADE
    )""",
    "CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv)",
    "CREATE INDEX IF NOT EXISTS chunks_roles_idx ON chunks USING gin (allowed_roles)",
    "CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks"
    " USING hnsw (embedding vector_cosine_ops)",
)

# Every candidate query carries the ACL predicate in its own WHERE clause.
_LEXICAL = """
SELECT c.doc_id, c.chunk_id, c.heading_path, c.text, c.embedding, d.meta,
       ts_rank_cd(c.tsv, q.query, 32) AS score
FROM chunks AS c
JOIN documents AS d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
CROSS JOIN websearch_to_tsquery('english', %(terms)s) AS q (query)
WHERE c.tenant_id = %(tenant_id)s
  AND c.allowed_roles && %(roles)s::text[]
  AND c.tsv @@ q.query
ORDER BY score DESC, c.doc_id, c.chunk_id
LIMIT %(k)s
"""

_VECTOR = """
SELECT c.doc_id, c.chunk_id, c.heading_path, c.text, c.embedding, d.meta,
       1 - (c.embedding <=> %(qvec)s) AS score
FROM chunks AS c
JOIN documents AS d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
WHERE c.tenant_id = %(tenant_id)s
  AND c.allowed_roles && %(roles)s::text[]
ORDER BY c.embedding <=> %(qvec)s, c.doc_id, c.chunk_id
LIMIT %(k)s
"""


def _configure(conn: psycopg.Connection[Any]) -> None:
    register_vector(conn)
    # pgvector >= 0.8: keep scanning the HNSW graph until LIMIT rows pass the ACL filter.
    conn.execute("SET hnsw.iterative_scan = relaxed_order")


class PgStore:
    def __init__(self, dsn: str, *, max_connections: int = 10) -> None:
        with psycopg.connect(dsn, autocommit=True) as conn:
            for statement in _SCHEMA:
                conn.execute(statement)
        self._pool = ConnectionPool(
            dsn,
            min_size=1,
            max_size=max_connections,
            kwargs={"autocommit": True},
            configure=_configure,
            open=True,
        )

    def close(self) -> None:
        self._pool.close()

    def ensure_embedder(self, name: str, dim: int) -> None:
        if dim != DIM:
            raise EmbedderMismatchError(f"schema stores vector({DIM}); embedder has {dim} dims")
        wanted = f"{name}|{dim}"
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO ghr_meta VALUES ('embedder', %s) ON CONFLICT (key) DO NOTHING",
                (wanted,),
            )
            row = conn.execute("SELECT value FROM ghr_meta WHERE key = 'embedder'").fetchone()
        stored = None if row is None else row[0]
        if stored != wanted:
            raise EmbedderMismatchError(
                f"index was built with {stored!r}, not {wanted!r}; re-index into a new store"
            )

    def check_embedder(self, name: str, dim: int) -> None:
        with self._pool.connection() as conn:
            row = conn.execute("SELECT value FROM ghr_meta WHERE key = 'embedder'").fetchone()
        if row is not None and row[0] != f"{name}|{dim}":
            raise EmbedderMismatchError(
                f"index was built with {row[0]!r}, not {name}|{dim}; use the same EMBEDDER"
            )

    def get_document_hash(self, tenant_id: str, doc_id: str) -> str | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT doc_hash FROM documents WHERE tenant_id = %s AND doc_id = %s",
                (tenant_id, doc_id),
            ).fetchone()
        return None if row is None else str(row[0])

    def replace_document(
        self,
        meta: DocumentMeta,
        doc_hash: str,
        chunks: Sequence[Chunk],
        embeddings: NDArray[np.float32],
    ) -> None:
        require_matching_chunks(meta, chunks, embeddings)
        key = (meta.tenant_id, meta.doc_id)
        with self._pool.connection() as conn, conn.transaction():
            conn.execute("DELETE FROM documents WHERE tenant_id = %s AND doc_id = %s", key)
            conn.execute(
                "INSERT INTO documents VALUES (%s, %s, %s, %s::jsonb)",
                (*key, doc_hash, meta.model_dump_json()),
            )
            with conn.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO chunks (tenant_id, doc_id, chunk_id, allowed_roles,"
                    " heading_path, text, search_text, embedding)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                    [
                        (
                            *key,
                            c.chunk_id,
                            list(meta.allowed_roles),
                            list(c.heading_path),
                            c.text,
                            c.search_text,
                            np.asarray(vector, dtype=np.float32),
                        )
                        for c, vector in zip(chunks, embeddings, strict=True)
                    ],
                )

    def list_documents(self) -> list[tuple[str, str]]:
        with self._pool.connection() as conn:
            rows = conn.execute("SELECT tenant_id, doc_id FROM documents").fetchall()
        return [(str(t), str(d)) for t, d in rows]

    def delete_document(self, tenant_id: str, doc_id: str) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "DELETE FROM documents WHERE tenant_id = %s AND doc_id = %s", (tenant_id, doc_id)
            )

    def _search(self, sql: str, principal: Principal, params: dict[str, Any]) -> list[ScoredChunk]:
        p = require_principal(principal)
        require_k(params["k"])
        params |= {"tenant_id": p.tenant_id, "roles": sorted(p.roles)}
        with self._pool.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        hits = []
        for doc_id, chunk_id, heading_path, text, embedding, meta, score in rows:
            doc_meta = DocumentMeta.model_validate(meta)
            vector = np.asarray(embedding.to_numpy(), dtype=np.float32)
            chunk = Chunk(doc_id, chunk_id, tuple(heading_path), text, doc_meta, vector)
            hits.append(ScoredChunk(chunk, float(score)))
        return sorted(hits, key=lambda h: -h.score)  # relaxed_order may return near-sorted rows

    def lexical_search(self, principal: Principal, query: str, k: int) -> list[ScoredChunk]:
        require_principal(principal)
        require_k(k)
        terms = content_terms(query, stem=False)
        if not terms:
            return []
        # websearch_to_tsquery never raises on user input; "or" makes the match disjunctive.
        return self._search(_LEXICAL, principal, {"terms": " or ".join(terms), "k": k})

    def vector_search(
        self, principal: Principal, query_vec: NDArray[np.float32], k: int
    ) -> list[ScoredChunk]:
        if query_vec.shape != (DIM,):
            raise EmbedderMismatchError(f"query vector must have shape ({DIM},)")
        return self._search(_VECTOR, principal, {"qvec": query_vec, "k": k})
