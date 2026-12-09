"""SQLite backend for tests, CI and the offline demo.

The ACL filter lives in the one SQL statement that selects candidates. BM25 and cosine
scoring then run in Python over only those rows, so corpus statistics never include
another tenant's documents.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from grounded_rag.models import Chunk, DocumentMeta, Principal, ScoredChunk
from grounded_rag.retrieval.bm25 import bm25_scores
from grounded_rag.retrieval.store import (
    EmbedderMismatchError,
    require_k,
    require_matching_chunks,
    require_principal,
)
from grounded_rag.text import content_terms, content_tokens

_SCHEMA = """
CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    tenant_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    doc_hash TEXT NOT NULL,
    meta_json TEXT NOT NULL,
    PRIMARY KEY (tenant_id, doc_id)
);
CREATE TABLE IF NOT EXISTS chunks (
    pk INTEGER PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    heading_path TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL,
    UNIQUE (tenant_id, doc_id, chunk_id),
    FOREIGN KEY (tenant_id, doc_id) REFERENCES documents (tenant_id, doc_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS chunk_roles (
    chunk_pk INTEGER NOT NULL REFERENCES chunks (pk) ON DELETE CASCADE,
    role TEXT NOT NULL,
    PRIMARY KEY (chunk_pk, role)
);
CREATE INDEX IF NOT EXISTS chunks_tenant ON chunks (tenant_id);
CREATE INDEX IF NOT EXISTS chunk_roles_role ON chunk_roles (role, chunk_pk);
"""

# Tenant and role predicates are bound parameters; roles travel as one JSON array.
_AUTHORIZED_CHUNKS = """
SELECT c.doc_id, c.chunk_id, c.heading_path, c.text, c.embedding, d.meta_json
FROM chunks AS c
JOIN documents AS d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
WHERE c.tenant_id = :tenant_id
  AND EXISTS (
      SELECT 1 FROM chunk_roles AS r
      WHERE r.chunk_pk = c.pk AND r.role IN (SELECT value FROM json_each(:roles))
  )
ORDER BY c.doc_id, c.pk
"""


class SqliteStore:
    def __init__(self, path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)
        self._lock = threading.Lock()

    def close(self) -> None:
        self._conn.close()

    def ensure_embedder(self, name: str, dim: int) -> None:
        wanted = f"{name}|{dim}"
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT value FROM store_meta WHERE key = 'embedder'"
            ).fetchone()
            if row is None:
                self._conn.execute("INSERT INTO store_meta VALUES ('embedder', ?)", (wanted,))
            elif row[0] != wanted:
                raise EmbedderMismatchError(
                    f"index was built with {row[0]!r}, not {wanted!r}; re-index into a new store"
                )

    def check_embedder(self, name: str, dim: int) -> None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM store_meta WHERE key = 'embedder'"
            ).fetchone()
        if row is not None and row[0] != f"{name}|{dim}":
            raise EmbedderMismatchError(
                f"index was built with {row[0]!r}, not {name}|{dim}; use the same EMBEDDER"
            )

    def get_document_hash(self, tenant_id: str, doc_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT doc_hash FROM documents WHERE tenant_id = ? AND doc_id = ?",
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
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM documents WHERE tenant_id = ? AND doc_id = ?", key)
            self._conn.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?)",
                (*key, doc_hash, meta.model_dump_json()),
            )
            for chunk, vector in zip(chunks, embeddings, strict=True):
                cursor = self._conn.execute(
                    "INSERT INTO chunks"
                    " (tenant_id, doc_id, chunk_id, heading_path, text, embedding)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        *key,
                        chunk.chunk_id,
                        json.dumps(chunk.heading_path),
                        chunk.text,
                        np.asarray(vector, dtype=np.float32).tobytes(),
                    ),
                )
                self._conn.executemany(
                    "INSERT INTO chunk_roles VALUES (?, ?)",
                    [(cursor.lastrowid, role) for role in meta.allowed_roles],
                )

    def list_documents(self) -> list[tuple[str, str]]:
        with self._lock:
            rows = self._conn.execute("SELECT tenant_id, doc_id FROM documents").fetchall()
        return [(str(t), str(d)) for t, d in rows]

    def delete_document(self, tenant_id: str, doc_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM documents WHERE tenant_id = ? AND doc_id = ?", (tenant_id, doc_id)
            )

    def _authorized(self, principal: Principal) -> list[Chunk]:
        p = require_principal(principal)
        params = {"tenant_id": p.tenant_id, "roles": json.dumps(sorted(p.roles))}
        with self._lock:
            rows = self._conn.execute(_AUTHORIZED_CHUNKS, params).fetchall()
        chunks = []
        for doc_id, chunk_id, heading_path, text, blob, meta_json in rows:
            meta = DocumentMeta.model_validate_json(meta_json)
            vector = np.frombuffer(blob, dtype=np.float32)
            chunks.append(
                Chunk(doc_id, chunk_id, tuple(json.loads(heading_path)), text, meta, vector)
            )
        return chunks

    def lexical_search(self, principal: Principal, query: str, k: int) -> list[ScoredChunk]:
        require_k(k)
        candidates = self._authorized(principal)
        scores = bm25_scores(
            content_terms(query), [content_tokens(c.search_text) for c in candidates]
        )
        return _top_k(candidates, scores, k, positive_only=True)

    def vector_search(
        self, principal: Principal, query_vec: NDArray[np.float32], k: int
    ) -> list[ScoredChunk]:
        require_k(k)
        candidates = self._authorized(principal)
        if not candidates:
            return []
        matrix = np.stack([c.embedding for c in candidates if c.embedding is not None])
        if matrix.shape[1] != query_vec.shape[0]:
            raise EmbedderMismatchError(
                f"query vector has {query_vec.shape[0]} dims, index has {matrix.shape[1]}"
            )
        return _top_k(candidates, (matrix @ query_vec).tolist(), k, positive_only=False)


def _top_k(
    candidates: Sequence[Chunk], scores: Sequence[float], k: int, *, positive_only: bool
) -> list[ScoredChunk]:
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])  # stable: ties keep SQL order
    picked = [i for i in order if scores[i] > 0 or not positive_only][:k]
    return [ScoredChunk(candidates[i], float(scores[i])) for i in picked]
