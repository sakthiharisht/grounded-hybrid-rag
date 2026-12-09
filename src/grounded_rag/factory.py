"""Build stores and engines from settings."""

from __future__ import annotations

from pathlib import Path

from grounded_rag.config import Settings
from grounded_rag.engine import EngineConfig, GroundedQAEngine, Mode
from grounded_rag.generation.generators import make_generator
from grounded_rag.retrieval.embedders import make_embedder
from grounded_rag.retrieval.sqlite_store import SqliteStore
from grounded_rag.retrieval.store import ChunkStore


def build_store(settings: Settings) -> ChunkStore:
    if settings.database_url is not None:
        from grounded_rag.retrieval.pg_store import PgStore

        return PgStore(settings.database_url.get_secret_value())
    if settings.sqlite_path != ":memory:":
        Path(settings.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
    return SqliteStore(settings.sqlite_path)


def build_engine(
    settings: Settings, store: ChunkStore | None = None, mode: Mode = "full"
) -> GroundedQAEngine:
    return GroundedQAEngine(
        store or build_store(settings),
        make_embedder(settings.embedder, settings.fastembed_model),
        make_generator(settings.llm_provider, settings.llm_model),
        EngineConfig(abstain_threshold=settings.threshold(), mode=mode),
    )
