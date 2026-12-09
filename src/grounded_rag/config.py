"""Runtime settings, read from environment variables."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from grounded_rag.generation.gate import MAX_THRESHOLD, MIN_THRESHOLD
from grounded_rag.models import Principal
from grounded_rag.retrieval.embedders import DEFAULT_FASTEMBED_MODEL

# Abstention thresholds per embedder, chosen by `ghr calibrate` on evals/calibration.jsonl
# (never on the golden set). See docs/adr/0003-calibrated-abstention-thresholds.md.
DEFAULT_THRESHOLDS: dict[str, float] = {"mock": 0.40, "fastembed": 0.55}
MIN_API_KEY_LENGTH = 24


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError(
            "GHR_API_KEYS contains a duplicate key; each key must map to one principal"
        )
    return dict(pairs)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    embedder: Literal["mock", "fastembed"] = "mock"
    fastembed_model: str = DEFAULT_FASTEMBED_MODEL
    llm_provider: Literal["mock", "anthropic", "openai", "litellm"] = "mock"
    llm_model: str | None = None
    database_url: SecretStr | None = None
    sqlite_path: str = ".data/ghr.sqlite"
    corpus_dir: str = "data/corpus"
    abstain_threshold: float | None = Field(default=None, ge=MIN_THRESHOLD, le=MAX_THRESHOLD)
    otel_exporter_otlp_endpoint: str | None = None
    ghr_api_keys: SecretStr | None = None

    def threshold(self) -> float:
        if self.abstain_threshold is not None:
            return self.abstain_threshold
        return DEFAULT_THRESHOLDS[self.embedder]

    def api_principals(self) -> dict[str, Principal]:
        """Parse ``GHR_API_KEYS``: ``{"<key>": {"tenant_id": ..., "roles": [...]}}``.

        Any malformed entry fails startup rather than silently dropping or widening access.
        """
        if self.ghr_api_keys is None or not self.ghr_api_keys.get_secret_value().strip():
            return {}
        try:
            raw = json.loads(
                self.ghr_api_keys.get_secret_value(), object_pairs_hook=_reject_duplicate_keys
            )
        except json.JSONDecodeError as exc:
            raise ValueError("GHR_API_KEYS must be a JSON object") from exc
        if not isinstance(raw, dict):
            raise ValueError("GHR_API_KEYS must be a JSON object")
        principals = {}
        for key, spec in raw.items():
            label = hashlib.sha256(key.encode()).hexdigest()[:8]
            if len(key) < MIN_API_KEY_LENGTH:
                raise ValueError(f"GHR_API_KEYS key {label} is shorter than {MIN_API_KEY_LENGTH}")
            try:
                principals[key] = Principal.model_validate(spec)
            except ValidationError as exc:
                raise ValueError(f"GHR_API_KEYS entry {label} is invalid: {exc}") from exc
        return principals
