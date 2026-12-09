"""Runtime settings, read from environment variables."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from grounded_rag.generation.gate import MAX_THRESHOLD, MIN_THRESHOLD
from grounded_rag.models import Principal
from grounded_rag.retrieval.embedders import DEFAULT_FASTEMBED_MODEL, HashingEmbedder

# Abstention thresholds per embedder, chosen by `ghr calibrate` on evals/calibration.jsonl
# (never on the golden set). See docs/adr/0003-calibrated-abstention-thresholds.md.
# Keyed by the exact embedder (model) name: a threshold calibrated for one model says
# nothing about another's similarity scale.
DEFAULT_THRESHOLDS: dict[str, float] = {
    HashingEmbedder.name: 0.40,
    f"fastembed:{DEFAULT_FASTEMBED_MODEL}": 0.55,
}
_API_KEY_RE = re.compile(r"[A-Za-z0-9_-]{32,}")
MIN_DISTINCT_KEY_CHARS = 10


def _key_label(key: str) -> str:
    """A short hash that names a key in error messages without revealing it."""
    return hashlib.sha256(key.encode()).hexdigest()[:8]


def validate_api_key(key: str) -> None:
    """Reject keys that are short, contain other characters, or have little variety."""
    if not _API_KEY_RE.fullmatch(key) or len(set(key)) < MIN_DISTINCT_KEY_CHARS:
        label = _key_label(key)
        raise ValueError(
            f"API key {label} is too weak: use 32+ characters of [A-Za-z0-9_-], for example "
            'python -c "import secrets; print(secrets.token_urlsafe(32))"'
        )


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

    def embedder_name(self) -> str:
        if self.embedder == "mock":
            return HashingEmbedder.name
        return f"fastembed:{self.fastembed_model}"

    def threshold(self) -> float:
        if self.abstain_threshold is not None:
            return self.abstain_threshold
        name = self.embedder_name()
        if name not in DEFAULT_THRESHOLDS:
            raise ValueError(
                f"no calibrated abstain threshold for {name}; run `ghr calibrate` and set "
                "ABSTAIN_THRESHOLD"
            )
        return DEFAULT_THRESHOLDS[name]

    def api_principals(self) -> dict[str, Principal]:
        """Parse ``GHR_API_KEYS``: ``{"<key>": {"tenant_id": ..., "roles": [...]}}``.

        Any malformed entry fails startup rather than silently dropping or widening access.
        """
        secret = "" if self.ghr_api_keys is None else self.ghr_api_keys.get_secret_value()
        if not secret.strip():
            return {}
        try:
            raw = json.loads(secret, object_pairs_hook=_reject_duplicate_keys)
        except json.JSONDecodeError as exc:
            raise ValueError("GHR_API_KEYS must be a JSON object") from exc
        if not isinstance(raw, dict):
            raise ValueError("GHR_API_KEYS must be a JSON object")
        principals = {}
        for key, spec in raw.items():
            try:
                validate_api_key(key)
            except ValueError as exc:
                raise ValueError(f"GHR_API_KEYS: {exc}") from exc
            try:
                principals[key] = Principal.model_validate(spec)
            except ValidationError as exc:
                label = _key_label(key)
                raise ValueError(f"GHR_API_KEYS entry {label} is invalid: {exc}") from exc
        return principals
