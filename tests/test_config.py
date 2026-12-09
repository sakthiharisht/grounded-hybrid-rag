import json

import pytest
from pydantic import ValidationError

from grounded_rag.config import DEFAULT_THRESHOLDS, Settings

ACME_KEY = "acme-support-key-0123456789abcdef"


def test_threshold_out_of_range_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(abstain_threshold=0.0)
    with pytest.raises(ValidationError):
        Settings(abstain_threshold=1.2)


def test_threshold_defaults_per_embedder() -> None:
    assert Settings(embedder="mock").threshold() == DEFAULT_THRESHOLDS["mock"]
    assert Settings(embedder="fastembed").threshold() == DEFAULT_THRESHOLDS["fastembed"]
    assert Settings(embedder="mock", abstain_threshold=0.7).threshold() == 0.7


def test_api_keys_parse_to_normalised_principals(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = {ACME_KEY: {"tenant_id": "Acme", "roles": ["Support", "employee"]}}
    monkeypatch.setenv("GHR_API_KEYS", json.dumps(keys))
    principals = Settings().api_principals()
    assert principals[ACME_KEY].tenant_id == "acme"
    assert principals[ACME_KEY].roles == frozenset({"support", "employee"})


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        json.dumps({"short": {"tenant_id": "acme", "roles": ["employee"]}}),
        json.dumps({ACME_KEY: {"tenant_id": "acme", "roles": []}}),
        json.dumps({ACME_KEY: {"roles": ["employee"]}}),
    ],
)
def test_bad_api_key_config_fails_loudly(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("GHR_API_KEYS", raw)
    with pytest.raises(ValueError, match="GHR_API_KEYS"):
        Settings().api_principals()


def test_no_api_keys_means_empty_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GHR_API_KEYS", raising=False)
    assert Settings().api_principals() == {}


def test_duplicate_api_keys_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    entry = '{"tenant_id": "acme", "roles": ["employee"]}'
    other = '{"tenant_id": "globex", "roles": ["employee"]}'
    monkeypatch.setenv("GHR_API_KEYS", f'{{"{ACME_KEY}": {entry}, "{ACME_KEY}": {other}}}')
    with pytest.raises(ValueError, match=r"GHR_API_KEYS.*duplicate"):
        Settings().api_principals()
