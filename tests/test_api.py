import pytest
from fastapi.testclient import TestClient
from support import build_engine, small_corpus

from grounded_rag.api.app import create_app
from grounded_rag.models import Principal

ACME_KEY = "acme-employee-key-0123456789abcdef"
GLOBEX_KEY = "globex-employee-key-0123456789abcd"
KEYS = {
    ACME_KEY: Principal(tenant_id="acme", roles=frozenset({"employee"})),
    GLOBEX_KEY: Principal(tenant_id="globex", roles=frozenset({"employee"})),
}
QUESTION = {"question": "What is the refund window for annual plans?"}


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app(build_engine(small_corpus()), KEYS))


def _auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def test_query_requires_bearer_key(client: TestClient) -> None:
    response = client.post("/v1/query", json=QUESTION)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_unknown_key_is_401(client: TestClient) -> None:
    assert client.post("/v1/query", json=QUESTION, headers=_auth("x" * 40)).status_code == 401


def test_principal_comes_from_key(client: TestClient) -> None:
    acme = client.post("/v1/query", json=QUESTION, headers=_auth(ACME_KEY)).json()
    assert acme["status"] == "ANSWERED"
    assert acme["citations"][0]["doc_id"] == "refund-policy-v3"
    globex = client.post("/v1/query", json=QUESTION, headers=_auth(GLOBEX_KEY)).json()
    assert globex["status"] == "ABSTAINED"
    assert globex["citations"] == []


def test_body_cannot_set_tenant(client: TestClient) -> None:
    body = {**QUESTION, "tenant_id": "acme", "roles": ["finance"]}
    response = client.post("/v1/query", json=body, headers=_auth(GLOBEX_KEY))
    assert response.status_code == 422


@pytest.mark.parametrize("question", ["", "x" * 2001])
def test_question_length_limited(client: TestClient, question: str) -> None:
    response = client.post("/v1/query", json={"question": question}, headers=_auth(ACME_KEY))
    assert response.status_code == 422


def test_no_keys_configured_rejects_all() -> None:
    locked = TestClient(create_app(build_engine(small_corpus()), {}))
    assert locked.post("/v1/query", json=QUESTION, headers=_auth(ACME_KEY)).status_code == 401
    assert locked.get("/healthz").json() == {"status": "ok"}


def test_create_app_rejects_weak_keys() -> None:
    with pytest.raises(ValueError, match="key"):
        create_app(build_engine(small_corpus()), {"a" * 40: KEYS[ACME_KEY]})
