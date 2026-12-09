"""HTTP API. The caller's tenant and roles come only from their API key."""

# No `from __future__ import annotations`: FastAPI must resolve the nested Depends at runtime.

import hashlib
import logging
from collections.abc import Mapping
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from grounded_rag.config import Settings, validate_api_key
from grounded_rag.engine import GroundedQAEngine
from grounded_rag.factory import build_engine
from grounded_rag.models import Principal, QAResponse
from grounded_rag.observability.tracing import configure_tracing

log = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    """Only the question. Tenant and roles in the body are rejected, never trusted."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def create_app(engine: GroundedQAEngine, api_keys: Mapping[str, Principal]) -> FastAPI:
    for key in api_keys:
        validate_api_key(key)
    principals = {_digest(key): principal for key, principal in api_keys.items()}
    bearer = HTTPBearer(auto_error=False)
    app = FastAPI(title="grounded-hybrid-rag", version="0.1.0")

    def authenticate(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> Principal:
        principal = (
            None if credentials is None else principals.get(_digest(credentials.credentials))
        )
        if principal is None:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                detail="a valid bearer API key is required",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return principal

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/query", response_model=QAResponse)
    def query(
        body: QueryRequest, principal: Annotated[Principal, Depends(authenticate)]
    ) -> QAResponse:
        return engine.answer(body.question, principal)

    return app


def app_from_env() -> FastAPI:
    """ASGI factory: ``uvicorn grounded_rag.api.app:app_from_env --factory``."""
    settings = Settings()
    configure_tracing(settings.otel_exporter_otlp_endpoint)
    api_keys = settings.api_principals()
    if not api_keys:
        log.warning("GHR_API_KEYS is empty: every /v1/query request will be rejected")
    return create_app(build_engine(settings), api_keys)
