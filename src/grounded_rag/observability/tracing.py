"""OpenTelemetry tracing with per-stage timings.

Every query produces a ``rag.query`` span with child spans for retrieval, rerank,
generation and verification. Stage durations are also recorded as ``<stage>_ms``
attributes on the root span, so a slow or wrong answer can be traced to retrieval or
to reasoning at a glance. Span kinds follow OpenInference so Arize Phoenix renders them.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span

tracer = trace.get_tracer("grounded_rag")


def configure_tracing(
    endpoint: str | None, service_name: str = "grounded-hybrid-rag"
) -> TracerProvider | None:
    """Export spans over OTLP/HTTP to ``{endpoint}/v1/traces``; do nothing without an endpoint."""
    if not endpoint:
        return None
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    exporter = OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces")
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return provider


@contextmanager
def stage(name: str, timings: dict[str, float], kind: str = "CHAIN") -> Iterator[Span]:
    """Time a pipeline stage as a child span and record ``<name>_ms``."""
    start = time.perf_counter()
    with tracer.start_as_current_span(f"rag.{name}") as span:
        span.set_attribute("openinference.span.kind", kind)
        try:
            yield span
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            timings[f"{name}_ms"] = elapsed_ms
            span.set_attribute(f"{name}_ms", elapsed_ms)
