import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from support import build_engine, small_corpus

from grounded_rag.models import Principal
from grounded_rag.observability.tracing import stage


@pytest.fixture(scope="module")
def exporter() -> InMemorySpanExporter:
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    trace.set_tracer_provider(provider)
    return memory


def test_stage_spans_record_ms_attributes(exporter: InMemorySpanExporter) -> None:
    exporter.clear()
    timings: dict[str, float] = {}
    with stage("retrieval", timings, kind="RETRIEVER"):
        pass
    (span,) = exporter.get_finished_spans()
    assert span.name == "rag.retrieval"
    assert span.attributes is not None
    assert span.attributes["openinference.span.kind"] == "RETRIEVER"
    assert span.attributes["retrieval_ms"] == timings["retrieval_ms"]
    assert timings["retrieval_ms"] >= 0.0


def test_query_root_span_separates_stage_timings(exporter: InMemorySpanExporter) -> None:
    exporter.clear()
    principal = Principal(tenant_id="acme", roles=frozenset({"employee"}))
    build_engine(small_corpus()).answer("What is the refund window for annual plans?", principal)
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert {
        "rag.query",
        "rag.retrieval",
        "rag.rerank",
        "rag.generation",
        "rag.verification",
    } <= set(spans)
    root = spans["rag.query"].attributes
    assert root is not None
    for key in ("retrieval_ms", "rerank_ms", "generation_ms", "verification_ms", "llm.cost_usd"):
        assert key in root
    assert root["rag.status"] == "ANSWERED"
    prompt_tokens = root["llm.token_count.prompt"]
    assert isinstance(prompt_tokens, int)
    assert prompt_tokens > 0
