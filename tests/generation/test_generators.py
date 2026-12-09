import re

import pytest
from support import make_chunk, scored

from grounded_rag.generation.generators import (
    INSUFFICIENT_CONTEXT,
    MockGenerator,
    make_generator,
)
from grounded_rag.generation.prompts import build_messages
from grounded_rag.models import ScoredChunk

CITATION = re.compile(r"\[([^\]:]+:[^\]]+)\]")


def _passages() -> list[ScoredChunk]:
    return scored(
        make_chunk(
            "refund-policy-v3",
            "Annual plans may request a full refund within 30 days of the invoice date. "
            "Monthly plans are not refundable.",
            heading=("Annual plans",),
        ),
        make_chunk("refund-sop", "Refunds are processed in Stripe within 5-7 business days."),
    )


def test_mock_is_deterministic_and_cites_every_sentence() -> None:
    question = "What is the refund window for annual plans?"
    first = MockGenerator().generate(question, _passages())
    second = MockGenerator().generate(question, _passages())
    assert first == second
    assert "30 days" in first.text
    sentences = [s for s in re.split(r"(?<=\.)\s+", first.text) if s]
    assert sentences
    for sentence in sentences:
        assert set(CITATION.findall(sentence)) <= {"refund-policy-v3:c0", "refund-sop:c0"}
        assert CITATION.search(sentence)
    assert first.cost_usd == 0.0
    assert first.input_tokens > first.output_tokens > 0


def test_mock_prefers_identifier_match() -> None:
    passages = scored(
        make_chunk(
            "api-errors",
            "Code: BIL-4021.\nMessage: Currency mismatch.",
            chunk_id="c1",
            heading=("Error codes", "BIL-4021"),
        ),
        make_chunk(
            "api-errors",
            "Code: BIL-4012.\nMessage: Seat limit exceeded.",
            chunk_id="c2",
            heading=("Error codes", "BIL-4012"),
        ),
    )
    answer = MockGenerator().generate("What does BIL-4012 mean?", passages).text
    assert "Seat limit exceeded" in answer
    assert "Currency mismatch" not in answer


def test_mock_reports_insufficient_context_without_passages() -> None:
    assert MockGenerator().generate("Anything?", []).text == INSUFFICIENT_CONTEXT


def test_prompt_contains_citation_ids_and_untrusted_marker() -> None:
    messages = build_messages("What is the refund window?", _passages())
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "untrusted" in messages[0]["content"].lower()
    assert "[refund-policy-v3:c0]" in messages[1]["content"]
    assert "status=active" in messages[1]["content"]
    assert messages[1]["content"].rstrip().endswith("What is the refund window?")


def test_make_generator_requires_model_for_openai() -> None:
    assert isinstance(make_generator("mock"), MockGenerator)
    with pytest.raises(ValueError, match="LLM_MODEL"):
        make_generator("openai")
    with pytest.raises(ValueError, match="unknown"):
        make_generator("nope")


def test_anthropic_provider_defaults_to_sonnet_through_litellm() -> None:
    pytest.importorskip("litellm")
    generator = make_generator("anthropic")
    assert getattr(generator, "model", None) == "anthropic/claude-sonnet-5-5"
    assert getattr(make_generator("openai", "gpt-x"), "model", None) == "openai/gpt-x"


def test_mock_answers_from_the_single_best_passage() -> None:
    record = make_chunk(
        "api-errors",
        "Code: BIL-4012.\nHttp status: 409.\nMessage: Seat limit exceeded.",
        chunk_id="c3",
        heading=("Error codes", "BIL-4012"),
    )
    changelog = make_chunk(
        "changelog",
        "- BIL-4012 is now also returned when bulk invites would exceed the seat limit.",
        heading=("2026.01",),
    )
    answer = MockGenerator().generate("What does error BIL-4012 mean?", scored(record, changelog))
    assert "Seat limit exceeded" in answer.text
    assert "changelog" not in answer.text


def test_mock_weights_passages_by_rank() -> None:
    lifetimes = make_chunk(
        "api-authentication",
        "Access tokens are valid for 60 minutes.\n\nRefresh tokens are valid for 30 days.",
        heading=("Token lifetimes",),
        title="API Authentication",
    )
    quickstart = make_chunk(
        "api-quickstart",
        "Send an OAuth access token in the Authorization header as a Bearer token.",
        heading=("Authentication",),
        title="API Quickstart",
    )
    question = "How long is an OAuth access token valid?"
    answer = MockGenerator().generate(question, scored(lifetimes, quickstart)).text
    assert "60 minutes" in answer
