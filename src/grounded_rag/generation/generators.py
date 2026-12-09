"""Answer generators: a deterministic extractive mock and any LiteLLM-supported model."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from grounded_rag.generation.prompts import INSUFFICIENT_CONTEXT, build_messages
from grounded_rag.models import ScoredChunk
from grounded_rag.text import (
    content_terms,
    content_tokens,
    identifiers,
    idf,
    split_sentences,
    weighted_coverage,
)

__all__ = ["INSUFFICIENT_CONTEXT", "Generation", "Generator", "make_generator"]

log = logging.getLogger(__name__)

DEFAULT_ANTHROPIC_MODEL = "anthropic/claude-sonnet-5-5"


@dataclass(frozen=True)
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str


class Generator(Protocol):
    def generate(self, question: str, passages: Sequence[ScoredChunk]) -> Generation: ...


def _approx_tokens(text: str) -> int:
    return round(len(text.split()) * 4 / 3)


class MockGenerator:
    """Extractive stand-in for an LLM: quotes the best-matching sentences with citations.

    Like an overconfident model, it always answers when given any passage. Abstaining is
    the gate's job, not the generator's.
    """

    model = "mock-extractive"

    def __init__(self, max_sentences: int = 3) -> None:
        self._max_sentences = max_sentences

    def generate(self, question: str, passages: Sequence[ScoredChunk]) -> Generation:
        terms = content_terms(question)
        query_ids = identifiers(question)
        items = []
        for hit in passages:
            context = " ".join((hit.chunk.meta.title, *hit.chunk.heading_path))
            for sentence in split_sentences(hit.chunk.text):
                own = set(content_tokens(sentence))
                scoped = own | set(content_tokens(context))
                ids_ok = query_ids <= identifiers(f"{context} {sentence}")
                items.append((sentence, hit.chunk.citation, own, scoped, ids_ok))

        weights = idf(terms, [scoped for _, _, _, scoped, _ in items])
        ranked = []
        for order, (sentence, citation, own, scoped, ids_ok) in enumerate(items):
            score = weighted_coverage(terms, scoped, weights)
            score += 0.5 * weighted_coverage(terms, own, weights)
            score *= 1.0 if ids_ok else 0.25
            if score > 0:
                ranked.append((-score, order, sentence, citation))
        picked = sorted(ranked)[: self._max_sentences]

        if picked:
            text = " ".join(f"{s.rstrip('.!?')} [{c}]." for _, _, s, c in picked)
        else:
            text = INSUFFICIENT_CONTEXT
        prompt = " ".join(m["content"] for m in build_messages(question, passages))
        return Generation(text, _approx_tokens(prompt), _approx_tokens(text), 0.0, self.model)


class LiteLLMGenerator:
    """Any model LiteLLM can call, for example ``anthropic/claude-sonnet-5-5``."""

    def __init__(self, model: str, max_tokens: int = 400) -> None:
        import litellm

        self._litellm: Any = litellm
        self.model = model
        self._max_tokens = max_tokens

    def generate(self, question: str, passages: Sequence[ScoredChunk]) -> Generation:
        response = self._litellm.completion(
            model=self.model,
            messages=build_messages(question, passages),
            max_tokens=self._max_tokens,
        )
        text = (response.choices[0].message.content or "").strip()
        usage = response.usage
        try:
            cost = float(self._litellm.completion_cost(completion_response=response))
        except Exception:  # LiteLLM raises a bare Exception for models it cannot price.
            log.warning("no price known for %s; reporting cost as 0", self.model, exc_info=True)
            cost = 0.0
        return Generation(
            text, int(usage.prompt_tokens), int(usage.completion_tokens), cost, self.model
        )


def make_generator(provider: str, model: str | None = None) -> Generator:
    if provider == "mock":
        return MockGenerator()
    if provider == "anthropic":
        return LiteLLMGenerator(model or DEFAULT_ANTHROPIC_MODEL)
    if provider in ("openai", "litellm"):
        if not model:
            raise ValueError(f"LLM_MODEL is required when LLM_PROVIDER={provider}")
        prefixed = model if provider == "litellm" or "/" in model else f"openai/{model}"
        return LiteLLMGenerator(prefixed)
    raise ValueError(f"unknown LLM provider {provider!r}")
