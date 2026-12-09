"""Post-generation claim verification.

Each sentence of an answer is a claim. A claim is supported only if it cites at least
one passage that was actually in the generator's context, every number and identifier
in it appears in the cited text, and enough of its content words do. Unsupported claims
are removed from the answer that reaches the user.

This check is lexical and numeric, not semantic entailment: it catches fabricated
citations, invented numbers and off-topic claims, not subtle paraphrase errors.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from grounded_rag.models import Chunk, ScoredChunk
from grounded_rag.text import (
    content_terms,
    content_tokens,
    identifiers,
    numbers,
    quantities,
    split_sentences,
)

CITATION_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9._-]*):(c\d+)\]")
_LINK_RE = re.compile(
    r"https?://[^\s\[\]()<>\"']+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+|\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(r"\b(?:not|no|never|nor|none|cannot|without|\w+n't)\b", re.IGNORECASE)


def _links(text: str) -> set[str]:
    """URLs, emails and domains: like numbers, they must appear verbatim in the evidence."""
    return {m.group().lower().rstrip(".,;:") for m in _LINK_RE.finditer(text)}


def _negations(text: str) -> set[str]:
    """Negation markers, normalised so \"isn't\", \"cannot\" and \"not\" compare equal."""
    found = set()
    for match in _NEGATION_RE.finditer(text):
        word = match.group().lower()
        found.add("not" if word in ("not", "cannot") or word.endswith("n't") else word)
    return found


@dataclass(frozen=True)
class ClaimCheck:
    sentence: str
    claim: str
    citations: tuple[str, ...]
    supported: bool
    reason: str | None


@dataclass(frozen=True)
class VerificationResult:
    checks: list[ClaimCheck]

    @property
    def faithfulness(self) -> float:
        if not self.checks:
            return 0.0
        return sum(c.supported for c in self.checks) / len(self.checks)

    @property
    def unsupported(self) -> list[ClaimCheck]:
        return [c for c in self.checks if not c.supported]

    def supported_answer(self) -> str:
        return " ".join(c.sentence for c in self.checks if c.supported)


def _sentences(answer: str) -> list[str]:
    """Split into sentences, attaching a trailing citation-only fragment to its sentence."""
    merged: list[str] = []
    for sentence in split_sentences(answer):
        if merged and not CITATION_RE.sub("", sentence).strip(" .;,"):
            merged[-1] = f"{merged[-1]} {sentence}"
        else:
            merged.append(sentence)
    return merged


def _reason(
    claim: str,
    citations: tuple[str, ...],
    context: dict[str, Chunk],
    question: str,
    min_term_support: float,
) -> str | None:
    if not citations:
        return "no_citation"
    if any(c not in context for c in citations):
        return "unknown_citation"
    terms = content_terms(claim)
    if not terms:
        return "no_content"
    evidence = " ".join(context[c].search_text for c in citations)
    if not _links(claim) <= _links(evidence):
        return "unsupported_link"
    if not _negations(claim) <= _negations(evidence):
        return "negation_mismatch"
    # Numbers and identifiers may also come from the question ("a refund of $800 needs ...").
    if not numbers(claim) <= numbers(evidence) | numbers(question):
        return "unsupported_number"
    if not identifiers(claim) <= identifiers(evidence) | identifiers(question):
        return "unsupported_identifier"
    # Leading-question guard: a value the passage states differently is only acceptable
    # alongside the passage's own value ("$800 is above the $500 limit"), never instead of it.
    evidence_quantities = quantities(evidence)
    for kind, values in quantities(claim).items():
        if kind in evidence_quantities and values.isdisjoint(evidence_quantities[kind]):
            return "contradicts_evidence"
    evidence_terms = set(content_tokens(evidence))
    if sum(t in evidence_terms for t in terms) / len(terms) < min_term_support:
        return "low_overlap"
    return None


def verify_answer(
    answer: str,
    passages: Sequence[ScoredChunk],
    *,
    question: str = "",
    min_term_support: float = 0.6,
) -> VerificationResult:
    if not 0.0 < min_term_support <= 1.0:  # also rejects NaN
        raise ValueError(f"min_term_support must be in (0, 1], got {min_term_support!r}")
    context = {hit.chunk.citation: hit.chunk for hit in passages}
    sentences = _sentences(answer)
    cited = [
        tuple(dict.fromkeys(f"{m[1].lower()}:{m[2]}" for m in CITATION_RE.finditer(s)))
        for s in sentences
    ]
    # Models often cite once after a multi-sentence span, so an uncited sentence inherits the
    # next citation. It must still pass every evidence check against that passage.
    following: tuple[str, ...] = ()
    for i in reversed(range(len(sentences))):
        following = cited[i] = cited[i] or following
    checks = []
    for sentence, citations in zip(sentences, cited, strict=True):
        claim = " ".join(CITATION_RE.sub(" ", sentence).split())
        reason = _reason(claim, citations, context, question, min_term_support)
        checks.append(ClaimCheck(sentence, claim, citations, reason is None, reason))
    return VerificationResult(checks)
