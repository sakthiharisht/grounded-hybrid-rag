# ADR 0003: Calibrated abstention thresholds and an ordered clarification gate

- Status: accepted
- Date: 2026-12-10

## Context

An answer engine that never says "I don't know" will answer unanswerable, restricted,
ambiguous and contradictory questions with confident text. A fixed similarity cutoff
picked by eye does not transfer between embedders: bge-small cosines sit in a narrow
high band, while the hashing embedder's sit lower.

## Decision

**Gate order** (first match wins, before any generation):

1. **Low evidence**: no reranked passage in the top 5 scores at or above the threshold,
   or the question has no content words. The clarifying question names the user's
   words that appear in no document they can access.
2. **Missing parameter**: the best passage lists two or more values of a `varies_by`
   dimension declared in its document's metadata (for example
   `plan: [Starter, Pro, Enterprise]`), and the question names none. The engine asks
   "Which plan are you asking about: …?".
3. **Unresolved conflict** (ADR 0002): the engine quotes both sources with status and
   effective date and asks which applies.

After generation, the **claim verifier** removes any sentence that cites nothing, cites a
passage that was not in context, contains a number or identifier missing from its
citation, or shares too few content words with it. If nothing survives, the response is
`ABSTAINED` with reason `unsupported`.

**Calibration.** `ghr calibrate` sweeps thresholds 0.20-0.80 over
`evals/calibration.jsonl`: 18 questions written separately from the golden set and
checked to be disjoint by a test. It picks the threshold with the best end-to-end
accuracy, breaking ties toward higher abstention precision and then the higher
threshold. Defaults live in `config.DEFAULT_THRESHOLDS` and `ABSTAIN_THRESHOLD`
overrides them (validated to [0.05, 0.95], so abstention cannot be switched off by
accident).

| Embedder | Accuracy plateau on the calibration set | Chosen |
|---|---|---:|
| `mock` (hashing) | 0.300-0.400 | 0.400 |
| `fastembed` (bge-small-en-v1.5) | 0.475-0.550 | 0.550 |

The golden set is never used to choose thresholds.

## Consequences

- Thresholds are tied to the embedder and the reranker weights. Changing either means
  re-running `make calibrate`. The CI gates (`evals/gates.json`) catch drift.
- 18 calibration questions is small. The plateau is wide, which helps, but a production
  deployment should calibrate on its own labelled questions.
- Taking the top of the plateau favours abstaining. On the golden set with bge-small
  this costs one false abstention (abstention precision 93.8%) and no fabricated
  answers.

## Alternatives considered

- **Let the LLM decide** ("say INSUFFICIENT_CONTEXT if unsure"): kept as a backstop, but
  models comply unevenly, and it cannot catch ACL-restricted or conflicting evidence it
  never saw.
- **Per-query adaptive thresholds**: harder to audit, and nothing in the data justified
  them.
