Embedder `fastembed:BAAI/bge-small-en-v1.5`, generator `anthropic/claude-sonnet-5-5`, store `sqlite`, abstain threshold 0.550, 40 questions

| Stage | Metric | Dense-only | Hybrid RRF | Hybrid + Rerank + Abstention |
|---|---|---:|---:|---:|
| Retrieval | Recall@5 | 1.000 | 1.000 | 1.000 |
| Retrieval | MRR | 0.919 | 0.882 | 0.984 |
| Retrieval | nDCG@5 | 0.942 | 0.912 | 0.988 |
| Retrieval | ACL leakage rate | 0.0% | 0.0% | 0.0% |
| End-to-end | Answer accuracy | 85.0% | 85.0% | 97.5% |
| End-to-end | Grounded faithfulness | 95.7% | 94.1% | 100.0% |
| End-to-end | Citation accuracy | 93.5% | 96.8% | 89.6% |
| End-to-end | Abstention precision | 100.0% | 100.0% | 93.8% |
| End-to-end | Abstention recall | 60.0% | 60.0% | 100.0% |
| End-to-end | p95 latency (ms) | 1818.7 | 2277.7 | 1411.9 |
| End-to-end | Cost / query (USD) | $0.0021 | $0.0021 | $0.0008 |
| End-to-end | Tokens / query | 757 | 769 | 264 |

Answer accuracy by question category:

| Category | n | Dense-only | Hybrid RRF | Hybrid + Rerank + Abstention |
|---|---:|---:|---:|---:|
| exact_id | 8 | 100.0% | 100.0% | 100.0% |
| semantic | 9 | 100.0% | 100.0% | 100.0% |
| deprecated_trap | 6 | 100.0% | 100.0% | 83.3% |
| acl_trap | 6 | 100.0% | 100.0% | 100.0% |
| conflict | 3 | 0.0% | 0.0% | 100.0% |
| missing_parameter | 3 | 0.0% | 0.0% | 100.0% |
| unanswerable | 5 | 100.0% | 100.0% | 100.0% |
