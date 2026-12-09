Embedder `mock-hash-384`, generator `mock-extractive`, store `sqlite`, abstain threshold 0.400, 40 questions

| Stage | Metric | Dense-only | Hybrid RRF | Hybrid + Rerank + Abstention |
|---|---|---:|---:|---:|
| Retrieval | Recall@5 | 1.000 | 1.000 | 1.000 |
| Retrieval | MRR | 0.935 | 0.898 | 1.000 |
| Retrieval | nDCG@5 | 0.953 | 0.922 | 1.000 |
| Retrieval | ACL leakage rate | 0.0% | 0.0% | 0.0% |
| End-to-end | Answer accuracy | 52.5% | 67.5% | 100.0% |
| End-to-end | Grounded faithfulness | 100.0% | 100.0% | 100.0% |
| End-to-end | Citation accuracy | 75.8% | 79.0% | 96.0% |
| End-to-end | Abstention precision | 100.0% | 100.0% | 100.0% |
| End-to-end | Abstention recall | 13.3% | 13.3% | 100.0% |
| End-to-end | p95 latency (ms) | 1.3 | 3.4 | 3.7 |
| End-to-end | Cost / query (USD) | $0.0000 | $0.0000 | $0.0000 |
| End-to-end | Tokens / query | 381 | 395 | 142 |

Answer accuracy by question category:

| Category | n | Dense-only | Hybrid RRF | Hybrid + Rerank + Abstention |
|---|---:|---:|---:|---:|
| exact_id | 8 | 100.0% | 100.0% | 100.0% |
| semantic | 9 | 100.0% | 100.0% | 100.0% |
| deprecated_trap | 6 | 0.0% | 100.0% | 100.0% |
| acl_trap | 6 | 66.7% | 66.7% | 100.0% |
| conflict | 3 | 0.0% | 0.0% | 100.0% |
| missing_parameter | 3 | 0.0% | 0.0% | 100.0% |
| unanswerable | 5 | 0.0% | 0.0% | 100.0% |
