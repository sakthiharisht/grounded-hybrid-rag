Embedder `fastembed:BAAI/bge-small-en-v1.5`, generator `mock-extractive`, store `postgres`, abstain threshold 0.550, 40 questions

| Stage | Metric | Dense-only | Hybrid RRF | Hybrid + Rerank + Abstention |
|---|---|---:|---:|---:|
| Retrieval | Recall@5 | 1.000 | 1.000 | 1.000 |
| Retrieval | MRR | 0.919 | 0.844 | 0.984 |
| Retrieval | nDCG@5 | 0.942 | 0.884 | 0.988 |
| Retrieval | ACL leakage rate | 0.0% | 0.0% | 0.0% |
| End-to-end | Answer accuracy | 57.5% | 62.5% | 97.5% |
| End-to-end | Grounded faithfulness | 100.0% | 100.0% | 100.0% |
| End-to-end | Citation accuracy | 83.9% | 90.3% | 100.0% |
| End-to-end | Abstention precision | 100.0% | 100.0% | 93.8% |
| End-to-end | Abstention recall | 13.3% | 13.3% | 100.0% |
| End-to-end | p95 latency (ms) | 11.7 | 14.6 | 14.4 |
| End-to-end | Cost / query (USD) | $0.0000 | $0.0000 | $0.0000 |
| End-to-end | Tokens / query | 372 | 389 | 142 |

Answer accuracy by question category:

| Category | n | Dense-only | Hybrid RRF | Hybrid + Rerank + Abstention |
|---|---:|---:|---:|---:|
| exact_id | 8 | 87.5% | 87.5% | 100.0% |
| semantic | 9 | 100.0% | 100.0% | 100.0% |
| deprecated_trap | 6 | 50.0% | 83.3% | 83.3% |
| acl_trap | 6 | 66.7% | 66.7% | 100.0% |
| conflict | 3 | 0.0% | 0.0% | 100.0% |
| missing_parameter | 3 | 0.0% | 0.0% | 100.0% |
| unanswerable | 5 | 0.0% | 0.0% | 100.0% |
