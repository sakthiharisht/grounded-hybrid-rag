Embedder `fastembed:BAAI/bge-small-en-v1.5`, generator `mock-extractive`, store `sqlite`, abstain threshold 0.550, 40 questions

| Stage | Metric | Dense-only | Hybrid RRF | Hybrid + Rerank + Abstention |
|---|---|---:|---:|---:|
| Retrieval | Recall@5 | 1.000 | 1.000 | 1.000 |
| Retrieval | MRR | 0.935 | 0.898 | 1.000 |
| Retrieval | nDCG@5 | 0.954 | 0.924 | 1.000 |
| Retrieval | ACL leakage rate | 0.0% | 0.0% | 0.0% |
| End-to-end | Answer accuracy | 52.5% | 67.5% | 97.5% |
| End-to-end | Grounded faithfulness | 100.0% | 100.0% | 100.0% |
| End-to-end | Citation accuracy | 79.0% | 76.9% | 95.8% |
| End-to-end | Abstention precision | 100.0% | 100.0% | 93.8% |
| End-to-end | Abstention recall | 13.3% | 13.3% | 100.0% |
| End-to-end | p95 latency (ms) | 7.5 | 10.3 | 11.9 |
| End-to-end | Cost / query (USD) | $0.0000 | $0.0000 | $0.0000 |
| End-to-end | Tokens / query | 386 | 395 | 135 |

Answer accuracy by question category:

| Category | n | Dense-only | Hybrid RRF | Hybrid + Rerank + Abstention |
|---|---:|---:|---:|---:|
| exact_id | 8 | 100.0% | 100.0% | 100.0% |
| semantic | 9 | 100.0% | 100.0% | 100.0% |
| deprecated_trap | 6 | 0.0% | 100.0% | 83.3% |
| acl_trap | 6 | 66.7% | 66.7% | 100.0% |
| conflict | 3 | 0.0% | 0.0% | 100.0% |
| missing_parameter | 3 | 0.0% | 0.0% | 100.0% |
| unanswerable | 5 | 0.0% | 0.0% | 100.0% |
