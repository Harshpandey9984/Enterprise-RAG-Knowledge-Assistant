# Enterprise RAG Retrieval Evaluation Report

- **Corpus**: 6 documents, 14 chunks
- **Answerable Queries**: 16
- **Unanswerable Fallback Accuracy**: 1.0
- **Prompt-Injection Block Rate**: 1.0

| Retrieval Mode | Hit@1 | Hit@3 | Hit@5 | MRR | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `vector` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 17.138 | 40.204 |
| `fts` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.099 | 0.177 |
| `hybrid_rrf` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 18.319 | 21.404 |
| `hybrid_rerank` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 205.803 | 852.141 |
