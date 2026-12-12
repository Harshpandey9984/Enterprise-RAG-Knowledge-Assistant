# Enterprise RAG Retrieval Evaluation Report

- **Corpus**: 6 documents, 14 chunks
- **Answerable Queries**: 16
- **Unanswerable Fallback Accuracy**: 1.0
- **Prompt-Injection Block Rate**: 1.0

| Retrieval Mode | Hit@1 | Hit@3 | Hit@5 | MRR | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `vector` | 0.8125 | 0.9375 | 1.0000 | 0.8875 | 0.486 | 0.661 |
| `fts` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.049 | 0.071 |
| `hybrid_rrf` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.787 | 2.047 |
| `hybrid_rerank` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.773 | 1.029 |
