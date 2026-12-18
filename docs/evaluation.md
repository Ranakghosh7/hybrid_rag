# Evaluation

`evaluation/dataset.example.json` shows the input shape. The sample is illustrative and not a validated benchmark. Replace the placeholder IDs with IDs manually judged relevant after inspecting the indexed chunk text. Keep the same question set, relevance labels, and `top_k` for Dense, BM25, and Hybrid runs.

Run with `python -m evaluation.evaluate dataset.json --top-k 5 --output results.csv`. Metrics are macro-averaged Precision@K, Recall@K, reciprocal rank, average precision, and retrieval latency. The benchmark excludes generation so it measures evidence retrieval rather than answer fluency. It requires an existing index and the embedding model used to build it.

For reproducibility, record the source documents, chunking settings, embedding model identifier, dataset revision, top K, and software versions. Annotate relevance independently where possible and adjudicate disagreements before interpreting small differences.
