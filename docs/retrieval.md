# Retrieval algorithms

## Dense search

The configured Sentence Transformers model encodes chunks and queries. Vectors are L2-normalized; dense scores are cosine similarity, computed using NumPy matrix operations. An optional set of document IDs narrows candidates.

## BM25

Text is case-folded and tokenized into Unicode word tokens. `rank-bm25` computes a lexical score for each chunk. BM25 and cosine scores have different scales and semantics, so adding them directly would make the result sensitive to arbitrary score ranges.

## Reciprocal Rank Fusion

Hybrid retrieval combines positions, not raw scores:

`RRF_score(d) = Σ 1 / (k + rank_i(d))`

The default constant is 60. Each chunk contributes at most once per ranked list; repeated chunk IDs across lists contribute once per list. Ties are resolved by best observed rank and then stable chunk ID.

The `RAGPipeline.retrieve` method returns evidence and per-strategy results without any LLM call. This is the preferred API for retrieval experiments.
