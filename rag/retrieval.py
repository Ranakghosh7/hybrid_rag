"""Dense and BM25 retrieval over the same metadata-preserving chunk records."""

from __future__ import annotations
import re
import numpy as np
from .indexing import LocalIndex


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.casefold())


def dense_search(
    query: str,
    index: LocalIndex,
    embedder,
    top_k: int = 5,
    document_ids: set[str] | None = None,
) -> list[dict]:
    if top_k <= 0 or not index.chunks:
        return []
    query_vector = np.asarray(embedder.embed_query(query), dtype=np.float32).reshape(-1)
    if index.vectors.ndim != 2 or query_vector.shape[0] != index.vectors.shape[1]:
        raise ValueError("Query and index embedding dimensions do not match")
    norms = np.linalg.norm(index.vectors, axis=1)
    scores = np.divide(
        index.vectors @ query_vector,
        norms,
        out=np.zeros(len(norms), dtype=np.float32),
        where=norms != 0,
    )
    candidates = [
        i
        for i, c in enumerate(index.chunks)
        if document_ids is None or c["document_id"] in document_ids
    ]
    candidates.sort(key=lambda i: (-float(scores[i]), index.chunks[i]["chunk_id"]))
    return [
        {**index.chunks[i], "score": float(scores[i]), "rank": rank}
        for rank, i in enumerate(candidates[:top_k], 1)
    ]


def bm25_search(
    query: str, chunks: list[dict], top_k: int = 5, document_ids: set[str] | None = None
) -> list[dict]:
    tokens = tokenize(query)
    if top_k <= 0 or not tokens:
        return []
    selected = [
        c for c in chunks if document_ids is None or c["document_id"] in document_ids
    ]
    if not selected:
        return []
    try:
        from rank_bm25 import BM25Okapi
    except ImportError as exc:
        raise RuntimeError("rank-bm25 is required; install requirements.txt") from exc
    scores = BM25Okapi([tokenize(c["text"]) for c in selected]).get_scores(tokens)
    order = [
        i
        for i in sorted(
            range(len(selected)),
            key=lambda i: (-float(scores[i]), selected[i]["chunk_id"]),
        )
        if scores[i] > 0
    ][:top_k]
    return [
        {**selected[i], "score": float(scores[i]), "rank": rank}
        for rank, i in enumerate(order, 1)
    ]
