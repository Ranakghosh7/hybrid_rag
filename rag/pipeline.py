"""Retrieval and optional generation orchestration."""

from __future__ import annotations
import logging
import time
from .retrieval import dense_search, bm25_search
from .fusion import reciprocal_rank_fusion
from .generation import INSUFFICIENT_EVIDENCE

logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(
        self, index, embedder, generator=None, rrf_k=60, context_max_chars=18000
    ):
        self.index, self.embedder, self.generator = index, embedder, generator
        self.rrf_k, self.context_max_chars = rrf_k, context_max_chars

    def retrieve(
        self,
        question,
        strategy="hybrid",
        dense_top_k=10,
        bm25_top_k=10,
        top_k=5,
        document_ids=None,
    ):
        start = time.perf_counter()
        dense = (
            dense_search(question, self.index, self.embedder, dense_top_k, document_ids)
            if strategy in {"dense", "hybrid"}
            else []
        )
        sparse = (
            bm25_search(question, self.index.chunks, bm25_top_k, document_ids)
            if strategy in {"bm25", "hybrid"}
            else []
        )
        if strategy == "dense":
            results = dense[:top_k]
        elif strategy == "bm25":
            results = sparse[:top_k]
        elif strategy == "hybrid":
            results = reciprocal_rank_fusion(dense, sparse, k=self.rrf_k, top_k=top_k)
        else:
            raise ValueError("strategy must be dense, bm25, or hybrid")
        selected, used, size = [], set(), 0
        for item in results:
            if item["chunk_id"] in used:
                continue
            length = len(item["text"])
            if size + length > self.context_max_chars:
                continue
            selected.append(item)
            used.add(item["chunk_id"])
            size += length
        elapsed = time.perf_counter() - start
        logger.info(
            "retrieval complete strategy=%s count=%d latency_ms=%.1f",
            strategy,
            len(selected),
            elapsed * 1000,
        )
        return {
            "evidence": selected,
            "retrieval_latency": elapsed,
            "dense_results": dense,
            "bm25_results": sparse,
        }

    def ask(self, question, strategy="hybrid", **kwargs):
        result = self.retrieve(question, strategy=strategy, **kwargs)
        if not result["evidence"]:
            result.update(answer=INSUFFICIENT_EVIDENCE, generation_latency=0.0)
            return result
        if self.generator is None:
            result.update(answer=None, generation_latency=None)
            return result
        start = time.perf_counter()
        result["answer"] = self.generator.generate(question, result["evidence"])
        result["generation_latency"] = time.perf_counter() - start
        return result
