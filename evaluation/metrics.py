"""Standard ranked retrieval metrics."""

from __future__ import annotations


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return sum(cid in relevant for cid in retrieved[:k]) / max(k, 1)


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return (
        sum(cid in relevant for cid in retrieved[:k]) / len(relevant)
        if relevant
        else 0.0
    )


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    return next(
        (1.0 / rank for rank, cid in enumerate(retrieved, 1) if cid in relevant), 0.0
    )


def average_precision(retrieved: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, cid in enumerate(retrieved, 1):
        if cid in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)
