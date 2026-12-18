"""Reciprocal Rank Fusion; ranks are combined rather than incomparable scores."""

from __future__ import annotations


def reciprocal_rank_fusion(
    *ranked_lists: list[dict], k: int = 60, top_k: int = 5
) -> list[dict]:
    if k <= 0:
        raise ValueError("RRF constant k must be positive")
    scores: dict[str, float] = {}
    records: dict[str, dict] = {}
    best_rank: dict[str, int] = {}
    for results in ranked_lists:
        seen = set()
        for position, item in enumerate(results, 1):
            cid = item["chunk_id"]
            if cid in seen:
                continue
            seen.add(cid)
            rank = int(item.get("rank", position))
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            records.setdefault(
                cid,
                {
                    key: value
                    for key, value in item.items()
                    if key not in {"score", "rank"}
                },
            )
            best_rank[cid] = min(best_rank.get(cid, rank), rank)
    ordered = sorted(scores, key=lambda cid: (-scores[cid], best_rank[cid], cid))[
        : max(top_k, 0)
    ]
    return [
        {**records[cid], "score": scores[cid], "rank": rank}
        for rank, cid in enumerate(ordered, 1)
    ]
