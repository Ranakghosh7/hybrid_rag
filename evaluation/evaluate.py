"""Run Dense, BM25 and Hybrid retrieval on a manually-labelled dataset."""

from __future__ import annotations
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import settings
from rag.embeddings import Embedder
from rag.indexing import LocalIndex
from rag.pipeline import RAGPipeline
from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    average_precision,
)


def evaluate(dataset_path: Path, index_dir: Path, top_k: int, output: Path, model: str):
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    index = LocalIndex(index_dir, model)
    pipeline = RAGPipeline(index, Embedder(model), context_max_chars=10**9)
    rows = []
    for strategy in ("dense", "bm25", "hybrid"):
        values = {
            name: []
            for name in ("precision", "recall", "mrr", "map", "latency_seconds")
        }
        for item in data:
            start = time.perf_counter()
            results = pipeline.retrieve(
                item["question"],
                strategy=strategy,
                top_k=top_k,
                dense_top_k=top_k,
                bm25_top_k=top_k,
            )["evidence"]
            elapsed = time.perf_counter() - start
            ids = [r["chunk_id"] for r in results]
            relevant = set(item["relevant_chunk_ids"])
            values["precision"].append(precision_at_k(ids, relevant, top_k))
            values["recall"].append(recall_at_k(ids, relevant, top_k))
            values["mrr"].append(reciprocal_rank(ids, relevant))
            values["map"].append(average_precision(ids, relevant))
            values["latency_seconds"].append(elapsed)
        rows.append(
            {
                "strategy": strategy,
                "questions": len(data),
                **{
                    key: sum(vals) / len(vals) if vals else 0.0
                    for key, vals in values.items()
                },
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".csv":
        with output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    else:
        output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--index-dir", type=Path, default=settings.index_dir)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("evaluation/results.json"))
    parser.add_argument("--model", default=settings.embedding_model)
    args = parser.parse_args()
    rows = evaluate(args.dataset, args.index_dir, args.top_k, args.output, args.model)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
