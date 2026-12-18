import sys
import types
import numpy as np
from rag.retrieval import dense_search, bm25_search
from rag.indexing import LocalIndex


class FakeEmbedder:
    def embed_query(self, query):
        return np.array([1.0, 0.0])


def test_dense_ranking_and_filter(tmp_path):
    index = LocalIndex(tmp_path, "fake")
    chunks = [
        dict(chunk_id="a", document_id="d1", text="A"),
        dict(chunk_id="b", document_id="d2", text="B"),
    ]
    index.add(chunks, np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert dense_search("q", index, FakeEmbedder())[0]["chunk_id"] == "a"
    assert [
        r["chunk_id"]
        for r in dense_search("q", index, FakeEmbedder(), document_ids={"d2"})
    ] == ["b"]


def test_bm25_and_empty_query(monkeypatch):
    class FakeBM25:
        def __init__(self, corpus):
            self.corpus = corpus

        def get_scores(self, query):
            return [2.0 if "fox" in row else 0.0 for row in self.corpus]

    monkeypatch.setitem(
        sys.modules, "rank_bm25", types.SimpleNamespace(BM25Okapi=FakeBM25)
    )
    docs = [
        dict(chunk_id="x", document_id="d", text="quick brown fox"),
        dict(chunk_id="y", document_id="d", text="slow turtle"),
    ]
    assert bm25_search("fox", docs)[0]["chunk_id"] == "x"
    assert bm25_search("", docs) == []
