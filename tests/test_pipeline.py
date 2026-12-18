import numpy as np
from rag.indexing import LocalIndex
from rag.pipeline import RAGPipeline
from rag.generation import INSUFFICIENT_EVIDENCE


class Embed:
    def embed_query(self, q):
        return np.array([1.0, 0.0])


class FakeGenerator:
    def generate(self, question, evidence):
        return f"Supported. [Document: {evidence[0]['document_name']}, Page: {evidence[0]['page_number']}]"


def test_persistence_delete_and_citations(tmp_path):
    index = LocalIndex(tmp_path, "fake")
    index.add(
        [
            dict(
                chunk_id="a",
                document_id="d",
                document_name="a.pdf",
                page_number=3,
                text="evidence",
            )
        ],
        np.array([[1.0, 0.0]]),
    )
    loaded = LocalIndex(tmp_path, "fake")
    result = RAGPipeline(loaded, Embed(), FakeGenerator()).ask("q", strategy="dense")
    assert "Page: 3" in result["answer"]
    loaded.delete_document("d")
    assert LocalIndex(tmp_path, "fake").chunks == []
    empty = RAGPipeline(loaded, Embed(), FakeGenerator()).ask("q")
    assert empty["answer"] == INSUFFICIENT_EVIDENCE


def test_incompatible_embedding_model_rejected(tmp_path):
    import pytest
    from rag.indexing import IndexError

    index = LocalIndex(tmp_path, "one")
    index.add([dict(chunk_id="a", document_id="d", text="x")], np.array([[1.0, 0.0]]))
    with pytest.raises(IndexError, match="Embedding model changed"):
        LocalIndex(tmp_path, "two")
