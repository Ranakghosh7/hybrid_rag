import numpy as np
import pytest
from rag.embeddings import Embedder


class FakeModel:
    def encode(self, texts, **kwargs):
        return np.array([[3.0, 4.0] for _ in texts])

    def get_sentence_embedding_dimension(self):
        return 2


def test_embeddings_are_normalized_and_empty_is_shaped():
    embedder = Embedder("fake", FakeModel())
    assert np.allclose(embedder.embed_documents(["x"]), [[0.6, 0.8]])
    assert embedder.embed_documents([]).shape == (0, 2)
    with pytest.raises(ValueError):
        embedder.embed_query(" ")
