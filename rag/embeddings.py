"""Lazy, cached Sentence Transformers embeddings."""

from __future__ import annotations
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=4)
def _load_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required; install requirements.txt"
        ) from exc
    return SentenceTransformer(model_name)


class Embedder:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        model=None,
        batch_size: int = 32,
    ):
        self.model_name, self._model, self.batch_size = model_name, model, batch_size

    @property
    def model(self):
        if self._model is None:
            self._model = _load_model(self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            dim = int(
                getattr(self.model, "get_sentence_embedding_dimension", lambda: 0)()
            )
            return np.empty((0, dim), dtype=np.float32)
        vectors = np.asarray(
            self.model.encode(
                texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ),
            dtype=np.float32,
        )
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("Embedding model returned an invalid vector shape")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = np.divide(
            vectors, norms, out=np.zeros_like(vectors), where=norms != 0
        )
        return vectors

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        if not text.strip():
            raise ValueError("Query must not be empty")
        return self.embed([text])[0]
