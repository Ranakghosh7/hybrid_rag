"""Atomic local NumPy and JSON index persistence."""

from __future__ import annotations
import json
import os
import tempfile
from pathlib import Path
import numpy as np


class IndexError(ValueError):
    """Corrupt or incompatible index."""


class LocalIndex:
    def __init__(self, directory: str | Path, embedding_model: str):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model
        self.chunks: list[dict] = []
        self.vectors = np.empty((0, 0), dtype=np.float32)
        self._load()

    @property
    def metadata_path(self):
        return self.directory / "metadata.json"

    @property
    def vectors_path(self):
        return self.directory / "vectors.npy"

    def _load(self):
        if not self.metadata_path.exists() and not self.vectors_path.exists():
            return
        try:
            data = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if data["embedding_model"] != self.embedding_model:
                raise IndexError(
                    "Embedding model changed; rebuild the index before searching."
                )
            vectors = np.load(self.vectors_path, allow_pickle=False)
            chunks = data["chunks"]
            if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
                raise ValueError("row mismatch")
            self.chunks, self.vectors = chunks, vectors.astype(np.float32)
        except IndexError:
            raise
        except Exception as exc:
            raise IndexError(
                "Index files are corrupt or incompatible; rebuild the index."
            ) from exc

    def save(self):
        with tempfile.TemporaryDirectory(dir=self.directory) as tmp:
            tmp = Path(tmp)
            np.save(tmp / "vectors.npy", self.vectors, allow_pickle=False)
            (tmp / "metadata.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "embedding_model": self.embedding_model,
                        "chunks": self.chunks,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            os.replace(tmp / "vectors.npy", self.vectors_path)
            os.replace(tmp / "metadata.json", self.metadata_path)

    def add(self, chunks, vectors):
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or len(chunks) != vectors.shape[0]:
            raise ValueError("Chunk/vector row mismatch")
        if self.vectors.size and self.vectors.shape[1] != vectors.shape[1]:
            raise ValueError("Embedding dimensions do not match index")
        existing = {c["chunk_id"] for c in self.chunks}
        fresh = [
            (c, v) for c, v in zip(chunks, vectors) if c["chunk_id"] not in existing
        ]
        if fresh:
            self.chunks.extend(
                [
                    c.__dict__.copy() if hasattr(c, "__dict__") else dict(c)
                    for c, _ in fresh
                ]
            )
            vals = np.stack([v for _, v in fresh])
            self.vectors = (
                vals if self.vectors.size == 0 else np.vstack((self.vectors, vals))
            )
            self.save()

    def delete_document(self, document_id: str):
        keep = [i for i, c in enumerate(self.chunks) if c["document_id"] != document_id]
        self.chunks = [self.chunks[i] for i in keep]
        if self.vectors.ndim == 2:
            self.vectors = (
                self.vectors[keep]
                if keep
                else np.empty((0, self.vectors.shape[1]), dtype=np.float32)
            )
        self.save()

    def clear(self):
        self.chunks = []
        self.vectors = np.empty((0, 0), dtype=np.float32)
        self.save()
