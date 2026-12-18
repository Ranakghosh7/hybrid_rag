"""Environment-backed configuration for HybridRAG."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    embedding_model: str = os.getenv(
        "HYBRIDRAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    generation_model: str = os.getenv("OLLAMA_MODEL", "llama3.2:latest")
    upload_dir: Path = Path(
        os.getenv("HYBRIDRAG_UPLOAD_DIR", str(ROOT / "data/uploads"))
    )
    index_dir: Path = Path(os.getenv("HYBRIDRAG_INDEX_DIR", str(ROOT / "data/index")))
    max_upload_mb: int = int(os.getenv("HYBRIDRAG_MAX_UPLOAD_MB", "50"))
    chunk_size: int = int(os.getenv("HYBRIDRAG_CHUNK_SIZE", "400"))
    chunk_overlap: int = int(os.getenv("HYBRIDRAG_CHUNK_OVERLAP", "80"))
    context_max_chars: int = int(os.getenv("HYBRIDRAG_CONTEXT_MAX_CHARS", "18000"))
    request_timeout: float = float(os.getenv("HYBRIDRAG_TIMEOUT", "60"))


settings = Settings()
