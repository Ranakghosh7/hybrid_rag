"""Word-window chunking with stable metadata-aware identifiers."""

from __future__ import annotations
import hashlib
from dataclasses import dataclass
from .ingestion import Page


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    text: str
    content_hash: str


def chunk_pages(
    pages: list[Page], chunk_size: int = 400, overlap: int = 80
) -> list[Chunk]:
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    result = []
    step = chunk_size - overlap
    for page in pages:
        words = page.text.split()
        for start in range(0, len(words), step):
            text = " ".join(words[start : start + chunk_size]).strip()
            if not text:
                continue
            identity = f"{page.document_id}:{page.page_number}:{start}:{hashlib.sha256(text.encode()).hexdigest()[:12]}"
            cid = hashlib.sha256(identity.encode()).hexdigest()[:20]
            result.append(
                Chunk(
                    cid,
                    page.document_id,
                    page.document_name,
                    page.page_number,
                    text,
                    page.content_hash,
                )
            )
            if start + chunk_size >= len(words):
                break
    return result
