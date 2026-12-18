"""Safe, page-aware PDF ingestion."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable

logger = logging.getLogger(__name__)


@dataclass
class Page:
    document_id: str
    document_name: str
    page_number: int
    text: str
    content_hash: str


@dataclass
class IngestionError:
    filename: str
    message: str


@dataclass
class IngestionResult:
    pages: list[Page]
    errors: list[IngestionError]
    documents: list[dict]


def _chunks(stream: BinaryIO, limit: int = 1024 * 1024):
    while True:
        part = stream.read(limit)
        if not part:
            break
        yield part


def ingest_pdfs(files: Iterable, max_upload_mb: int = 50) -> IngestionResult:
    """Extract PDF page text from paths or file-like uploads, limiting bytes read."""
    pages: list[Page] = []
    errors: list[IngestionError] = []
    documents: list[dict] = []
    seen: set[str] = set()
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF is required for PDF ingestion; install requirements.txt"
        ) from exc
    for item in files:
        raw_name = getattr(item, "name", None) or (
            str(item) if isinstance(item, (str, Path)) else "upload.pdf"
        )
        name = Path(raw_name).name
        if Path(name).suffix.lower() != ".pdf":
            errors.append(
                IngestionError(name, "Unsupported file format; upload a PDF.")
            )
            continue
        try:
            if isinstance(item, (str, Path)):
                stream = open(item, "rb")
                close = True
            else:
                stream = item
                close = False
                if hasattr(stream, "seek"):
                    stream.seek(0)
            limit = max_upload_mb * 1024 * 1024
            content = bytearray()
            for part in _chunks(stream):
                content.extend(part)
                if len(content) > limit:
                    raise ValueError(
                        f"File exceeds the {max_upload_mb} MB upload limit."
                    )
            if close:
                stream.close()
            raw = bytes(content)
            if not raw.startswith(b"%PDF-"):
                raise ValueError("File content is not a valid PDF.")
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen:
                errors.append(
                    IngestionError(
                        name, "Duplicate document content; already included."
                    )
                )
                continue
            seen.add(digest)
            doc_id = digest[:16]
            try:
                doc = fitz.open(stream=raw, filetype="pdf")
            except Exception as exc:
                raise ValueError("PDF is unreadable or damaged.") from exc
            if doc.needs_pass:
                errors.append(IngestionError(name, "Encrypted PDF is not supported."))
                doc.close()
                continue
            extracted = []
            for index, pdf_page in enumerate(doc):
                text = pdf_page.get_text("text").strip()
                if text:
                    extracted.append(Page(doc_id, name, index + 1, text, digest))
            page_count = len(doc)
            doc.close()
            if not extracted:
                errors.append(
                    IngestionError(
                        name,
                        "No extractable text found. This may be a scanned PDF; OCR is not yet supported.",
                    )
                )
                continue
            pages.extend(extracted)
            documents.append(
                {
                    "document_id": doc_id,
                    "document_name": name,
                    "content_hash": digest,
                    "page_count": page_count,
                    "text_page_count": len(extracted),
                }
            )
        except ValueError as exc:
            errors.append(IngestionError(name, str(exc)))
        except Exception:
            logger.exception("PDF ingestion failed for %s", name)
            errors.append(IngestionError(name, "Could not read this PDF."))
    return IngestionResult(pages, errors, documents)
