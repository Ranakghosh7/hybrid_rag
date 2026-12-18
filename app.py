"""Streamlit interface for local document Q&A."""

from __future__ import annotations
import logging
import streamlit as st
from config import settings
from rag.ingestion import ingest_pdfs
from rag.chunking import chunk_pages
from rag.embeddings import Embedder
from rag.indexing import LocalIndex, IndexError
from rag.pipeline import RAGPipeline
from rag.generation import OllamaGenerator

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
st.set_page_config(page_title="HybridRAG", page_icon="📚", layout="wide")
st.title("HybridRAG — Evidence-Grounded Document Intelligence")
st.caption(
    "Local-first document retrieval with dense semantic search, BM25 keyword search, and Reciprocal Rank Fusion."
)
settings.index_dir.mkdir(parents=True, exist_ok=True)
try:
    index = LocalIndex(settings.index_dir, settings.embedding_model)
except IndexError as exc:
    st.error(str(exc))
    st.stop()
embedder = Embedder(settings.embedding_model)


def make_pipeline(with_generator=True):
    generator = (
        OllamaGenerator(
            settings.ollama_host, settings.generation_model, settings.request_timeout
        )
        if with_generator
        else None
    )
    return RAGPipeline(
        index, embedder, generator, context_max_chars=settings.context_max_chars
    )


with st.sidebar:
    st.header("Configuration")
    st.caption(f"Embedding: `{settings.embedding_model}`")
    st.caption(f"Ollama: `{settings.generation_model}` at `{settings.ollama_host}`")
    st.metric("Indexed chunks", len(index.chunks))
    docs = {}
    for chunk in index.chunks:
        entry = docs.setdefault(
            chunk["document_id"],
            {"name": chunk["document_name"], "pages": set(), "chunks": 0},
        )
        entry["pages"].add(chunk["page_number"])
        entry["chunks"] += 1
    st.metric("Indexed documents", len(docs))
    if st.button("Rebuild index", help="Re-embed all currently indexed chunks"):
        try:
            index.vectors = embedder.embed_documents([c["text"] for c in index.chunks])
            index.save()
            st.success("Index rebuilt.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not rebuild index: {exc}")
    if st.button("Clear index"):
        index.clear()
        st.success("Index cleared.")
        st.rerun()

st.subheader("Document management")
uploads = st.file_uploader(
    "Upload PDF documents", type=["pdf"], accept_multiple_files=True
)
if uploads and st.button("Index uploaded PDFs", type="primary"):
    try:
        st.session_state.pop("indexing_status", None)
        st.session_state.pop("indexing_error", None)
        st.session_state.pop("indexing_diagnostics", None)
        progress = st.progress(0, text="Extracting PDF text…")
        logger = logging.getLogger(__name__)
        logger.info("PDF ingestion started files=%d", len(uploads))
        result = ingest_pdfs(uploads, settings.max_upload_mb)
        logger.info(
            "PDF ingestion finished documents=%d text_pages=%d errors=%d",
            len(result.documents),
            len(result.pages),
            len(result.errors),
        )
        progress.progress(30, text="Chunking extracted pages…")
        new_chunks = chunk_pages(
            result.pages, settings.chunk_size, settings.chunk_overlap
        )
        logger.info("Chunking finished chunks=%d", len(new_chunks))
        st.session_state.indexing_diagnostics = {
            "uploaded_files": len(uploads),
            "documents": len(result.documents),
            "text_pages": len(result.pages),
            "chunks": len(new_chunks),
            "indexed_chunks": 0,
            "errors": [f"{error.filename}: {error.message}" for error in result.errors],
        }
        if result.errors:
            for error in result.errors:
                st.error(f"{error.filename}: {error.message}")
        if not result.pages:
            raise ValueError("No pages with extractable text were found; nothing was indexed.")
        if not new_chunks:
            raise ValueError("No chunks were generated from the extracted PDF text.")

        progress.progress(55, text="Generating embeddings…")
        vectors = embedder.embed_documents([chunk.text for chunk in new_chunks])
        if vectors.ndim != 2 or vectors.shape[0] != len(new_chunks):
            raise ValueError(
                f"Embedding count mismatch: {len(new_chunks)} chunks, "
                f"{vectors.shape[0] if vectors.ndim else 0} vectors."
            )
        if index.vectors.size and vectors.shape[1] != index.vectors.shape[1]:
            raise ValueError(
                f"Embedding dimension mismatch: received {vectors.shape[1]}, "
                f"index expects {index.vectors.shape[1]}. Rebuild the index with this model."
            )
        logger.info(
            "Embedding finished chunks=%d dimensions=%d",
            vectors.shape[0],
            vectors.shape[1],
        )
        progress.progress(80, text="Persisting index…")
        index.add(new_chunks, vectors)
        index.save()
        st.session_state.indexing_diagnostics["indexed_chunks"] = len(new_chunks)
        st.session_state.indexing_status = (
            f"Indexed {len(new_chunks)} chunks from {len(result.documents)} document(s)."
        )
        logger.info("Index persistence finished chunks=%d", len(new_chunks))
        st.rerun()
    except Exception as exc:
        logging.getLogger(__name__).exception("PDF indexing workflow failed")
        st.session_state.indexing_error = f"Indexing failed: {exc}"
        st.error(st.session_state.indexing_error)
    finally:
        if "progress" in locals():
            progress.empty()

if st.session_state.get("indexing_status"):
    st.success(st.session_state.indexing_status)
    st.session_state.pop("indexing_status", None)
if st.session_state.get("indexing_error"):
    st.error(st.session_state.indexing_error)
if st.session_state.get("indexing_diagnostics"):
    diagnostics = st.session_state.indexing_diagnostics
    st.caption(
        "Last indexing attempt — "
        f"uploaded files: {diagnostics['uploaded_files']} · "
        f"extracted documents: {diagnostics['documents']} · "
        f"text pages: {diagnostics['text_pages']} · "
        f"generated chunks: {diagnostics['chunks']} · "
        f"indexed chunks: {diagnostics['indexed_chunks']}"
    )
if docs:
    for document_id, info in docs.items():
        left, right = st.columns([5, 1])
        left.write(
            f"**{info['name']}** · {len(info['pages'])} pages · {info['chunks']} chunks"
        )
        if right.button("Delete", key=f"delete-{document_id}"):
            index.delete_document(document_id)
            st.rerun()
else:
    st.info("No documents indexed yet.")

st.subheader("Ask your documents")
strategy = st.selectbox(
    "Retrieval strategy", ["Hybrid search", "Dense only", "BM25 only"]
)
top_k = st.slider("Evidence chunks", min_value=1, max_value=20, value=5)
question = st.chat_input("Ask a question grounded in your documents…")
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            key = {
                "Hybrid search": "hybrid",
                "Dense only": "dense",
                "BM25 only": "bm25",
            }[strategy]
            result = make_pipeline().ask(question, strategy=key, top_k=top_k)
            st.write(result["answer"])
            st.caption(
                f"Retrieval: {result['retrieval_latency']:.3f}s · Generation: {result['generation_latency']:.3f}s"
            )
            if result["evidence"]:
                with st.expander(f"Retrieved evidence ({len(result['evidence'])})"):
                    for item in result["evidence"]:
                        st.markdown(
                            f"**{item['document_name']} · Page {item['page_number']}** · score `{item['score']:.4f}`"
                        )
                        st.write(item["text"])
            else:
                st.info("No supporting evidence was found in the indexed documents.")
        except Exception as exc:
            st.error(f"Request failed: {exc}")
