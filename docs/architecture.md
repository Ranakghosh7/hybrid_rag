# Architecture

```mermaid
flowchart LR
  PDF[PDF uploads] --> EXT[PyMuPDF page extraction]
  EXT --> CH[Word chunking with page metadata]
  CH --> EMB[Sentence Transformers]
  CH --> META[(JSON metadata)]
  EMB --> VEC[(NumPy vectors)]
  Q[Question] --> DE[Dense cosine search]
  Q --> BM[BM25 search]
  VEC --> DE
  META --> DE
  META --> BM
  DE --> RRF[Reciprocal Rank Fusion]
  BM --> RRF
  RRF --> CTX[Bounded evidence context]
  CTX --> OL[Local Ollama]
  OL --> A[Answer with source references]
```

The Streamlit layer calls `RAGPipeline`; retrieval is independently callable without a generator. Index metadata and vectors live under `data/index`. Uploaded document bytes are processed in memory and are not persisted by default. Page text is not emitted to routine logs.
