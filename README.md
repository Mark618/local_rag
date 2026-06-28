# Local Hybrid RAG Architecture (Decoupled Microservice Engine)

A modular, hardware-aware, local Retrieval-Augmented Generation (RAG) pipeline engineered without high-level framework abstractions (such as LangChain or LangGraph). This repository implements custom text chunking, containerized data ingestion, manual keyword/semantic database hybrid search routing, and an 8-bit quantized local Large Language Model (LLM) inference engine.

---

## 🛠️ Architectural Breakdown & Technical Stack

### Phase 1: Data Ingestion & State Ledger Pipeline
* **Orchestration:** Orchestrated using **Luigi Tasks** to compile and maintain structural parsing loops cleanly.
* **Structural Parsing:** Documents are broken down via **Docling** and sliced into bounded, token-sensitive elements using a custom **HybridChunker** topology.
* **Content De-duplication:** Uses content-based **SHA-256 cryptographic fingerprints** stored inside an isolated SQLite State Manifest database to prevent duplicate indexing and facilitate crash-recovery states.
* **Automated Cleanup:** Successfully committed files auto-purge intermediate markdown/pickle cache states to maintain a minimal local storage footprint.

### Phase 2: Retrieval API
* **Microservice Topology:** Implemented as an independent, scalable **FastAPI Engine** .
* **Dense Semantic Vector Search:** Uses `google/embeddinggemma-300m` via **SentenceTransformers** with asymmetric query-passage adjustments, mapping inputs into an external standalone **ChromaDB Docker Container**.
* **Sparse Keyword Search:** Uses local token-streamed **BM25 (`rank_bm25`)** matrix indices persisted dynamically on a shared host volume path (`bm25_index.pkl`).
* **Reciprocal Rank Fusion (RRF):** Blends disparate ranking matrices (Dense L2/Cosine Distance vs. Sparse BM25 scoring) manually using pure Python math according to the formal inverse rank equation:
  
  $$RRF\_Score(d) = \sum_{m \in M} \frac{1}{60 + r_m(d)}$$

### Phase 3: Hardware-Optimized Inference Client
* **LLM Node:** Standard CLI client consuming **SmolLM-3B-Instruct**.
* **Memory Constrained Scaling:** Uses **BitsAndBytes 8-bit quantization** (`load_in_8bit=True`) to comfortably restrict total hardware requirements under a **VRAM limit (<4.5GB)** on standard local GPUs.
* **Streaming Generation:** Low-latency token generation streamed to standard out via Hugging Face `TextStreamer`.

---

## 📂 System Directory Mapping

```text
├── data_pipeline/
│   ├── pipeline.py          # Watchdog monitoring & Luigi ingestion logic
│
├── retrieval_service/
│   └── retrieval_api.py     # FastAPI Hybrid Search & manual RRF server
│
└── generation_client/
    └── llm_client.py        # Token streamer and quantized LLM generation loop
