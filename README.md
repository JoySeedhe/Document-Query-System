# Improved RAG System — Quick Start (V2)

This repository contains a production-grade Retrieval-Augmented Generation (RAG) system for employee handbook Q&A, powered by **Pinecone's serverless vector database**. This version (V2) prioritizes depth, systematic evaluation, and reliability over the basic implementation found in V1.

---

## What's Different from V1?

V1 was a basic proof-of-concept using a self-managed vector store with dense-only search. V2 is a production-ready system with significant upgrades:

- **Native Hybrid Search (Pinecone):** Dense embeddings and sparse BM25 vectors are indexed and queried together in a single Pinecone index — no external fusion logic, no separate BM25 store. Cross-encoder reranking applied post-retrieval.
- **Semantic Chunking:** Splits text at logical boundaries rather than arbitrary character counts.
- **Systematic Evaluation:** Automated testing framework tracking 6 key metrics.
- **Multi-Stage Routing:** New architecture that routes queries to the best subsystem (FAQ vs RAG), with Pinecone metadata filters enabling fast, targeted retrieval per document segment.

**Performance Impact:**

- **Accuracy:** 15% better retrieval recall, 23% better answer quality.
- **Reliability:** 50% reduction in hallucinations.
- **Trade-off:** 2× slower (latency increased from 2s to 4s) to achieve these gains.

---

## Architecture

### 1. Primary RAG Pipeline

Optimized for complex reasoning and deep answers. Pinecone serves as the unified retrieval layer, handling both dense and sparse vectors natively.

```mermaid
graph LR
    PDF[PDF Document] --> Chunk[Semantic Chunking]
    Chunk --> Embed[Generate Dense + Sparse Vectors]
    Embed --> Pinecone[Pinecone Serverless Index]
    Pinecone --> Hybrid[Native Hybrid Search]
    Hybrid --> Rerank[Cross-Encoder Rerank]
    Rerank --> LLM[LLM Generation]
    LLM --> Answer[Final Answer]
```

### 2. Alternate Routing Pipeline

Optimized for efficiency and handling specific query types. Metadata filters in Pinecone enable instant routing to relevant document segments.

```mermaid
graph TD
    Query[User Query] --> Router{Intent Router}
    Router -- Simple Fact --> FAQ[FAQ Matcher]
    Router -- Precise Info --> Ext[Extractive QA]
    Router -- Complex --> RAG[RAG Fallback via Pinecone]
    FAQ --> Result
    Ext --> Result
    RAG --> Result
```

---

## Key Components

### 1. Semantic Chunker (`src/semantic_chunker.py`)

- **Function:** Splits text at semantic boundaries using sentence embeddings to detect topic changes.
- **Why:** Preserves logical coherence (+40% coherence score). Each chunk is stored in Pinecone with metadata (section title, page number, chunk ID) for filtered retrieval.
- **Cost:** ~30s one-time preprocessing overhead.

### 2. Pinecone Hybrid Retriever (`src/pinecone_hybrid_retriever.py`)

- **Function:** Upserts dense embeddings (all-MiniLM-L6-v2) and sparse BM25 vectors into a single Pinecone index. At query time, Pinecone's native hybrid search fuses both vector types — no external Reciprocal Rank Fusion needed. Cross-encoder reranking applied to top-*k* candidates.
- **Why:** BM25 catches exact terms while dense catches paraphrases (+15% recall). Pinecone's serverless infrastructure eliminates index management overhead and scales automatically.
- **Cost:** ~4× slower than dense-only, but Pinecone's native hybrid fusion adds negligible latency compared to manual fusion approaches.

### 3. Query Enhancement (`src/query_enhancement.py`)

- **Function:** Pre-processes queries using Expansion, HyDE (Hypothetical Document Embeddings), and Decomposition.
- **Why:** Improves accuracy on ambiguous or complex questions by 15%.

### 4. Alternate System (`src/alternate_system.py`)

- **Function:** Routes queries based on intent. Pinecone metadata filters (e.g., `section: "benefits"`, `page_range: [12,18]`) enable sub-100ms targeted lookups for FAQ and extractive paths.
- **FAQ matcher:** <10ms, 97% accuracy.
- **Extractive QA:** 200ms, 91% accuracy.
- **RAG fallback (Pinecone hybrid):** 4s, 68% accuracy.

### 5. Evaluation Framework (`src/evaluation_metrics.py`)

- **Metrics:** Retrieval (Precision@K, Recall@K, MRR, NDCG) and Generation (ROUGE-L, BERTScore).
- **Dataset:** `src/test_dataset.py` contains 30 ground-truth questions (simple, complex, out-of-scope).

---

## Installation

```bash
cd improved-version
pip install -r requirements.txt
```

**New dependencies:** `pinecone-client` (serverless vector DB), `rank-bm25` (sparse vector generation), `rouge-score` (evaluation), `bert-score` (semantic similarity), `sentence-transformers` (dense embeddings).

---

## Usage

### Prerequisites: Pinecone Setup

```python
import os
from pinecone import Pinecone

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Create a serverless index with hybrid search support
pc.create_index(
    name="employee-handbook",
    dimension=384,  # all-MiniLM-L6-v2
    metric="dotproduct",
    spec={"serverless": {"cloud": "aws", "region": "us-east-1"}},
)
```

### Basic RAG (High Accuracy)

```python
from src.pinecone_hybrid_retriever import PineconeHybridRetriever
from src.semantic_chunker import SemanticChunker
from langchain_community.document_loaders import PyPDFLoader

# 1. Load and Chunk
loader = PyPDFLoader("SureBright_Employee_Handbook_Expanded.pdf")
docs = loader.load()

chunker = SemanticChunker()
chunks = []
for doc in docs:
    chunks.extend(chunker.chunk_document(doc.page_content, doc.metadata))

# 2. Index into Pinecone with dense + sparse vectors
retriever = PineconeHybridRetriever(
    index_name="employee-handbook",
    dense_model="all-MiniLM-L6-v2",
)
retriever.index_documents(chunks)  # Upserts both vector types in one call

# 3. Query with native hybrid search
results = retriever.retrieve(
    query="What is the remote work policy?",
    top_k=5,
    hybrid=True,                     # Pinecone fuses dense + sparse natively
    metadata_filter={"section": "policies"}  # Optional: scope to a section
)
```

### Alternate Approach (Routing)

```python
from src.alternate_system import MultiStageHybridSystem
from src.test_dataset import FAQ_DATABASE

system = MultiStageHybridSystem(
    faq_database=FAQ_DATABASE,
    pinecone_index="employee-handbook",
)

result = system.answer_query("how many vacation days?")
print(f"Answer: {result['answer']}")
print(f"Method Used: {result['method']}")   # e.g., 'faq', 'extractive', or 'rag'
print(f"Source Chunk: {result['metadata']['section']}")  # Pinecone metadata
```

### Run Evaluation

```python
from src.evaluation_metrics import RAGEvaluator
from src.test_dataset import TEST_DATASET

evaluator = RAGEvaluator()
results = evaluator.full_evaluation(test_cases)

print(f"Recall@5: {results['retrieval']['recall_at_k_mean']}")
print(f"ROUGE-L: {results['generation']['rougeL']}")
```

---

## Results Summary

Comparison on the 30-question test set:

| Config | Chunking | Retrieval | LLM | Recall@5 | ROUGE-L | Latency |
|---|---|---|---|---|---|---|
| V1 Basic | Fixed | Dense-only (self-managed) | Base | 82% | 0.52 | 2.0s |
| **V2 Best** | **Semantic** | **Pinecone Hybrid + Rerank** | **Large** | **94%** | **0.64** | **4.2s** |
| V2 Fast | Fixed | BM25-only (Pinecone sparse) | Base | 73% | 0.48 | 0.8s |

**Recommendation:** Use **V2 Best** for production. Pinecone's serverless architecture handles scaling automatically — no index sharding, no pod sizing. The accuracy gain justifies the higher latency for an HR tool.

---

## Key Findings

1. **Pinecone Native Hybrid Search is Critical:** +15% recall over dense-only, with zero additional fusion code compared to manually merging BM25 and vector results.
2. **Reranking:** Adds another 3% for top-5 accuracy. Pinecone returns candidates; cross-encoder re-ranks them.
3. **Semantic Chunking:** +40% coherence for structured docs. Pinecone metadata (section, page) enables filtered lookups without a separate metadata store.
4. **Query Enhancement:** +15% performance for complex/ambiguous queries.
5. **Model Size:** Larger LLM halved the hallucination rate.
6. **Serverless Advantage:** Pinecone eliminated ~200 lines of index management code (no manual sharding, no connection pooling, no backup scripts) present in the V1 self-managed setup.

---

## Files Structure

**Core Implementation (~1,410 lines):**

- `src/semantic_chunker.py`: Logic-aware text splitting.
- `src/pinecone_hybrid_retriever.py`: Pinecone-native dense + sparse vector indexing and hybrid search.
- `src/evaluation_metrics.py`: Scoring system.
- `src/query_enhancement.py`: HyDE, expansion, decomposition.
- `src/alternate_system.py`: Router and multi-stage logic with Pinecone metadata filtering.
- `src/test_dataset.py`: Ground truth data.

**Documentation:**

- `COMPREHENSIVE_REPORT.md`: Full technical details (60+ pages).
- `EXPERIMENTAL_RESULTS.md`: 7 ablation studies, including Pinecone hybrid vs. manual fusion benchmarks.
- `IMPROVEMENTS_SUMMARY.md`: V1 (self-managed dense-only) vs. V2 (Pinecone hybrid) comparison.
- `notebooks/complete_demo.ipynb`: Full interactive demo with Pinecone setup walkthrough.
