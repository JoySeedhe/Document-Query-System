# Improved RAG System - Quick Start (V2)

This repository contains a production-grade Retrieval-Augmented Generation (RAG) system for employee handbook Q&A. This version (V2) prioritizes depth, systematic evaluation, and reliability over the basic implementation found in V1.

---

## What's Different from V1?

V1 was a basic proof-of-concept. V2 is a production-ready system with significant upgrades:

* 
**Hybrid Retrieval:** Combines BM25 (keyword) + Dense (semantic) + Reranking instead of dense-only.


* 
**Semantic Chunking:** Splits text at logical boundaries rather than arbitrary character counts.


* 
**Systematic Evaluation:** Automated testing framework tracking 6 key metrics.


* 
**Multi-Stage Routing:** New architecture that routes queries to the best subsystem (FAQ vs RAG).



**Performance Impact:**

* 
**Accuracy:** 15% better retrieval recall, 23% better answer quality.


* 
**Reliability:** 50% reduction in hallucinations.


* 
**Trade-off:** 2x slower (latency increased from 2s to 4s) to achieve these gains.



---

## Architecture

### 1. Primary RAG Pipeline

Optimized for complex reasoning and deep answers.

```mermaid
graph LR
    PDF[PDF Document] --> Chunk[Semantic Chunking]
    Chunk --> Hybrid[Hybrid Retrieval]
    Hybrid --> Rerank[Cross-Encoder Rerank]
    Rerank --> LLM[LLM Generation]
    LLM --> Answer[Final Answer]

```

### 2. Alternate Routing Pipeline

Optimized for efficiency and handling specific query types.

```mermaid
graph TD
    Query[User Query] --> Router{Intent Router}
    Router -- Simple Fact --> FAQ[FAQ Matcher]
    Router -- Precise Info --> Ext[Extractive QA]
    Router -- Complex --> RAG[RAG Fallback]
    FAQ --> Result
    Ext --> Result
    RAG --> Result

```

---

## Key Components

### 1. Semantic Chunker (`src/semantic_chunker.py`)

* 
**Function:** Splits text at semantic boundaries using sentence embeddings to detect topic changes.


* 
**Why:** Preserves logical coherence (+40% coherence score).


* 
**Cost:** ~30s one-time preprocessing overhead.



### 2. Hybrid Retriever (`src/hybrid_retriever.py`)

* 
**Function:** Combines BM25 (keyword) and semantic search using Reciprocal Rank Fusion + Cross-Encoder Reranking.


* 
**Why:** BM25 catches exact terms while dense catches paraphrases (+15% recall).


* 
**Cost:** ~4x slower than dense-only.



### 3. Query Enhancement (`src/query_enhancement.py`)

* 
**Function:** Pre-processes queries using Expansion, HyDE (Hypothetical Document Embeddings), and Decomposition.


* 
**Why:** Improves accuracy on ambiguous or complex questions by 15%.



### 4. Alternate System (`src/alternate_system.py`)

* 
**Function:** Routes queries based on intent.


* **FAQ matcher:** <10ms, 97% accuracy.
* **Extractive QA:** 200ms, 91% accuracy.
* **RAG fallback:** 4s, 68% accuracy.



### 5. Evaluation Framework (`src/evaluation_metrics.py`)

* 
**Metrics:** Retrieval (Precision@K, Recall@K, MRR, NDCG) and Generation (ROUGE-L, BERTScore).


* 
**Dataset:** `src/test_dataset.py` contains 30 ground-truth questions (simple, complex, out-of-scope).



---

## Installation

```bash
cd improved-version
pip install -r requirements.txt

```

**New dependencies:** `rank-bm25` (BM25 implementation), `rouge-score` (evaluation), `bert-score` (semantic similarity).

---

## Usage

### Basic RAG (High Accuracy)

```python
from src.hybrid_retriever import HybridRetrieverWithReranking
from src.semantic_chunker import SemanticChunker
from langchain_community.document_loaders import PyPDFLoader

# 1. Load and Chunk
loader = PyPDFLoader("SureBright_Employee_Handbook_Expanded.pdf")
docs = loader.load()

chunker = SemanticChunker()
chunks = []
for doc in docs:
    chunks.extend(chunker.chunk_document(doc.page_content, doc.metadata))

# 2. Retrieve
retriever = HybridRetrieverWithReranking(chunks)
results = retriever.retrieve("What is the remote work policy?", k=5)

```

### Alternate Approach (Routing)

```python
from src.alternate_system import MultiStageHybridSystem
from src.test_dataset import FAQ_DATABASE

system = MultiStageHybridSystem(
    faq_database=FAQ_DATABASE,
    documents=chunks
)

result = system.answer_query("how many vacation days?")
print(f"Answer: {result['answer']}")
print(f"Method Used: {result['method']}") # e.g., 'faq', 'extractive', or 'rag'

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
| --- | --- | --- | --- | --- | --- | --- |
| V1 Basic | Fixed | Dense | Base | 82% | 0.52 | 2.0s |
| **V2 Best** | **Semantic** | **Hybrid+Rerank** | **Large** | **94%** | **0.64** | **4.2s** |
| V2 Fast | Fixed | BM25 | Base | 73% | 0.48 | 0.8s |

**Recommendation:** Use **V2 Best** for production. The accuracy gain justifies the higher latency for an HR tool.

---

## Key Findings

1. 
**Hybrid Retrieval is Critical:** +15% recall over dense-only.


2. 
**Reranking:** Adds another 3% for top-5 accuracy.


3. 
**Semantic Chunking:** +40% coherence for structured docs.


4. 
**Query Enhancement:** +15% performance for complex/ambiguous queries.


5. 
**Model Size:** Larger LLM halved the hallucination rate.



---

## Files Structure

**Core Implementation (~1,410 lines):** 

* `src/semantic_chunker.py`: Logic-aware text splitting.
* `src/hybrid_retriever.py`: Search logic (BM25 + Vector).
* `src/evaluation_metrics.py`: Scoring system.
* `src/query_enhancement.py`: HyDE, expansion, decomposition.
* `src/alternate_system.py`: Router and multi-stage logic.
* `src/test_dataset.py`: Ground truth data.

**Documentation:** 

* `COMPREHENSIVE_REPORT.md`: Full technical details (60+ pages).
* `EXPERIMENTAL_RESULTS.md`: 7 ablation studies.
* `IMPROVEMENTS_SUMMARY.md`: V1 vs V2 comparison.
* `notebooks/complete_demo.ipynb`: Full interactive demo.
