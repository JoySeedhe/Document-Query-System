"""
Hybrid Retrieval System - Combines BM25 and dense retrieval
Uses Reciprocal Rank Fusion (RRF) and optional reranking
Significantly improves over single-method retrieval
"""

from typing import List, Dict, Tuple
from rank_bm25 import BM25Okapi
from langchain.docstore.document import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from sentence_transformers import CrossEncoder
import numpy as np

class BM25Retriever:
    """
    Sparse retrieval using BM25 (keyword matching)
    Good for exact terminology and proper nouns
    """
    
    def __init__(self, documents: List[Document]):
        self.documents = documents
        #tokenize documents for BM25
        self.tokenized_docs = [doc.page_content.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_docs)
    
    def retrieve(self, query: str, k: int = 5) -> List[Tuple[Document, float]]:
        """Retrieve top-k documents using BM25 scoring"""
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        
        #get top-k indices
        top_k_idx = np.argsort(scores)[::-1][:k]
        
        results = []
        for idx in top_k_idx:
            results.append((self.documents[idx], float(scores[idx])))
        
        return results


class DenseRetriever:
    """
    Dense retrieval using sentence embeddings
    Good for semantic similarity and paraphrases
    """
    
    def __init__(
        self,
        documents: List[Document],
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        persist_directory: str = "chroma_db_improved"
    ):
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=persist_directory
        )
    
    def retrieve(self, query: str, k: int = 5) -> List[Tuple[Document, float]]:
        """Retrieve top-k documents using vector similarity"""
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        #convert to (doc, score) format - lower score is better for Chroma
        return [(doc, 1.0 / (1.0 + score)) for doc, score in results]


class HybridRetriever:
    """
    Combines BM25 and dense retrieval using Reciprocal Rank Fusion (RRF)
    Better than either method alone
    """
    
    def __init__(
        self,
        documents: List[Document],
        dense_model: str = "sentence-transformers/all-mpnet-base-v2",
        k_rrf: int = 60  #RRF constant
    ):
        self.bm25_retriever = BM25Retriever(documents)
        self.dense_retriever = DenseRetriever(documents, model_name=dense_model)
        self.k_rrf = k_rrf
        
    def retrieve(self, query: str, k: int = 5) -> List[Tuple[Document, float]]:
        """Retrieve using hybrid fusion"""
        
        #get results from both retrievers
        bm25_results = self.bm25_retriever.retrieve(query, k=k*2)
        dense_results = self.dense_retriever.retrieve(query, k=k*2)
        
        #apply RRF fusion
        fused_results = self._reciprocal_rank_fusion(bm25_results, dense_results, k)
        
        return fused_results
    
    def _reciprocal_rank_fusion(
        self,
        bm25_results: List[Tuple[Document, float]],
        dense_results: List[Tuple[Document, float]],
        k: int
    ) -> List[Tuple[Document, float]]:
        """
        RRF formula: score = sum(1 / (k + rank_i))
        Combines rankings from multiple sources
        """
        
        #create document->rank mappings
        doc_scores = {}
        
        #add BM25 ranks
        for rank, (doc, _) in enumerate(bm25_results):
            doc_id = doc.page_content  #use content as ID
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + 1 / (self.k_rrf + rank + 1)
        
        #add dense ranks
        for rank, (doc, _) in enumerate(dense_results):
            doc_id = doc.page_content
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + 1 / (self.k_rrf + rank + 1)
        
        #sort by fused score
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        
        #get actual documents (from either list)
        doc_map = {doc.page_content: doc for doc, _ in bm25_results + dense_results}
        
        results = []
        for doc_id, score in sorted_docs[:k]:
            if doc_id in doc_map:
                results.append((doc_map[doc_id], score))
        
        return results


class Reranker:
    """
    Cross-encoder reranker for final result ordering
    More accurate than dot-product similarity but slower
    Use on top-k results from retrieval
    """
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5
    ) -> List[Tuple[Document, float]]:
        """Rerank documents using cross-encoder"""
        
        #create query-document pairs
        pairs = [(query, doc.page_content) for doc in documents]
        
        #score all pairs
        scores = self.model.predict(pairs)
        
       #sort by score
        ranked_indices = np.argsort(scores)[::-1]
        
        results = []
        for idx in ranked_indices[:top_k]:
            results.append((documents[idx], float(scores[idx])))
        
        return results


class HybridRetrieverWithReranking:
    """
    Full pipeline: Hybrid retrieval + Cross-encoder reranking
    Best performance but slower
    """
    
    def __init__(
        self,
        documents: List[Document],
        dense_model: str = "sentence-transformers/all-mpnet-base-v2",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        self.hybrid_retriever = HybridRetriever(documents, dense_model=dense_model)
        self.reranker = Reranker(model_name=reranker_model)
    
    def retrieve(self, query: str, k: int = 5, rerank_k: int = 20) -> List[Tuple[Document, float]]:
        """
        Two-stage retrieval:
        1. Hybrid retrieval to get top rerank_k candidates
        2. Rerank to get final top k
        """
        
        #stage 1: Get candidates
        candidates = self.hybrid_retriever.retrieve(query, k=rerank_k)
        candidate_docs = [doc for doc, _ in candidates]
        
        #stage 2: Rerank
        reranked = self.reranker.rerank(query, candidate_docs, top_k=k)
        
        return reranked


def compare_retrieval_methods(
    documents: List[Document],
    query: str,
    k: int = 5
) -> Dict:
    """
    Compare different retrieval methods on same query
    For analysis and ablation studies
    """
    
    #method 1: BM25 only
    bm25 = BM25Retriever(documents)
    bm25_results = bm25.retrieve(query, k=k)
    
    #method 2: Dense only
    dense = DenseRetriever(documents)
    dense_results = dense.retrieve(query, k=k)
    
    #method 3: Hybrid (no reranking)
    hybrid = HybridRetriever(documents)
    hybrid_results = hybrid.retrieve(query, k=k)
    
    #method 4: Hybrid + Reranking
    hybrid_rerank = HybridRetrieverWithReranking(documents)
    hybrid_rerank_results = hybrid_rerank.retrieve(query, k=k)
    
    return {
        'bm25': [(doc.page_content[:100], score) for doc, score in bm25_results],
        'dense': [(doc.page_content[:100], score) for doc, score in dense_results],
        'hybrid': [(doc.page_content[:100], score) for doc, score in hybrid_results],
        'hybrid_rerank': [(doc.page_content[:100], score) for doc, score in hybrid_rerank_results]
    }
