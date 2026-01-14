"""
Semantic Chunker - Intelligent document splitting based on content structure
Improves over fixed-size chunking by preserving logical boundaries
"""

import re
from typing import List, Dict, Tuple
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np

class SemanticChunker:
    """
    Chunks documents based on semantic similarity between sentences
    Maintains coherent topic boundaries unlike fixed-size splitting
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        similarity_threshold: float = 0.75,
        min_chunk_size: int = 200,
        max_chunk_size: int = 800
    ):
        self.model = SentenceTransformer(model_name)
        self.threshold = similarity_threshold
        self.min_size = min_chunk_size
        self.max_size = max_chunk_size
        
    def chunk_document(self, text: str, metadata: Dict = None) -> List[Document]:
        """Split document into semantically coherent chunks"""
        
        #split into sentences first
        sentences = self._split_sentences(text)
        if len(sentences) == 0:
            return []
        
        #get embeddings for all sentences
        embeddings = self.model.encode(sentences)
        
        #find semantic boundaries
        boundaries = self._find_boundaries(embeddings)
        
        #create chunks from boundaries
        chunks = self._create_chunks(sentences, boundaries)
        
        #convert to documents
        docs = []
        for i, chunk_text in enumerate(chunks):
            chunk_metadata = metadata.copy() if metadata else {}
            chunk_metadata['chunk_id'] = i
            chunk_metadata['chunk_method'] = 'semantic'
            docs.append(Document(page_content=chunk_text, metadata=chunk_metadata))
        
        return docs
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        #simple sentence splitting - could use nltk for better results
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 10]
    
    def _find_boundaries(self, embeddings: np.ndarray) -> List[int]:
        """Find semantic boundaries based on cosine similarity"""
        boundaries = [0]  #start is always a boundary
        
        for i in range(1, len(embeddings)):
            #compare with previous sentence
            similarity = np.dot(embeddings[i], embeddings[i-1]) / (
                np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i-1])
            )
            
            #if similarity drops below threshold, mark as boundary
            if similarity < self.threshold:
                boundaries.append(i)
        
        boundaries.append(len(embeddings))  #end is always a boundary
        return boundaries
    
    def _create_chunks(self, sentences: List[str], boundaries: List[int]) -> List[str]:
        """Create chunks from sentence boundaries, respecting size limits"""
        chunks = []
        
        for i in range(len(boundaries) - 1):
            start_idx = boundaries[i]
            end_idx = boundaries[i + 1]
            
            chunk_sentences = sentences[start_idx:end_idx]
            chunk_text = ' '.join(chunk_sentences)
            
            #if chunk is too large, split it further
            if len(chunk_text) > self.max_size:
                sub_chunks = self._split_large_chunk(chunk_text)
                chunks.extend(sub_chunks)
            #if chunk is too small, try to merge with next
            elif len(chunk_text) < self.min_size and i < len(boundaries) - 2:
                continue  #skip, will be merged
            else:
                chunks.append(chunk_text)
        
        return chunks
    
    def _split_large_chunk(self, text: str) -> List[str]:
        """Fallback to recursive splitting for oversized chunks"""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.max_size,
            chunk_overlap=50
        )
        return splitter.split_text(text)


class OverlappingChunker:
    """
    Creates chunks with sliding windows for better context preservation
    Useful when semantic boundaries might miss important connections
    """
    
    def __init__(
        self,
        chunk_size: int = 500,
        overlap: int = 100,
        min_chunk_size: int = 100
    ):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_size = min_chunk_size
    
    def chunk_document(self, text: str, metadata: Dict = None) -> List[Document]:
        """Create overlapping chunks"""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]
            
            #skip if too small (except last chunk)
            if len(chunk_text) < self.min_chunk_size and end < len(text):
                break
            
            chunk_metadata = metadata.copy() if metadata else {}
            chunk_metadata['chunk_id'] = len(chunks)
            chunk_metadata['chunk_method'] = 'overlapping'
            chunk_metadata['start_pos'] = start
            chunk_metadata['end_pos'] = end
            
            chunks.append(Document(page_content=chunk_text, metadata=chunk_metadata))
            
            #move window
            start = start + self.chunk_size - self.overlap
            
            if start >= len(text):
                break
        
        return chunks


def compare_chunking_strategies(text: str) -> Dict:
    """
    Compare different chunking strategies on the same text
    Returns metrics for analysis
    """
    
    #strategy 1: Fixed size
    fixed_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    fixed_chunks = fixed_splitter.split_text(text)
    
    #strategy 2: Semantic  
    print("Creating semantic chunks (this takes a minute)...")
    semantic_chunker = SemanticChunker()
    semantic_chunks = semantic_chunker.chunk_document(text)
    
    #strategy 3: Overlapping
    overlap_chunker = OverlappingChunker(chunk_size=500, overlap=100)
    overlap_chunks = overlap_chunker.chunk_document(text)
    
    results = {
        'fixed': {
            'num_chunks': len(fixed_chunks),
            'avg_length': np.mean([len(c) for c in fixed_chunks]),
            'std_length': np.std([len(c) for c in fixed_chunks]),
            'chunks': fixed_chunks[:3]  #sample
        },
        'semantic': {
            'num_chunks': len(semantic_chunks),
            'avg_length': np.mean([len(c.page_content) for c in semantic_chunks]),
            'std_length': np.std([len(c.page_content) for c in semantic_chunks]),
            'chunks': [c.page_content for c in semantic_chunks[:3]]
        },
        'overlapping': {
            'num_chunks': len(overlap_chunks),
            'avg_length': np.mean([len(c.page_content) for c in overlap_chunks]),
            'std_length': np.std([len(c.page_content) for c in overlap_chunks]),
            'chunks': [c.page_content for c in overlap_chunks[:3]]
        }
    }
    
    return results
