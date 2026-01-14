"""
Query Enhancement Module
Improves retrieval by generating better search queries
"""

from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

class QueryExpander:
    """
    Expands queries by generating related terms and variations
    Helps catch documents that use different terminology
    """
    
    def __init__(self, model_name: str = "google/flan-t5-base"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    def expand_query(self, query: str, num_variations: int = 3) -> List[str]:
        """
        Generate query variations using LLM
        Returns list including original query
        """
        
        prompt = f"""Generate {num_variations} alternative ways to ask this question.
Question: {query}
Alternatives:"""
        
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        
        outputs = self.model.generate(
            **inputs,
            max_length=100,
            num_return_sequences=num_variations,
            temperature=0.7,
            do_sample=True
        )
        
        variations = [self.tokenizer.decode(out, skip_special_tokens=True) for out in outputs]
        
        #Include original
        return [query] + variations
    
    def extract_keywords(self, query: str) -> List[str]:
        """
        Extract key terms from query
        Simple approach - could use NER or keyword extraction models
        """
        #Remove common stopwords
        stopwords = {'what', 'is', 'the', 'how', 'many', 'can', 'i', 'do', 'does', 'when', 'where'}
        
        words = query.lower().split()
        keywords = [w for w in words if w not in stopwords and len(w) > 2]
        
        return keywords


class HyDEGenerator:
    """
    Hypothetical Document Embeddings (HyDE)
    Generate a hypothetical answer, then search for similar documents
    Often works better than searching with the question
    """
    
    def __init__(self, model_name: str = "google/flan-t5-base"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    def generate_hypothetical_document(self, query: str) -> str:
        """
        Generate what a good answer might look like
        Search for documents similar to this
        """
        
        prompt = f"""Write a detailed answer to this question about company policies:
Question: {query}
Answer:"""
        
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        
        outputs = self.model.generate(
            **inputs,
            max_length=200,
            temperature=0.3,  #Lower temp for more focused answer
            do_sample=True
        )
        
        hypothetical_doc = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return hypothetical_doc


class QueryDecomposer:
    """
    Breaks down complex multi-part questions into sub-questions
    Useful for queries that need information from multiple sections
    """
    
    def __init__(self, model_name: str = "google/flan-t5-base"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    def decompose(self, query: str) -> List[str]:
        """
        Break complex query into simpler sub-questions
        Example: "What are the PTO and sick leave policies?" 
                → ["What is the PTO policy?", "What is the sick leave policy?"]
        """
        
        #Check if query looks complex (has "and", multiple question words, etc)
        if not self._is_complex(query):
            return [query]
        
        prompt = f"""Break this complex question into simpler sub-questions:
Question: {query}
Sub-questions:
1."""
        
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        
        outputs = self.model.generate(
            **inputs,
            max_length=150,
            temperature=0.2
        )
        
        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        #Parse numbered list
        sub_questions = [q.strip() for q in result.split('\n') if q.strip()]
        
        #If parsing failed or only got 1 question, return original
        if len(sub_questions) <= 1:
            return [query]
        
        return sub_questions
    
    def _is_complex(self, query: str) -> bool:
        """Heuristic to detect complex queries"""
        indicators = [' and ', ' or ', ' also ', ' as well as ']
        question_words = ['what', 'how', 'when', 'where', 'who']
        
        query_lower = query.lower()
        
        #Has multiple clauses
        has_multiple_clauses = any(ind in query_lower for ind in indicators)
        
        #Has multiple question words
        q_word_count = sum(1 for qw in question_words if qw in query_lower)
        
        return has_multiple_clauses or q_word_count > 1


class EnhancedQueryProcessor:
    """
    Complete query enhancement pipeline
    Combines expansion, HyDE, and decomposition
    """
    
    def __init__(self, model_name: str = "google/flan-t5-base"):
        self.expander = QueryExpander(model_name)
        self.hyde = HyDEGenerator(model_name)
        self.decomposer = QueryDecomposer(model_name)
    
    def process(
        self,
        query: str,
        strategy: str = "expansion"  #"expansion", "hyde", "decompose", or "all"
    ) -> Dict[str, any]:
        """
        Apply selected query enhancement strategy
        Returns enhanced queries and metadata
        """
        
        result = {
            'original_query': query,
            'strategy': strategy,
            'enhanced_queries': []
        }
        
        if strategy == "expansion" or strategy == "all":
            variations = self.expander.expand_query(query)
            result['variations'] = variations
            result['enhanced_queries'].extend(variations)
        
        if strategy == "hyde" or strategy == "all":
            hypothetical = self.hyde.generate_hypothetical_document(query)
            result['hypothetical_doc'] = hypothetical
            result['enhanced_queries'].append(hypothetical)
        
        if strategy == "decompose" or strategy == "all":
            sub_questions = self.decomposer.decompose(query)
            result['sub_questions'] = sub_questions
            result['enhanced_queries'].extend(sub_questions)
        
        #Deduplicate
        result['enhanced_queries'] = list(set(result['enhanced_queries']))
        
        return result
    
    def enhance_for_retrieval(self, query: str) -> str:
        """
        Simple enhancement: combine original query with key terms and one variation
        For direct use in retrieval
        """
        keywords = self.expander.extract_keywords(query)
        variations = self.expander.expand_query(query, num_variations=1)
        
        #Combine
        enhanced = f"{query} {' '.join(keywords)} {variations[0] if variations else ''}"
        
        return enhanced.strip()


def compare_query_strategies(query: str) -> Dict:
    """
    Compare different query enhancement strategies
    For ablation studies
    """
    processor = EnhancedQueryProcessor()
    
    results = {
        'original': query,
        'expansion': processor.process(query, strategy="expansion"),
        'hyde': processor.process(query, strategy="hyde"),
        'decompose': processor.process(query, strategy="decompose"),
        'combined': processor.process(query, strategy="all")
    }
    
    return results
