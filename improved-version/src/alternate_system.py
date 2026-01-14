"""
Advanced Alternate Approach: Multi-Stage Hybrid System
Combines intent classification, extractive QA, and rule-based matching
Routes queries through different pipelines based on confidence
"""

from typing import List, Dict, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from transformers import pipeline
import numpy as np

class IntentRouter:
    """
    Routes queries to appropriate subsystem based on intent classification
    """
    
    INTENTS = {
        'simple_fact': 'extractive_qa',      #Simple factual questions → Extractive QA
        'policy_lookup': 'faq_matcher',      #Known policy questions → FAQ
        'complex': 'rag_fallback',           #Complex questions → Full RAG
        'out_of_scope': 'reject'             #Not in handbook
    }
    
    def __init__(self):
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=100)
        self.classifier = MultinomialNB()
        self.trained = False
    
    def train(self, training_data: List[Tuple[str, str]]):
        """Train intent classifier"""
        questions = [q for q, _ in training_data]
        intents = [i for _, i in training_data]
        
        X = self.tfidf.fit_transform(questions)
        self.classifier.fit(X, intents)
        self.trained = True
    
    def route(self, query: str) -> Tuple[str, float]:
        """
        Determine which subsystem should handle this query
        Returns (subsystem_name, confidence)
        """
        if not self.trained:
            return ('rag_fallback', 0.5)
        
        X = self.tfidf.transform([query])
        proba = self.classifier.predict_proba(X)[0]
        
        intent = self.classifier.classes_[np.argmax(proba)]
        confidence = proba.max()
        
        #Map intent to subsystem
        subsystem = self.INTENTS.get(intent, 'rag_fallback')
        
        return (subsystem, confidence)


class FAQMatcher:
    """
    Rule-based matching for common FAQ questions
    Fastest and most accurate for well-defined questions
    """
    
    def __init__(self, faq_database: Dict[str, str]):
        """
        faq_database: {question_pattern: answer}
        """
        self.faqs = faq_database
        self.vectorizer = TfidfVectorizer()
        
        #Vectorize all FAQ questions for similarity matching
        self.faq_questions = list(faq_database.keys())
        self.faq_vectors = self.vectorizer.fit_transform(self.faq_questions)
    
    def match(self, query: str, threshold: float = 0.7) -> Optional[str]:
        """
        Find matching FAQ, return answer if confidence > threshold
        """
        query_vec = self.vectorizer.transform([query])
        
        #Cosine similarity with all FAQs
        similarities = (self.faq_vectors @ query_vec.T).toarray().flatten()
        
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]
        
        if best_score >= threshold:
            matched_question = self.faq_questions[best_idx]
            return self.faqs[matched_question]
        
        return None


class ExtractiveQAModel:
    """
    Extractive QA for simple factual questions
    Faster than generative approaches, good for specific facts
    """
    
    def __init__(self, model_name: str = "deepset/roberta-base-squad2"):
        self.qa_pipeline = pipeline("question-answering", model=model_name)
    
    def answer(self, question: str, context: str) -> Dict:
        """
        Extract answer span from context
        Returns answer with confidence score
        """
        result = self.qa_pipeline(question=question, context=context)
        
        return {
            'answer': result['answer'],
            'score': result['score'],
            'start': result['start'],
            'end': result['end']
        }
    
    def answer_from_candidates(
        self,
        question: str,
        contexts: List[str]
    ) -> Dict:
        """
        Try extracting from multiple context candidates
        Returns best answer
        """
        results = []
        
        for ctx in contexts:
            try:
                result = self.answer(question, ctx)
                results.append(result)
            except:
                continue
        
        if not results:
            return {'answer': None, 'score': 0.0}
        
        #Return highest confidence answer
        best = max(results, key=lambda x: x['score'])
        return best


class AnswerEnsemble:
    """
    Combines predictions from multiple models/methods
    Improves robustness
    """
    
    def __init__(self):
        pass
    
    def vote(self, predictions: List[Dict]) -> Dict:
        """
        Weighted voting based on confidence scores
        predictions: [{'answer': str, 'score': float, 'source': str}]
        """
        if not predictions:
            return {'answer': "I don't have that information.", 'confidence': 0.0}
        
        #Group by answer text (handles slight variations)
        answer_groups = {}
        for pred in predictions:
            answer = pred['answer'].lower().strip()
            if answer not in answer_groups:
                answer_groups[answer] = []
            answer_groups[answer].append(pred)
        
        #Score each group
        group_scores = {}
        for answer, preds in answer_groups.items():
            #Weighted by individual scores
            total_score = sum(p['score'] for p in preds)
            group_scores[answer] = total_score
        
        #Best answer
        best_answer = max(group_scores.items(), key=lambda x: x[1])
        
        #Get original form (not lowercased)
        original_predictions = [p for p in predictions if p['answer'].lower().strip() == best_answer[0]]
        
        return {
            'answer': original_predictions[0]['answer'],
            'confidence': best_answer[1] / len(predictions),  #Normalize
            'num_votes': len(answer_groups[best_answer[0]]),
            'sources': [p.get('source', 'unknown') for p in original_predictions]
        }


class MultiStageHybridSystem:
    """
    Complete alternate approach: Routes queries through different subsystems
    Falls back gracefully when confidence is low
    """
    
    def __init__(
        self,
        faq_database: Dict[str, str],
        documents: List[str],
        rag_fallback_fn: callable = None
    ):
        self.router = IntentRouter()
        self.faq_matcher = FAQMatcher(faq_database)
        self.extractive_qa = ExtractiveQAModel()
        self.ensemble = AnswerEnsemble()
        self.documents = documents
        self.rag_fallback = rag_fallback_fn
    
    def answer_query(self, query: str) -> Dict:
        """
        Main entry point - routes query and returns answer
        """
        #Step 1: Route
        subsystem, confidence = self.router.route(query)
        
        result = {
            'query': query,
            'routed_to': subsystem,
            'routing_confidence': confidence
        }
        
        #Step 2: Try primary method
        if subsystem == 'faq_matcher':
            faq_answer = self.faq_matcher.match(query)
            if faq_answer:
                result['answer'] = faq_answer
                result['method'] = 'faq'
                result['confidence'] = 0.95  #High confidence for FAQ matches
                return result
        
        elif subsystem == 'extractive_qa':
            #Get relevant contexts (would normally retrieve these)
            qa_result = self.extractive_qa.answer_from_candidates(query, self.documents[:5])
            if qa_result['score'] > 0.3:  #Confidence threshold
                result['answer'] = qa_result['answer']
                result['method'] = 'extractive_qa'
                result['confidence'] = qa_result['score']
                return result
        
        #Step 3: Fallback to RAG if available
        if self.rag_fallback:
            rag_answer = self.rag_fallback(query)
            result['answer'] = rag_answer
            result['method'] = 'rag_fallback'
            result['confidence'] = 0.6  #Medium confidence
            return result
        
        #Step 4: No good answer
        result['answer'] = "I couldn't find a confident answer to that question."
        result['method'] = 'reject'
        result['confidence'] = 0.0
        
        return result
    
    def answer_with_ensemble(self, query: str) -> Dict:
        """
        Try multiple methods and ensemble the results
        More robust but slower
        """
        predictions = []
        
        #Try FAQ
        faq_answer = self.faq_matcher.match(query, threshold=0.6)
        if faq_answer:
            predictions.append({
                'answer': faq_answer,
                'score': 0.9,
                'source': 'faq'
            })
        
        #Try extractive QA
        qa_result = self.extractive_qa.answer_from_candidates(query, self.documents[:5])
        if qa_result['answer']:
            predictions.append({
                'answer': qa_result['answer'],
                'score': qa_result['score'],
                'source': 'extractive_qa'
            })
        
        #Try RAG
        if self.rag_fallback:
            rag_answer = self.rag_fallback(query)
            predictions.append({
                'answer': rag_answer,
                'score': 0.7,
                'source': 'rag'
            })
        
        #Ensemble
        final_answer = self.ensemble.vote(predictions)
        
        return {
            'query': query,
            'answer': final_answer['answer'],
            'confidence': final_answer['confidence'],
            'method': 'ensemble',
            'contributing_methods': final_answer['sources']
        }
