"""
Comprehensive Evaluation Metrics for RAG Systems
Includes retrieval metrics, generation metrics, and error analysis
"""

from typing import List, Dict, Tuple, Any
import numpy as np
from rouge_score import rouge_scorer
from bert_score import score as bert_score
from collections import defaultdict

class RetrievalMetrics:
    """
    Metrics for evaluating retrieval quality
    Assumes ground truth relevant documents are known
    """
    
    @staticmethod
    def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
        """
        Precision@K = (relevant docs in top-k) / k
        Measures accuracy of top results
        """
        retrieved_k = retrieved[:k]
        relevant_retrieved = len(set(retrieved_k) & set(relevant))
        return relevant_retrieved / k if k > 0 else 0.0
    
    @staticmethod
    def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
        """
        Recall@K = (relevant docs in top-k) / total relevant
        Measures coverage of relevant docs
        """
        retrieved_k = retrieved[:k]
        relevant_retrieved = len(set(retrieved_k) & set(relevant))
        return relevant_retrieved / len(relevant) if len(relevant) > 0 else 0.0
    
    @staticmethod
    def mean_reciprocal_rank(retrieved: List[str], relevant: List[str]) -> float:
        """
        MRR = 1 / rank of first relevant doc
        Measures how quickly we find relevant info
        """
        for i, doc_id in enumerate(retrieved):
            if doc_id in relevant:
                return 1.0 / (i + 1)
        return 0.0
    
    @staticmethod
    def ndcg_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
        """
        Normalized Discounted Cumulative Gain
        Considers both relevance and position
        """
        dcg = 0.0
        for i, doc_id in enumerate(retrieved[:k]):
            if doc_id in relevant:
                #binary relevance: 1 if relevant, 0 otherwise
                rel = 1.0
                dcg += rel / np.log2(i + 2)  #+2 because log2(1) = 0
        
        #ideal DCG (all relevant docs at top)
        idcg = 0.0
        for i in range(min(len(relevant), k)):
            idcg += 1.0 / np.log2(i + 2)
        
        return dcg / idcg if idcg > 0 else 0.0


class GenerationMetrics:
    """
    Metrics for evaluating generated answers
    Compares generated text with reference answers
    """
    
    def __init__(self):
        self.rouge = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    def rouge_scores(self, prediction: str, reference: str) -> Dict[str, float]:
        """
        ROUGE scores (overlap-based)
        ROUGE-1: unigram overlap
        ROUGE-2: bigram overlap  
        ROUGE-L: longest common subsequence
        """
        scores = self.rouge.score(reference, prediction)
        return {
            'rouge1': scores['rouge1'].fmeasure,
            'rouge2': scores['rouge2'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure
        }
    
    @staticmethod
    def bert_score(predictions: List[str], references: List[str]) -> Dict[str, float]:
        """
        BERTScore (semantic similarity using BERT)
        Better captures paraphrases than ROUGE
        """
        P, R, F1 = bert_score(predictions, references, lang='en', verbose=False)
        return {
            'precision': P.mean().item(),
            'recall': R.mean().item(),
            'f1': F1.mean().item()
        }
    
    @staticmethod
    def exact_match(prediction: str, reference: str) -> float:
        """Binary exact match (mainly for short answers)"""
        return 1.0 if prediction.strip().lower() == reference.strip().lower() else 0.0
    
    @staticmethod
    def contains_answer(prediction: str, reference: str) -> float:
        """Check if reference answer substring is in prediction"""
        return 1.0 if reference.strip().lower() in prediction.strip().lower() else 0.0


class ErrorAnalyzer:
    """
    Categorize and analyze system failures
    Helps identify where improvements are needed
    """
    
    ERROR_CATEGORIES = [
        'retrieval_failure',  #relevant doc not retrieved
        'ranking_failure',    #relevant doc retrieved but not in top-k
        'reasoning_failure',  #good context but wrong answer
        'hallucination',      #answer contains ungrounded info
        'incomplete',         #answer missing key details
        'correct'             #no error
    ]
    
    def __init__(self):
        self.errors = defaultdict(list)
    
    def analyze_case(
        self,
        query: str,
        retrieved_docs: List[str],
        relevant_docs: List[str],
        generated_answer: str,
        reference_answer: str,
        top_k: int = 5
    ) -> str:
        """
        Categorize a single query result
        Returns error category
        """
        
        #check retrieval
        retrieved_ids = [doc for doc in retrieved_docs[:top_k]]
        relevant_set = set(relevant_docs)
        
        if not any(doc in relevant_set for doc in retrieved_ids):
            category = 'retrieval_failure'
        elif not any(doc in relevant_set for doc in retrieved_ids[:3]):
            category = 'ranking_failure'
        else:
            #retrieval was good, check generation
            gen_lower = generated_answer.lower()
            ref_lower = reference_answer.lower()
            
            if ref_lower in gen_lower:
                category = 'correct'
            elif any(word in gen_lower for word in ref_lower.split()):
                category = 'incomplete'
            else:
                #check if answer is hallucinated
                #simple heuristic: if answer is long but doesn't match, likely hallucination
                if len(generated_answer) > 50:
                    category = 'hallucination'
                else:
                    category = 'reasoning_failure'
        
        self.errors[category].append({
            'query': query,
            'retrieved': retrieved_ids[:3],
            'generated': generated_answer,
            'reference': reference_answer
        })
        
        return category
    
    def get_report(self) -> Dict:
        """Generate error analysis report"""
        total = sum(len(cases) for cases in self.errors.values())
        
        report = {
            'total_cases': total,
            'by_category': {}
        }
        
        for category in self.ERROR_CATEGORIES:
            count = len(self.errors[category])
            report['by_category'][category] = {
                'count': count,
                'percentage': (count / total * 100) if total > 0 else 0,
                'examples': self.errors[category][:3]  #top 3 examples
            }
        
        return report


class RAGEvaluator:
    """
    Complete evaluation pipeline for RAG systems
    Combines retrieval and generation metrics
    """
    
    def __init__(self):
        self.retrieval_metrics = RetrievalMetrics()
        self.generation_metrics = GenerationMetrics()
        self.error_analyzer = ErrorAnalyzer()
    
    def evaluate_retrieval(
        self,
        results: List[Dict],
        k: int = 5
    ) -> Dict:
        """
        Evaluate retrieval performance across test set
        results: [{'query', 'retrieved_ids', 'relevant_ids'}]
        """
        metrics = {
            'precision_at_k': [],
            'recall_at_k': [],
            'mrr': [],
            'ndcg_at_k': []
        }
        
        for result in results:
            retrieved = result['retrieved_ids']
            relevant = result['relevant_ids']
            
            metrics['precision_at_k'].append(
                self.retrieval_metrics.precision_at_k(retrieved, relevant, k)
            )
            metrics['recall_at_k'].append(
                self.retrieval_metrics.recall_at_k(retrieved, relevant, k)
            )
            metrics['mrr'].append(
                self.retrieval_metrics.mean_reciprocal_rank(retrieved, relevant)
            )
            metrics['ndcg_at_k'].append(
                self.retrieval_metrics.ndcg_at_k(retrieved, relevant, k)
            )
        
        #aggregate
        return {
            f'{name}_mean': np.mean(values) for name, values in metrics.items()
        }
    
    def evaluate_generation(
        self,
        predictions: List[str],
        references: List[str]
    ) -> Dict:
        """
        Evaluate generation quality across test set
        """
        #ROUGE scores
        rouge_scores = [
            self.generation_metrics.rouge_scores(pred, ref)
            for pred, ref in zip(predictions, references)
        ]
        
        #BERTScore (batch)
        bert_scores = self.generation_metrics.bert_score(predictions, references)
        
        #aggregate ROUGE
        rouge_agg = {
            'rouge1': np.mean([s['rouge1'] for s in rouge_scores]),
            'rouge2': np.mean([s['rouge2'] for s in rouge_scores]),
            'rougeL': np.mean([s['rougeL'] for s in rouge_scores])
        }
        
        return {**rouge_agg, **bert_scores}
    
    def full_evaluation(
        self,
        test_cases: List[Dict]
    ) -> Dict:
        """
        Complete evaluation with error analysis
        test_cases: [{'query', 'retrieved_ids', 'relevant_ids', 
                      'generated_answer', 'reference_answer'}]
        """
        
        #retrieval eval
        retrieval_results = [
            {
                'query': case['query'],
                'retrieved_ids': case['retrieved_ids'],
                'relevant_ids': case['relevant_ids']
            }
            for case in test_cases
        ]
        retrieval_metrics = self.evaluate_retrieval(retrieval_results)
        
        #generation eval
        predictions = [case['generated_answer'] for case in test_cases]
        references = [case['reference_answer'] for case in test_cases]
        generation_metrics = self.evaluate_generation(predictions, references)
        
        #error analysis
        for case in test_cases:
            self.error_analyzer.analyze_case(
                case['query'],
                case['retrieved_ids'],
                case['relevant_ids'],
                case['generated_answer'],
                case['reference_answer']
            )
        
        error_report = self.error_analyzer.get_report()
        
        return {
            'retrieval': retrieval_metrics,
            'generation': generation_metrics,
            'error_analysis': error_report
        }
