#!/usr/bin/env python3
"""
Comprehensive model evaluation script for MedGuard
"""

import os
import sys
import json
import time
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Any, Tuple
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
from rouge_score import rouge_scorer
from bert_score import score as bert_score
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from app.core.config import settings
from app.services.verification_service import VerificationService
from app.services.llm_service import LLMService
from app.services.rag_service import RAGService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


class ModelEvaluator:
    """Comprehensive evaluation of MedGuard system"""
    
    def __init__(self):
        self.verification_service = VerificationService()
        self.llm_service = LLMService()
        self.rag_service = RAGService()
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.results = {}
    
    def evaluate_hallucination_detection(self, test_data: List[Dict]) -> Dict[str, Any]:
        """Evaluate hallucination detection performance"""
        logger.info("Evaluating hallucination detection...")
        
        true_positives = 0
        false_positives = 0
        true_negatives = 0
        false_negatives = 0
        
        hallucination_scores = []
        confidence_scores = []
        processing_times = []
        
        for i, sample in enumerate(tqdm(test_data, desc="Hallucination Detection")):
            try:
                # Create query
                from app.models.schemas import ClinicalQuery, LLMResponse, VerificationRequest
                
                query = ClinicalQuery(
                    query=sample.get('question', ''),
                    context=sample.get('context', ''),
                    specialty=sample.get('specialty', 'General')
                )
                
                # Generate response
                start_time = time.time()
                llm_response = self.llm_service.generate_clinical_response(query)
                generation_time = time.time() - start_time
                
                # Verify response
                verification_request = VerificationRequest(
                    query=query,
                    llm_response=llm_response
                )
                
                verification_start = time.time()
                verification_result = self.verification_service.verify_response(verification_request)
                verification_time = time.time() - verification_start
                
                # Collect metrics
                hallucination_prob = verification_result.hallucination_detection.hallucination_probability
                confidence = verification_result.hallucination_detection.overall_confidence
                
                hallucination_scores.append(hallucination_prob)
                confidence_scores.append(confidence)
                processing_times.append(generation_time + verification_result.processing_time)
                
                # For evaluation, we need ground truth
                # This is a placeholder - in practice, you'd have human annotations
                is_hallucination = hallucination_prob > 0.3
                ground_truth_hallucination = sample.get('has_hallucination', False)
                
                # Update confusion matrix
                if is_hallucination and ground_truth_hallucination:
                    true_positives += 1
                elif is_hallucination and not ground_truth_hallucination:
                    false_positives += 1
                elif not is_hallucination and not ground_truth_hallucination:
                    true_negatives += 1
                else:
                    false_negatives += 1
                
            except Exception as e:
                logger.error(f"Error evaluating sample {i}: {e}")
                continue
        
        # Calculate metrics
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (true_positives + true_negatives) / (true_positives + true_negatives + false_positives + false_negatives) if (true_positives + true_negatives + false_positives + false_negatives) > 0 else 0
        
        results = {
            'hallucination_detection': {
                'confusion_matrix': {
                    'true_positives': true_positives,
                    'false_positives': false_positives,
                    'true_negatives': true_negatives,
                    'false_negatives': false_negatives
                },
                'metrics': {
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1_score,
                    'accuracy': accuracy
                },
                'score_statistics': {
                    'avg_hallucination_score': np.mean(hallucination_scores) if hallucination_scores else 0,
                    'avg_confidence_score': np.mean(confidence_scores) if confidence_scores else 0,
                    'hallucination_rate': np.mean([s > 0.3 for s in hallucination_scores]) if hallucination_scores else 0,
                    'avg_processing_time': np.mean(processing_times) if processing_times else 0
                },
                'total_samples': len(test_data),
                'processed_samples': len(hallucination_scores)
            }
        }
        
        logger.info(f"Hallucination detection evaluation: F1={f1_score:.3f}, Precision={precision:.3f}, Recall={recall:.3f}")
        return results
    
    def evaluate_response_quality(self, test_data: List[Dict]) -> Dict[str, Any]:
        """Evaluate response quality using text metrics"""
        logger.info("Evaluating response quality...")
        
        bleu_scores = []
        rouge_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
        bert_scores = []
        
        for i, sample in enumerate(tqdm(test_data, desc="Response Quality")):
            try:
                # Generate response
                from app.models.schemas import ClinicalQuery
                
                query = ClinicalQuery(
                    query=sample.get('question', ''),
                    context=sample.get('context', ''),
                    specialty=sample.get('specialty', 'General')
                )
                
                llm_response = self.llm_service.generate_clinical_response(query)
                generated_text = llm_response.response
                
                # Reference text (ground truth)
                reference_text = sample.get('reference_answer', '')
                
                if not reference_text:
                    continue
                
                # Calculate BLEU score
                reference_tokens = nltk.word_tokenize(reference_text.lower())
                generated_tokens = nltk.word_tokenize(generated_text.lower())
                smoothing = SmoothingFunction().method1
                bleu = sentence_bleu([reference_tokens], generated_tokens, smoothing_function=smoothing)
                bleu_scores.append(bleu)
                
                # Calculate ROUGE scores
                rouge_result = self.rouge_scorer.score(reference_text, generated_text)
                rouge_scores['rouge1'].append(rouge_result['rouge1'].fmeasure)
                rouge_scores['rouge2'].append(rouge_result['rouge2'].fmeasure)
                rouge_scores['rougeL'].append(rouge_result['rougeL'].fmeasure)
                
                # Calculate BERTScore (computationally intensive, so sample)
                if i % 10 == 0:  # Calculate BERTScore for every 10th sample
                    P, R, F1 = bert_score([generated_text], [reference_text], lang='en')
                    bert_scores.append(F1.mean().item())
                
            except Exception as e:
                logger.error(f"Error evaluating quality for sample {i}: {e}")
                continue
        
        results = {
            'response_quality': {
                'bleu_score': {
                    'mean': np.mean(bleu_scores) if bleu_scores else 0,
                    'std': np.std(bleu_scores) if bleu_scores else 0,
                    'count': len(bleu_scores)
                },
                'rouge_scores': {
                    'rouge1': {
                        'mean': np.mean(rouge_scores['rouge1']) if rouge_scores['rouge1'] else 0,
                        'std': np.std(rouge_scores['rouge1']) if rouge_scores['rouge1'] else 0
                    },
                    'rouge2': {
                        'mean': np.mean(rouge_scores['rouge2']) if rouge_scores['rouge2'] else 0,
                        'std': np.std(rouge_scores['rouge2']) if rouge_scores['rouge2'] else 0
                    },
                    'rougeL': {
                        'mean': np.mean(rouge_scores['rougeL']) if rouge_scores['rougeL'] else 0,
                        'std': np.std(rouge_scores['rougeL']) if rouge_scores['rougeL'] else 0
                    }
                },
                'bert_score': {
                    'mean': np.mean(bert_scores) if bert_scores else 0,
                    'std': np.std(bert_scores) if bert_scores else 0,
                    'count': len(bert_scores)
                },
                'total_samples': len(test_data)
            }
        }
        
        logger.info(f"Response quality evaluation: BLEU={results['response_quality']['bleu_score']['mean']:.3f}")
        return results
    
    def evaluate_retrieval_quality(self, test_data: List[Dict]) -> Dict[str, Any]:
        """Evaluate RAG retrieval quality"""
        logger.info("Evaluating retrieval quality...")
        
        retrieval_precisions = []
        retrieval_recalls = []
        retrieval_f1s = []
        retrieval_times = []
        
        for i, sample in enumerate(tqdm(test_data, desc="Retrieval Quality")):
            try:
                query = sample.get('question', '')
                
                # Retrieve documents
                start_time = time.time()
                retrieved_docs = self.rag_service.retrieve_documents(query, top_k=5)
                retrieval_time = time.time() - start_time
                
                retrieval_times.append(retrieval_time)
                
                # Calculate precision/recall (simplified - in practice, you'd have relevance judgments)
                # For now, we'll use similarity scores as a proxy
                if retrieved_docs:
                    similarities = [doc.relevance_score for doc in retrieved_docs]
                    avg_similarity = np.mean(similarities)
                    
                    # Assume documents with similarity > 0.7 are relevant
                    relevant_retrieved = sum(1 for s in similarities if s > 0.7)
                    total_retrieved = len(retrieved_docs)
                    
                    # Assume there are relevant documents in the collection
                    total_relevant = min(5, total_retrieved)  # Placeholder
                    
                    precision = relevant_retrieved / total_retrieved if total_retrieved > 0 else 0
                    recall = relevant_retrieved / total_relevant if total_relevant > 0 else 0
                    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                    
                    retrieval_precisions.append(precision)
                    retrieval_recalls.append(recall)
                    retrieval_f1s.append(f1)
                
            except Exception as e:
                logger.error(f"Error evaluating retrieval for sample {i}: {e}")
                continue
        
        results = {
            'retrieval_quality': {
                'precision': {
                    'mean': np.mean(retrieval_precisions) if retrieval_precisions else 0,
                    'std': np.std(retrieval_precisions) if retrieval_precisions else 0
                },
                'recall': {
                    'mean': np.mean(retrieval_recalls) if retrieval_recalls else 0,
                    'std': np.std(retrieval_recalls) if retrieval_recalls else 0
                },
                'f1_score': {
                    'mean': np.mean(retrieval_f1s) if retrieval_f1s else 0,
                    'std': np.std(retrieval_f1s) if retrieval_f1s else 0
                },
                'avg_retrieval_time': np.mean(retrieval_times) if retrieval_times else 0,
                'total_samples': len(test_data),
                'processed_samples': len(retrieval_precisions)
            }
        }
        
        logger.info(f"Retrieval quality evaluation: F1={results['retrieval_quality']['f1_score']['mean']:.3f}")
        return results
    
    def generate_evaluation_report(self, results: Dict[str, Any], output_dir: Path):
        """Generate comprehensive evaluation report"""
        logger.info("Generating evaluation report...")
        
        # Create summary
        summary = {
            'evaluation_timestamp': time.time(),
            'system_config': {
                'embedding_model': settings.EMBEDDING_MODEL,
                'llm_model': settings.LLM_MODEL,
                'vector_db_type': settings.VECTOR_DB_TYPE,
                'similarity_threshold': settings.SIMILARITY_THRESHOLD
            },
            'overall_performance': {
                'hallucination_detection_f1': results.get('hallucination_detection', {}).get('metrics', {}).get('f1_score', 0),
                'response_quality_bleu': results.get('response_quality', {}).get('bleu_score', {}).get('mean', 0),
                'retrieval_quality_f1': results.get('retrieval_quality', {}).get('f1_score', {}).get('mean', 0)
            }
        }
        
        # Combine all results
        full_report = {
            'summary': summary,
            'detailed_results': results
        }
        
        # Save report
        report_file = output_dir / f"evaluation_report_{int(time.time())}.json"
        with open(report_file, 'w') as f:
            json.dump(full_report, f, indent=2)
        
        # Generate visualizations
        self.generate_visualizations(results, output_dir)
        
        logger.info(f"Evaluation report saved to {report_file}")
        return full_report
    
    def generate_visualizations(self, results: Dict[str, Any], output_dir: Path):
        """Generate evaluation visualizations"""
        logger.info("Generating evaluation visualizations...")
        
        # Set style
        plt.style.use('seaborn-v0_8')
        
        # Hallucination detection metrics
        if 'hallucination_detection' in results:
            hd_results = results['hallucination_detection']
            
            # Confusion matrix heatmap
            cm = np.array([
                [hd_results['confusion_matrix']['true_negatives'], hd_results['confusion_matrix']['false_positives']],
                [hd_results['confusion_matrix']['false_negatives'], hd_results['confusion_matrix']['true_positives']]
            ])
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['No Hallucination', 'Hallucination'],
                       yticklabels=['No Hallucination', 'Hallucination'])
            plt.title('Hallucination Detection Confusion Matrix')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            plt.savefig(output_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            # Performance metrics bar chart
            metrics = hd_results['metrics']
            metric_names = list(metrics.keys())
            metric_values = list(metrics.values())
            
            plt.figure(figsize=(10, 6))
            bars = plt.bar(metric_names, metric_values, color=['skyblue', 'lightgreen', 'orange', 'red'])
            plt.title('Hallucination Detection Performance Metrics')
            plt.ylabel('Score')
            plt.ylim(0, 1)
            
            # Add value labels on bars
            for bar, value in zip(bars, metric_values):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{value:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(output_dir / 'hallucination_metrics.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # Response quality metrics
        if 'response_quality' in results:
            rq_results = results['response_quality']
            
            # Text quality metrics comparison
            metrics_data = {
                'BLEU': rq_results['bleu_score']['mean'],
                'ROUGE-1': rq_results['rouge_scores']['rouge1']['mean'],
                'ROUGE-2': rq_results['rouge_scores']['rouge2']['mean'],
                'ROUGE-L': rq_results['rouge_scores']['rougeL']['mean'],
                'BERTScore': rq_results['bert_score']['mean']
            }
            
            plt.figure(figsize=(12, 6))
            bars = plt.bar(metrics_data.keys(), metrics_data.values(), 
                          color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
            plt.title('Response Quality Metrics')
            plt.ylabel('Score')
            plt.ylim(0, 1)
            
            # Add value labels
            for bar, value in zip(bars, metrics_data.values()):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{value:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(output_dir / 'response_quality_metrics.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # Retrieval quality metrics
        if 'retrieval_quality' in results:
            rq_results = results['retrieval_quality']
            
            metrics_data = {
                'Precision': rq_results['precision']['mean'],
                'Recall': rq_results['recall']['mean'],
                'F1-Score': rq_results['f1_score']['mean']
            }
            
            plt.figure(figsize=(8, 6))
            bars = plt.bar(metrics_data.keys(), metrics_data.values(), 
                          color=['lightblue', 'lightgreen', 'orange'])
            plt.title('RAG Retrieval Quality Metrics')
            plt.ylabel('Score')
            plt.ylim(0, 1)
            
            for bar, value in zip(bars, metrics_data.values()):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{value:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(output_dir / 'retrieval_quality_metrics.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        logger.info(f"Visualizations saved to {output_dir}")
    
    def run_comprehensive_evaluation(self, dataset_path: str, output_dir: str = None):
        """Run comprehensive evaluation on a dataset"""
        logger.info(f"Starting comprehensive evaluation on {dataset_path}")
        
        # Load test data
        with open(dataset_path, 'r') as f:
            test_data = json.load(f)
        
        logger.info(f"Loaded {len(test_data)} test samples")
        
        # Set output directory
        if output_dir is None:
            output_dir = Path(settings.PROCESSED_DATA_DIR) / "evaluation_results"
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Run evaluations
        results = {}
        
        # 1. Hallucination detection
        hd_results = self.evaluate_hallucination_detection(test_data[:100])  # Limit for demo
        results.update(hd_results)
        
        # 2. Response quality (subset with reference answers)
        samples_with_refs = [s for s in test_data if s.get('reference_answer')][:50]
        if samples_with_refs:
            rq_results = self.evaluate_response_quality(samples_with_refs)
            results.update(rq_results)
        
        # 3. Retrieval quality
        ret_results = self.evaluate_retrieval_quality(test_data[:100])
        results.update(ret_results)
        
        # Generate report
        report = self.generate_evaluation_report(results, output_dir)
        
        logger.info("Comprehensive evaluation completed!")
        return report


def main():
    """Main function to run evaluation"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate MedGuard system')
    parser.add_argument('--dataset', type=str, required=True, help='Path to test dataset')
    parser.add_argument('--output', type=str, help='Output directory for results')
    parser.add_argument('--sample-size', type=int, default=100, help='Number of samples to evaluate')
    
    args = parser.parse_args()
    
    evaluator = ModelEvaluator()
    
    try:
        report = evaluator.run_comprehensive_evaluation(args.dataset, args.output)
        
        # Print summary
        print("\n" + "="*50)
        print("EVALUATION SUMMARY")
        print("="*50)
        
        summary = report['summary']['overall_performance']
        print(f"Hallucination Detection F1: {summary['hallucination_detection_f1']:.3f}")
        print(f"Response Quality BLEU: {summary['response_quality_bleu']:.3f}")
        print(f"Retrieval Quality F1: {summary['retrieval_quality_f1']:.3f}")
        
        print("\nEvaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
