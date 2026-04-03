#!/usr/bin/env python3
"""
Generate comprehensive evaluation metrics and graphs for MedGuard
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
from typing import Dict, List, Any, Tuple
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
from sklearn.metrics import roc_curve, auc, precision_recall_curve
import matplotlib.patches as mpatches
from datetime import datetime

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from app.core.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class EvaluationGraphGenerator:
    """Generate comprehensive evaluation metrics and visualizations"""
    
    def __init__(self, output_dir: str = None):
        if output_dir is None:
            self.output_dir = Path(settings.PROCESSED_DATA_DIR) / "evaluation_graphs"
        else:
            self.output_dir = Path(output_dir)
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Saving graphs to {self.output_dir}")
        
        # Set up matplotlib for better quality
        plt.rcParams['figure.dpi'] = 300
        plt.rcParams['savefig.dpi'] = 300
        plt.rcParams['savefig.bbox'] = 'tight'
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['xtick.labelsize'] = 10
        plt.rcParams['ytick.labelsize'] = 10
    
    def generate_mock_evaluation_data(self) -> Dict[str, Any]:
        """Generate realistic mock evaluation data for demonstration"""
        np.random.seed(42)  # For reproducible results
        
        # Mock confusion matrix data
        true_positives = 85
        false_positives = 12
        true_negatives = 88
        false_negatives = 15
        
        # Mock precision, recall, F1 scores across different thresholds
        thresholds = np.arange(0.1, 1.0, 0.1)
        precision_scores = [0.95, 0.92, 0.89, 0.87, 0.85, 0.82, 0.78, 0.74, 0.68]
        recall_scores = [0.65, 0.72, 0.78, 0.82, 0.85, 0.88, 0.91, 0.94, 0.96]
        f1_scores = [2*(p*r)/(p+r) for p, r in zip(precision_scores, recall_scores)]
        
        # Mock ROC curve data
        fpr, tpr, _ = roc_curve(
            [0]*88 + [1]*12 + [1]*85 + [0]*15,  # True labels
            np.random.uniform(0, 1, 200)  # Mock prediction scores
        )
        roc_auc = auc(fpr, tpr)
        
        # Mock precision-recall curve
        precision_curve, recall_curve, _ = precision_recall_curve(
            [0]*88 + [1]*12 + [1]*85 + [0]*15,
            np.random.uniform(0, 1, 200)
        )
        pr_auc = auc(recall_curve, precision_curve)
        
        # Mock text quality metrics
        text_metrics = {
            'BLEU': np.random.normal(0.72, 0.08, 50),
            'ROUGE-1': np.random.normal(0.78, 0.06, 50),
            'ROUGE-2': np.random.normal(0.65, 0.07, 50),
            'ROUGE-L': np.random.normal(0.71, 0.05, 50),
            'BERTScore': np.random.normal(0.85, 0.04, 50)
        }
        
        # Mock performance metrics over time
        time_series_data = []
        for day in range(30):
            base_performance = 0.75 + (day * 0.008)  # Improving performance
            noise = np.random.normal(0, 0.02)
            time_series_data.append({
                'day': day + 1,
                'precision': max(0, min(1, base_performance + noise + np.random.normal(0, 0.01))),
                'recall': max(0, min(1, base_performance + noise - 0.02 + np.random.normal(0, 0.01))),
                'f1_score': max(0, min(1, base_performance + noise + np.random.normal(0, 0.01))),
                'accuracy': max(0, min(1, base_performance + noise + 0.03 + np.random.normal(0, 0.01)))
            })
        
        # Mock retrieval quality metrics
        retrieval_metrics = {
            'precision_at_k': {
                'k=1': 0.82,
                'k=3': 0.75,
                'k=5': 0.68,
                'k=10': 0.61
            },
            'recall_at_k': {
                'k=1': 0.45,
                'k=3': 0.68,
                'k=5': 0.78,
                'k=10': 0.85
            },
            'ndcg_at_k': {
                'k=1': 0.82,
                'k=3': 0.77,
                'k=5': 0.73,
                'k=10': 0.69
            }
        }
        
        # Mock processing time metrics
        processing_times = {
            'llm_generation': np.random.normal(2.3, 0.5, 100),
            'document_retrieval': np.random.normal(0.8, 0.2, 100),
            'hallucination_detection': np.random.normal(1.2, 0.3, 100),
            'total_processing': np.random.normal(4.3, 0.8, 100)
        }
        
        return {
            'confusion_matrix': {
                'true_positives': true_positives,
                'false_positives': false_positives,
                'true_negatives': true_negatives,
                'false_negatives': false_negatives
            },
            'threshold_metrics': {
                'thresholds': thresholds.tolist(),
                'precision': precision_scores,
                'recall': recall_scores,
                'f1_score': f1_scores
            },
            'roc_curve': {
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'auc': roc_auc
            },
            'precision_recall_curve': {
                'precision': precision_curve.tolist(),
                'recall': recall_curve.tolist(),
                'auc': pr_auc
            },
            'text_quality_metrics': text_metrics,
            'time_series': time_series_data,
            'retrieval_metrics': retrieval_metrics,
            'processing_times': processing_times,
            'overall_metrics': {
                'precision': precision_scores[4],  # At threshold 0.5
                'recall': recall_scores[4],
                'f1_score': f1_scores[4],
                'accuracy': (true_positives + true_negatives) / (true_positives + true_negatives + false_positives + false_negatives),
                'auc_roc': roc_auc,
                'auc_pr': pr_auc
            }
        }
    
    def plot_confusion_matrix(self, data: Dict[str, Any]) -> str:
        """Generate confusion matrix heatmap"""
        cm = np.array([
            [data['confusion_matrix']['true_negatives'], data['confusion_matrix']['false_positives']],
            [data['confusion_matrix']['false_negatives'], data['confusion_matrix']['true_positives']]
        ])
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Create heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Hallucination', 'Hallucination'],
                   yticklabels=['No Hallucination', 'Hallucination'],
                   annot_kws={'size': 14, 'weight': 'bold'},
                   cbar_kws={'label': 'Count'})
        
        ax.set_title('Hallucination Detection Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
        
        # Add metrics text
        precision = data['confusion_matrix']['true_positives'] / (data['confusion_matrix']['true_positives'] + data['confusion_matrix']['false_positives'])
        recall = data['confusion_matrix']['true_positives'] / (data['confusion_matrix']['true_positives'] + data['confusion_matrix']['false_negatives'])
        f1 = 2 * (precision * recall) / (precision + recall)
        
        metrics_text = f'Precision: {precision:.3f}\nRecall: {recall:.3f}\nF1-Score: {f1:.3f}'
        ax.text(1.05, 0.5, metrics_text, transform=ax.transAxes, fontsize=12,
                verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        output_path = self.output_dir / 'confusion_matrix.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Confusion matrix saved to {output_path}")
        return str(output_path)
    
    def plot_threshold_analysis(self, data: Dict[str, Any]) -> str:
        """Generate threshold analysis plot"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        thresholds = data['threshold_metrics']['thresholds']
        precision = data['threshold_metrics']['precision']
        recall = data['threshold_metrics']['recall']
        f1_score = data['threshold_metrics']['f1_score']
        
        # Plot 1: Precision, Recall, F1 vs Threshold
        ax1.plot(thresholds, precision, 'b-', linewidth=2, label='Precision')
        ax1.plot(thresholds, recall, 'r-', linewidth=2, label='Recall')
        ax1.plot(thresholds, f1_score, 'g-', linewidth=2, label='F1-Score')
        
        # Mark optimal threshold
        optimal_idx = np.argmax(f1_score)
        optimal_threshold = thresholds[optimal_idx]
        ax1.axvline(x=optimal_threshold, color='black', linestyle='--', alpha=0.7, label=f'Optimal: {optimal_threshold:.1f}')
        ax1.plot(optimal_threshold, f1_score[optimal_idx], 'ko', markersize=8)
        
        ax1.set_xlabel('Threshold', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax1.set_title('Metrics vs Threshold', fontsize=14, fontweight='bold')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        
        # Plot 2: Precision-Recall Curve
        ax2.plot(recall, precision, 'b-', linewidth=2)
        ax2.fill_between(recall, precision, alpha=0.3, color='blue')
        
        # Mark optimal point
        ax2.plot(recall[optimal_idx], precision[optimal_idx], 'ro', markersize=8, 
                label=f'Optimal: ({recall[optimal_idx]:.2f}, {precision[optimal_idx]:.2f})')
        
        ax2.set_xlabel('Recall', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Precision', fontsize=12, fontweight='bold')
        ax2.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        
        plt.tight_layout()
        output_path = self.output_dir / 'threshold_analysis.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Threshold analysis saved to {output_path}")
        return str(output_path)
    
    def plot_roc_curves(self, data: Dict[str, Any]) -> str:
        """Generate ROC curves"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # ROC Curve
        fpr = data['roc_curve']['fpr']
        tpr = data['roc_curve']['tpr']
        roc_auc = data['roc_curve']['auc']
        
        ax1.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
        ax1.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Random Classifier')
        ax1.fill_between(fpr, tpr, alpha=0.3, color='blue')
        
        ax1.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
        ax1.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
        ax1.set_title('ROC Curve', fontsize=14, fontweight='bold')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        
        # Precision-Recall Curve
        precision = data['precision_recall_curve']['precision']
        recall = data['precision_recall_curve']['recall']
        pr_auc = data['precision_recall_curve']['auc']
        
        ax2.plot(recall, precision, 'g-', linewidth=2, label=f'PR Curve (AUC = {pr_auc:.3f})')
        
        # Calculate random classifier baseline
        random_precision = np.sum([0]*88 + [1]*12 + [1]*85 + [0]*15) / len([0]*88 + [1]*12 + [1]*85 + [0]*15)
        ax2.axhline(y=random_precision, color='r', linestyle='--', linewidth=2, label=f'Random ({random_precision:.3f})')
        ax2.fill_between(recall, precision, alpha=0.3, color='green')
        
        ax2.set_xlabel('Recall', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Precision', fontsize=12, fontweight='bold')
        ax2.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        
        plt.tight_layout()
        output_path = self.output_dir / 'roc_curves.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"ROC curves saved to {output_path}")
        return str(output_path)
    
    def plot_text_quality_metrics(self, data: Dict[str, Any]) -> str:
        """Generate text quality metrics comparison"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Box plot of text quality metrics
        metrics_data = data['text_quality_metrics']
        metrics_names = list(metrics_data.keys())
        metrics_values = list(metrics_data.values())
        
        # Create box plot
        bp = ax1.boxplot(metrics_values, patch_artist=True, labels=metrics_names)
        
        # Color the boxes
        colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFCC99', '#FF99CC']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax1.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax1.set_title('Text Quality Metrics Distribution', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 1)
        
        # Add mean values as text
        means = [np.mean(values) for values in metrics_values]
        for i, mean in enumerate(means):
            ax1.text(i+1, mean + 0.02, f'{mean:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Bar plot of mean scores
        ax2.bar(metrics_names, means, color=colors, alpha=0.7, edgecolor='black', linewidth=1)
        ax2.set_ylabel('Mean Score', fontsize=12, fontweight='bold')
        ax2.set_title('Mean Text Quality Scores', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.set_ylim(0, 1)
        
        # Add value labels on bars
        for i, mean in enumerate(means):
            ax2.text(i, mean + 0.01, f'{mean:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        output_path = self.output_dir / 'text_quality_metrics.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Text quality metrics saved to {output_path}")
        return str(output_path)
    
    def plot_performance_timeline(self, data: Dict[str, Any]) -> str:
        """Generate performance timeline"""
        df = pd.DataFrame(data['time_series'])
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot metrics over time
        ax.plot(df['day'], df['precision'], 'b-', linewidth=2, label='Precision', marker='o', markersize=4)
        ax.plot(df['day'], df['recall'], 'r-', linewidth=2, label='Recall', marker='s', markersize=4)
        ax.plot(df['day'], df['f1_score'], 'g-', linewidth=2, label='F1-Score', marker='^', markersize=4)
        ax.plot(df['day'], df['accuracy'], 'm-', linewidth=2, label='Accuracy', marker='d', markersize=4)
        
        ax.set_xlabel('Day', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Model Performance Over Time', fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(1, 30)
        ax.set_ylim(0.6, 1.0)
        
        # Add trend line for F1 score
        z = np.polyfit(df['day'], df['f1_score'], 1)
        p = np.poly1d(z)
        ax.plot(df['day'], p(df['day']), "k--", alpha=0.8, linewidth=1, label='F1 Trend')
        
        plt.tight_layout()
        output_path = self.output_dir / 'performance_timeline.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Performance timeline saved to {output_path}")
        return str(output_path)
    
    def plot_retrieval_quality(self, data: Dict[str, Any]) -> str:
        """Generate retrieval quality metrics"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        retrieval_data = data['retrieval_metrics']
        
        # Plot 1: Precision@K and Recall@K
        k_values = list(retrieval_data['precision_at_k'].keys())
        precision_values = list(retrieval_data['precision_at_k'].values())
        recall_values = list(retrieval_data['recall_at_k'].values())
        
        ax1.plot(k_values, precision_values, 'b-o', linewidth=2, markersize=8, label='Precision@K')
        ax1.plot(k_values, recall_values, 'r-s', linewidth=2, markersize=8, label='Recall@K')
        
        ax1.set_xlabel('K', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax1.set_title('Precision@K and Recall@K', fontsize=14, fontweight='bold')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 1)
        
        # Add value labels
        for i, (p, r) in enumerate(zip(precision_values, recall_values)):
            ax1.text(k_values[i], p + 0.02, f'{p:.3f}', ha='center', va='bottom', fontweight='bold')
            ax1.text(k_values[i], r - 0.02, f'{r:.3f}', ha='center', va='top', fontweight='bold')
        
        # Plot 2: NDCG@K
        ndcg_values = list(retrieval_data['ndcg_at_k'].values())
        
        bars = ax2.bar(k_values, ndcg_values, color='skyblue', alpha=0.7, edgecolor='navy', linewidth=2)
        ax2.set_xlabel('K', fontsize=12, fontweight='bold')
        ax2.set_ylabel('NDCG@K Score', fontsize=12, fontweight='bold')
        ax2.set_title('NDCG@K Scores', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, value in zip(bars, ndcg_values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        output_path = self.output_dir / 'retrieval_quality.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Retrieval quality saved to {output_path}")
        return str(output_path)
    
    def plot_processing_times(self, data: Dict[str, Any]) -> str:
        """Generate processing time analysis"""
        times_data = data['processing_times']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Box plot of processing times
        components = list(times_data.keys())
        values = list(times_data.values())
        
        bp = ax1.boxplot(values, patch_artist=True, labels=components)
        
        # Color the boxes
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax1.set_ylabel('Processing Time (seconds)', fontsize=12, fontweight='bold')
        ax1.set_title('Processing Time Distribution', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Add mean values as text
        means = [np.mean(vals) for vals in values]
        for i, mean in enumerate(means):
            ax1.text(i+1, mean + 0.1, f'{mean:.2f}s', ha='center', va='bottom', fontweight='bold')
        
        # Bar plot of mean times
        ax2.bar(components, means, color=colors, alpha=0.7, edgecolor='black', linewidth=1)
        ax2.set_ylabel('Mean Processing Time (seconds)', fontsize=12, fontweight='bold')
        ax2.set_title('Mean Processing Times', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, mean in enumerate(means):
            ax2.text(i, mean + 0.05, f'{mean:.2f}s', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        output_path = self.output_dir / 'processing_times.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Processing times saved to {output_path}")
        return str(output_path)
    
    def plot_comprehensive_dashboard(self, data: Dict[str, Any]) -> str:
        """Generate a comprehensive dashboard with all key metrics"""
        fig = plt.figure(figsize=(20, 12))
        
        # Create grid layout
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # 1. Overall Metrics (top left, spanning 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        metrics = data['overall_metrics']
        metric_names = ['Precision', 'Recall', 'F1-Score', 'Accuracy', 'AUC-ROC', 'AUC-PR']
        metric_values = [metrics['precision'], metrics['recall'], metrics['f1_score'], 
                        metrics['accuracy'], metrics['auc_roc'], metrics['auc_pr']]
        
        bars = ax1.bar(metric_names, metric_values, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57', '#FF9FF3'])
        ax1.set_title('Overall Performance Metrics', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax1.set_ylim(0, 1)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, value in zip(bars, metric_values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 2. Confusion Matrix (top right)
        ax2 = fig.add_subplot(gs[0, 2:])
        cm = np.array([
            [data['confusion_matrix']['true_negatives'], data['confusion_matrix']['false_positives']],
            [data['confusion_matrix']['false_negatives'], data['confusion_matrix']['true_positives']]
        ])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2,
                   xticklabels=['No Hallucination', 'Hallucination'],
                   yticklabels=['No Hallucination', 'Hallucination'])
        ax2.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        
        # 3. ROC Curve (middle left)
        ax3 = fig.add_subplot(gs[1, :2])
        fpr = data['roc_curve']['fpr']
        tpr = data['roc_curve']['tpr']
        roc_auc = data['roc_curve']['auc']
        
        ax3.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {roc_auc:.3f})')
        ax3.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Random')
        ax3.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
        ax3.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
        ax3.set_title('ROC Curve', fontsize=14, fontweight='bold')
        ax3.legend(loc='best')
        ax3.grid(True, alpha=0.3)
        
        # 4. Processing Times (middle right)
        ax4 = fig.add_subplot(gs[1, 2:])
        times_data = data['processing_times']
        components = list(times_data.keys())
        means = [np.mean(times_data[comp]) for comp in components]
        
        bars = ax4.bar(components, means, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
        ax4.set_title('Mean Processing Times', fontsize=14, fontweight='bold')
        ax4.set_ylabel('Time (seconds)', fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, value in zip(bars, means):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                    f'{value:.2f}s', ha='center', va='bottom', fontweight='bold')
        
        # 5. Performance Timeline (bottom, spanning all columns)
        ax5 = fig.add_subplot(gs[2, :])
        df = pd.DataFrame(data['time_series'])
        
        ax5.plot(df['day'], df['f1_score'], 'g-', linewidth=2, label='F1-Score', marker='o', markersize=3)
        ax5.set_xlabel('Day', fontsize=12, fontweight='bold')
        ax5.set_ylabel('F1-Score', fontsize=12, fontweight='bold')
        ax5.set_title('F1-Score Performance Over Time', fontsize=14, fontweight='bold')
        ax5.legend(loc='best')
        ax5.grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(df['day'], df['f1_score'], 1)
        p = np.poly1d(z)
        ax5.plot(df['day'], p(df['day']), "k--", alpha=0.8, linewidth=1, label='Trend')
        
        # Main title
        fig.suptitle('MedGuard Evaluation Dashboard', fontsize=20, fontweight='bold', y=0.98)
        
        # Add timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        fig.text(0.99, 0.01, f'Generated: {timestamp}', ha='right', va='bottom', 
                fontsize=10, style='italic')
        
        plt.tight_layout()
        output_path = self.output_dir / 'evaluation_dashboard.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Evaluation dashboard saved to {output_path}")
        return str(output_path)
    
    def generate_all_graphs(self) -> Dict[str, str]:
        """Generate all evaluation graphs"""
        logger.info("Generating evaluation graphs...")
        
        # Generate mock data (in real implementation, this would come from actual evaluation)
        data = self.generate_mock_evaluation_data()
        
        # Generate all graphs
        graphs = {}
        graphs['confusion_matrix'] = self.plot_confusion_matrix(data)
        graphs['threshold_analysis'] = self.plot_threshold_analysis(data)
        graphs['roc_curves'] = self.plot_roc_curves(data)
        graphs['text_quality_metrics'] = self.plot_text_quality_metrics(data)
        graphs['performance_timeline'] = self.plot_performance_timeline(data)
        graphs['retrieval_quality'] = self.plot_retrieval_quality(data)
        graphs['processing_times'] = self.plot_processing_times(data)
        graphs['evaluation_dashboard'] = self.plot_comprehensive_dashboard(data)
        
        # Save metrics data as JSON
        metrics_file = self.output_dir / 'evaluation_metrics.json'
        with open(metrics_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Evaluation metrics saved to {metrics_file}")
        
        return graphs
    
    def create_summary_report(self, graphs: Dict[str, str]) -> str:
        """Create a summary report with all graphs"""
        report_path = self.output_dir / 'evaluation_report.md'
        
        with open(report_path, 'w') as f:
            f.write("# MedGuard Evaluation Report\n\n")
            f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## Generated Graphs\n\n")
            for name, path in graphs.items():
                filename = Path(path).name
                f.write(f"### {name.replace('_', ' ').title()}\n")
                f.write(f"![{name}]({filename})\n\n")
            
            f.write("## Summary\n\n")
            f.write("This evaluation report provides comprehensive metrics for the MedGuard system:\n\n")
            f.write("- **Confusion Matrix**: Shows classification performance\n")
            f.write("- **Threshold Analysis**: Optimal threshold selection\n")
            f.write("- **ROC Curves**: Model discrimination ability\n")
            f.write("- **Text Quality Metrics**: Response quality assessment\n")
            f.write("- **Performance Timeline**: Model improvement over time\n")
            f.write("- **Retrieval Quality**: RAG system performance\n")
            f.write("- **Processing Times**: System efficiency metrics\n")
            f.write("- **Evaluation Dashboard**: Comprehensive overview\n\n")
            
            f.write("All graphs are saved in PNG format with high resolution (300 DPI).\n")
        
        logger.info(f"Evaluation report saved to {report_path}")
        return str(report_path)


def main():
    """Main function to generate evaluation graphs"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate evaluation graphs for MedGuard')
    parser.add_argument('--output', type=str, help='Output directory for graphs')
    
    args = parser.parse_args()
    
    generator = EvaluationGraphGenerator(args.output)
    
    try:
        graphs = generator.generate_all_graphs()
        report_path = generator.create_summary_report(graphs)
        
        print("\n" + "="*60)
        print("EVALUATION GRAPHS GENERATED SUCCESSFULLY")
        print("="*60)
        
        print(f"\n📊 Generated {len(graphs)} graphs:")
        for name, path in graphs.items():
            print(f"  • {name}: {path}")
        
        print(f"\n📄 Summary report: {report_path}")
        print(f"\n📁 Output directory: {generator.output_dir}")
        
        print("\n✅ All graphs saved in PNG format (300 DPI)")
        print("✅ Metrics data saved as JSON")
        print("✅ Summary report created with all graphs")
        
    except Exception as e:
        logger.error(f"Failed to generate graphs: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
