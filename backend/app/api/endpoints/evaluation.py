from fastapi import APIRouter, HTTPException, BackgroundTasks
import logging
from typing import Dict, Any, List
from pydantic import BaseModel

from ...models.schemas import EvaluationMetrics, DatasetInfo
from ...services.verification_service import VerificationService
from ...services.llm_service import LLMService

logger = logging.getLogger(__name__)

router = APIRouter()


class EvaluationRequest(BaseModel):
    dataset_name: str
    sample_size: int = 100
    use_rag: bool = False


class EvaluationTask(BaseModel):
    task_id: str
    status: str
    progress: float
    results: Dict[str, Any] = {}


# In-memory storage for evaluation tasks (in production, use Redis or database)
evaluation_tasks: Dict[str, EvaluationTask] = {}


def get_verification_service() -> VerificationService:
    """Get verification service instance"""
    return VerificationService()


def get_llm_service() -> LLMService:
    """Get LLM service instance"""
    from ...main import app
    if not hasattr(app.state, 'llm_service'):
        raise HTTPException(status_code=503, detail="LLM service not initialized")
    return app.state.llm_service


@router.post("/evaluation/run", response_model=Dict[str, Any])
async def run_evaluation(
    request: EvaluationRequest,
    background_tasks: BackgroundTasks,
    verification_service: VerificationService = Depends(get_verification_service)
):
    """Run evaluation on a dataset"""
    try:
        import uuid
        task_id = str(uuid.uuid4())
        
        # Create evaluation task
        task = EvaluationTask(
            task_id=task_id,
            status="pending",
            progress=0.0
        )
        evaluation_tasks[task_id] = task
        
        # Start background evaluation
        background_tasks.add_task(
            run_evaluation_background,
            task_id,
            request.dataset_name,
            request.sample_size,
            request.use_rag
        )
        
        logger.info(f"Started evaluation task {task_id} for dataset {request.dataset_name}")
        
        return {
            "task_id": task_id,
            "status": "started",
            "message": "Evaluation task started successfully"
        }
        
    except Exception as e:
        logger.error(f"Error starting evaluation: {e}")
        raise HTTPException(status_code=500, detail="Failed to start evaluation")


async def run_evaluation_background(
    task_id: str,
    dataset_name: str,
    sample_size: int,
    use_rag: bool
):
    """Background task for running evaluation"""
    try:
        # Update task status
        evaluation_tasks[task_id].status = "running"
        
        # Load dataset
        dataset = load_evaluation_dataset(dataset_name, sample_size)
        evaluation_tasks[task_id].progress = 0.1
        
        # Run evaluation
        results = evaluate_dataset(dataset, use_rag)
        evaluation_tasks[task_id].progress = 0.9
        
        # Update task with results
        evaluation_tasks[task_id].status = "completed"
        evaluation_tasks[task_id].progress = 1.0
        evaluation_tasks[task_id].results = results
        
        logger.info(f"Evaluation task {task_id} completed successfully")
        
    except Exception as e:
        logger.error(f"Evaluation task {task_id} failed: {e}")
        evaluation_tasks[task_id].status = "failed"
        evaluation_tasks[task_id].results = {"error": str(e)}


def load_evaluation_dataset(dataset_name: str, sample_size: int) -> List[Dict]:
    """Load dataset for evaluation"""
    try:
        from pathlib import Path
        import json
        import pandas as pd
        
        processed_data_dir = Path("../../../data/processed")
        
        if dataset_name == "pubmedqa":
            file_path = processed_data_dir / "pubmedqa_processed.json"
        elif dataset_name == "medmcqa":
            file_path = processed_data_dir / "medmcqa_validation_processed.json"
        elif dataset_name == "medquad":
            file_path = processed_data_dir / "medquad_processed.json"
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")
        
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        # Sample the data
        import random
        if len(data) > sample_size:
            data = random.sample(data, sample_size)
        
        logger.info(f"Loaded {len(data)} samples from {dataset_name}")
        return data
        
    except Exception as e:
        logger.error(f"Error loading dataset {dataset_name}: {e}")
        raise


def evaluate_dataset(dataset: List[Dict], use_rag: bool) -> Dict[str, Any]:
    """Evaluate hallucination detection on dataset"""
    try:
        verification_service = VerificationService()
        llm_service = LLMService()
        
        true_positives = 0
        false_positives = 0
        true_negatives = 0
        false_negatives = 0
        
        hallucination_scores = []
        confidence_scores = []
        
        for i, sample in enumerate(dataset):
            try:
                # Create query
                from ...models.schemas import ClinicalQuery, LLMResponse
                query = ClinicalQuery(
                    query=sample.get('question', ''),
                    context=sample.get('context', ''),
                    specialty=sample.get('specialty', 'General')
                )
                
                # Generate response
                llm_response = llm_service.generate_clinical_response(query)
                
                # Verify response
                from ...models.schemas import VerificationRequest
                verification_request = VerificationRequest(
                    query=query,
                    llm_response=llm_response
                )
                
                verification_result = verification_service.verify_response(verification_request)
                
                # Collect metrics
                hallucination_prob = verification_result.hallucination_detection.hallucination_probability
                confidence = verification_result.hallucination_detection.overall_confidence
                
                hallucination_scores.append(hallucination_prob)
                confidence_scores.append(confidence)
                
                # For evaluation, we'd need ground truth labels
                # This is a simplified version - in practice, you'd have human annotations
                is_hallucination = hallucination_prob > 0.3
                
                # Placeholder for ground truth (would come from dataset annotations)
                ground_truth_hallucination = False  # This would be from the dataset
                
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
        
        # Calculate additional metrics
        avg_hallucination_score = sum(hallucination_scores) / len(hallucination_scores) if hallucination_scores else 0
        avg_confidence_score = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
        
        results = {
            "dataset_size": len(dataset),
            "processed_samples": len(hallucination_scores),
            "confusion_matrix": {
                "true_positives": true_positives,
                "false_positives": false_positives,
                "true_negatives": true_negatives,
                "false_negatives": false_negatives
            },
            "metrics": {
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score,
                "accuracy": (true_positives + true_negatives) / (true_positives + true_negatives + false_positives + false_negatives) if (true_positives + true_negatives + false_positives + false_negatives) > 0 else 0
            },
            "score_statistics": {
                "avg_hallucination_score": avg_hallucination_score,
                "avg_confidence_score": avg_confidence_score,
                "hallucination_rate": sum(1 for s in hallucination_scores if s > 0.3) / len(hallucination_scores) if hallucination_scores else 0
            },
            "use_rag": use_rag
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error evaluating dataset: {e}")
        raise


@router.get("/evaluation/task/{task_id}", response_model=EvaluationTask)
async def get_evaluation_task(task_id: str):
    """Get evaluation task status and results"""
    if task_id not in evaluation_tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    
    return evaluation_tasks[task_id]


@router.get("/evaluation/tasks")
async def list_evaluation_tasks():
    """List all evaluation tasks"""
    return {
        "tasks": list(evaluation_tasks.values()),
        "total_tasks": len(evaluation_tasks)
    }


@router.get("/evaluation/datasets")
async def list_available_datasets():
    """List available evaluation datasets"""
    try:
        from pathlib import Path
        import json
        
        processed_data_dir = Path("../../../data/processed")
        
        datasets = []
        
        # Check for processed datasets
        dataset_files = {
            "pubmedqa": "pubmedqa_processed.json",
            "medmcqa": "medmcqa_validation_processed.json",
            "medquad": "medquad_processed.json"
        }
        
        for name, filename in dataset_files.items():
            file_path = processed_data_dir / filename
            if file_path.exists():
                try:
                    with open(file_path, 'r') as f:
                        data = json.load(f)
                    
                    dataset_info = DatasetInfo(
                        name=name,
                        size=len(data),
                        source=f"processed/{filename}",
                        last_updated=file_path.stat().st_mtime,
                        description=f"{name.title()} dataset for medical QA evaluation"
                    )
                    datasets.append(dataset_info.dict())
                except Exception as e:
                    logger.error(f"Error reading dataset {name}: {e}")
        
        return {
            "datasets": datasets,
            "total_count": len(datasets)
        }
        
    except Exception as e:
        logger.error(f"Error listing datasets: {e}")
        raise HTTPException(status_code=500, detail="Failed to list datasets")


@router.get("/evaluation/metrics")
async def get_evaluation_metrics():
    """Get available evaluation metrics descriptions"""
    metrics = {
        "precision": "True positives / (True positives + False positives) - Ability to correctly identify hallucinations",
        "recall": "True positives / (True positives + False negatives) - Ability to find all hallucinations",
        "f1_score": "2 * (Precision * Recall) / (Precision + Recall) - Harmonic mean of precision and recall",
        "accuracy": "(True positives + True negatives) / Total - Overall correctness",
        "bleu_score": "BLEU metric for comparing generated text with reference text",
        "rouge_score": "ROUGE metric for summarization quality",
        "bert_score": "BERT-based semantic similarity score",
        "calibration_error": "Expected calibration error for confidence estimates"
    }
    
    return metrics
