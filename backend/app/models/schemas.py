from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum
from datetime import datetime


class VerificationStatus(str, Enum):
    VERIFIED = "verified"
    UNCERTAIN = "uncertain"
    HALLUCINATION = "hallucination"
    NOT_FOUND = "not_found"


class ClaimVerification(BaseModel):
    claim: str
    status: VerificationStatus
    confidence_score: float
    similarity_score: float
    source_documents: List[str]
    explanation: str


class HallucinationDetection(BaseModel):
    overall_confidence: float
    hallucination_probability: float
    verified_claims: List[ClaimVerification]
    uncertain_claims: List[ClaimVerification]
    hallucinated_claims: List[ClaimVerification]
    uncertainty_score: float


class ClinicalQuery(BaseModel):
    query: str = Field(..., description="Clinical question or symptom description")
    context: Optional[str] = Field(None, description="Additional context about the patient")
    specialty: Optional[str] = Field(None, description="Medical specialty if known")


class LLMResponse(BaseModel):
    response: str
    model_used: str
    tokens_used: int
    response_time: float


class VerificationRequest(BaseModel):
    query: ClinicalQuery
    llm_response: LLMResponse


class VerificationResponse(BaseModel):
    original_response: str
    hallucination_detection: HallucinationDetection
    verification_timestamp: datetime
    processing_time: float
    medical_disclaimer: str


class RAGDocument(BaseModel):
    content: str
    source: str
    relevance_score: float
    metadata: Dict[str, Any]


class RAGResponse(BaseModel):
    query: str
    retrieved_documents: List[RAGDocument]
    augmented_response: str
    retrieval_time: float


class EvaluationMetrics(BaseModel):
    precision: float
    recall: float
    f1_score: float
    bleu_score: float
    rouge_score: float
    bert_score: float
    calibration_error: float
    total_samples: int


class DatasetInfo(BaseModel):
    name: str
    size: int
    source: str
    last_updated: datetime
    description: str


class HealthResponse(BaseModel):
    status: str
    version: str
    uptime: float
    vector_db_status: str
    llm_status: str
