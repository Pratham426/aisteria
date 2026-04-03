import time
from typing import List, Dict, Any
import logging
from ..models.schemas import (
    ClinicalQuery, 
    LLMResponse, 
    VerificationRequest, 
    VerificationResponse,
    RAGDocument
)
from .llm_service import LLMService
from .rag_service import RAGService
from .hallucination_detector import HallucinationDetector

logger = logging.getLogger(__name__)


class VerificationService:
    """Main service for verifying LLM responses and detecting hallucinations"""
    
    def __init__(self):
        self.llm_service = LLMService()
        self.rag_service = RAGService()
        self.hallucination_detector = HallucinationDetector()
    
    def verify_response(self, request: VerificationRequest) -> VerificationResponse:
        """Main verification pipeline"""
        try:
            start_time = time.time()
            
            # Step 1: Extract claims from LLM response
            claims = self.llm_service.extract_claims_from_response(request.llm_response.response)
            logger.info(f"Extracted {len(claims)} claims from response")
            
            # Step 2: Retrieve relevant documents for verification
            retrieved_docs = self.rag_service.retrieve_documents(
                request.query.query, 
                top_k=10
            )
            logger.info(f"Retrieved {len(retrieved_docs)} documents for verification")
            
            # Step 3: Detect hallucinations
            hallucination_detection = self.hallucination_detector.detect_hallucinations(
                claims, 
                [doc.dict() for doc in retrieved_docs]
            )
            
            # Step 4: Detect contradictions
            contradictions = self.hallucination_detector.detect_contradictions(claims)
            if contradictions:
                logger.info(f"Detected {len(contradictions)} potential contradictions")
            
            # Step 5: Calculate semantic coherence
            coherence_score = self.hallucination_detector.calculate_semantic_coherence(claims)
            
            processing_time = time.time() - start_time
            
            # Generate medical disclaimer
            disclaimer = self._generate_medical_disclaimer(hallucination_detection)
            
            response = VerificationResponse(
                original_response=request.llm_response.response,
                hallucination_detection=hallucination_detection,
                verification_timestamp=time.time(),
                processing_time=processing_time,
                medical_disclaimer=disclaimer
            )
            
            logger.info(f"Verification completed in {processing_time:.2f}s")
            return response
            
        except Exception as e:
            logger.error(f"Error in verification pipeline: {e}")
            raise
    
    def generate_rag_response(self, query: ClinicalQuery) -> Dict[str, Any]:
        """Generate RAG-enhanced response"""
        try:
            start_time = time.time()
            
            # Retrieve relevant documents
            retrieved_docs = self.rag_service.retrieve_documents(query.query, top_k=5)
            
            # Generate response with context
            llm_response = self.llm_service.generate_response_with_context(
                query.query,
                [doc.dict() for doc in retrieved_docs]
            )
            
            retrieval_time = time.time() - start_time
            
            return {
                "query": query.query,
                "retrieved_documents": [doc.dict() for doc in retrieved_docs],
                "augmented_response": llm_response.response,
                "retrieval_time": retrieval_time,
                "model_used": llm_response.model_used,
                "tokens_used": llm_response.tokens_used
            }
            
        except Exception as e:
            logger.error(f"Error generating RAG response: {e}")
            raise
    
    def _generate_medical_disclaimer(self, hallucination_detection) -> str:
        """Generate appropriate medical disclaimer based on verification results"""
        base_disclaimer = (
            "⚠️ **MEDICAL DISCLAIMER**: This information is for educational purposes only "
            "and is not a substitute for professional medical advice, diagnosis, or treatment. "
            "Always seek the advice of qualified healthcare providers with any questions you may have "
            "regarding a medical condition."
        )
        
        if hallucination_detection.hallucination_probability > 0.3:
            additional_warning = (
                f" ⚠️ **VERIFICATION WARNING**: This response contains {len(hallucination_detection.hallucinated_claims)} "
                "statements that could not be verified against trusted medical sources. "
                "Please consult a healthcare professional for accurate medical information."
            )
            return base_disclaimer + additional_warning
        elif hallucination_detection.uncertainty_score > 0.5:
            caution_note = (
                f" ⚠️ **UNCERTAINTY NOTE**: This response contains {len(hallucination_detection.uncertain_claims)} "
                "statements with limited verification. Please verify critical information with healthcare professionals."
            )
            return base_disclaimer + caution_note
        else:
            confidence_note = (
                f" ✅ **VERIFICATION STATUS**: This response has been verified against medical sources with "
                f"{hallucination_detection.overall_confidence:.2f} confidence. "
                "Still, always consult healthcare professionals for medical decisions."
            )
            return base_disclaimer + confidence_note
    
    def get_verification_statistics(self) -> Dict[str, Any]:
        """Get statistics about the verification system"""
        try:
            doc_count = self.rag_service.get_document_count()
            
            stats = {
                "vector_database": {
                    "type": self.rag_service.vector_db_type,
                    "document_count": doc_count,
                    "status": "healthy" if doc_count > 0 else "empty"
                },
                "llm_service": {
                    "model": self.llm_service.model,
                    "status": "healthy" if self.llm_service.check_health_status() else "unhealthy"
                },
                "verification_thresholds": {
                    "similarity_threshold": self.hallucination_detector.similarity_threshold,
                    "confidence_threshold": self.hallucination_detector.confidence_threshold,
                    "uncertainty_threshold": self.hallucination_detector.uncertainty_threshold
                }
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting verification statistics: {e}")
            return {"error": str(e)}
    
    def batch_verify_claims(self, claims: List[str]) -> List[Dict[str, Any]]:
        """Verify a batch of claims without full response context"""
        try:
            # For each claim, retrieve relevant documents and verify
            results = []
            
            for claim in claims:
                # Retrieve documents for this specific claim
                retrieved_docs = self.rag_service.retrieve_documents(claim, top_k=5)
                
                # Verify the claim
                verification = self.hallucination_detector._verify_claim(
                    claim, 
                    [doc.dict() for doc in retrieved_docs]
                )
                
                results.append(verification.dict())
            
            return results
            
        except Exception as e:
            logger.error(f"Error in batch verification: {e}")
            raise
