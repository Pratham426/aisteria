from fastapi import APIRouter, HTTPException, Depends
import logging
from typing import List, Dict, Any

from ...models.schemas import (
    ClinicalQuery, 
    LLMResponse, 
    VerificationRequest, 
    VerificationResponse,
    ClaimVerification
)
from ...services.verification_service import VerificationService
from ...services.llm_service import LLMService

logger = logging.getLogger(__name__)

router = APIRouter()


def get_verification_service() -> VerificationService:
    """Get verification service instance"""
    return VerificationService()


def get_llm_service() -> LLMService:
    """Get LLM service instance"""
    from ...main import app
    if not hasattr(app.state, 'llm_service'):
        raise HTTPException(status_code=503, detail="LLM service not initialized")
    return app.state.llm_service


@router.post("/verify/response", response_model=VerificationResponse)
async def verify_llm_response(
    request: VerificationRequest,
    verification_service: VerificationService = Depends(get_verification_service)
):
    """Verify an LLM response for hallucinations and accuracy"""
    try:
        logger.info(f"Verifying LLM response for query: {request.query.query[:100]}...")
        
        verification_result = verification_service.verify_response(request)
        
        logger.info(
            f"Verification completed: {verification_result.hallucination_detection.hallucination_probability:.2f} "
            f"hallucination probability, {verification_result.processing_time:.2f}s processing time"
        )
        
        return verification_result
        
    except Exception as e:
        logger.error(f"Error verifying response: {e}")
        raise HTTPException(status_code=500, detail="Failed to verify response")


@router.post("/verify/claims")
async def verify_claims_batch(
    claims: List[str],
    verification_service: VerificationService = Depends(get_verification_service)
):
    """Verify a batch of individual claims"""
    try:
        logger.info(f"Verifying batch of {len(claims)} claims")
        
        results = verification_service.batch_verify_claims(claims)
        
        # Calculate summary statistics
        verified_count = sum(1 for r in results if r["status"] == "verified")
        uncertain_count = sum(1 for r in results if r["status"] == "uncertain")
        hallucination_count = sum(1 for r in results if r["status"] == "hallucination")
        not_found_count = sum(1 for r in results if r["status"] == "not_found")
        
        summary = {
            "total_claims": len(claims),
            "verified_claims": verified_count,
            "uncertain_claims": uncertain_count,
            "hallucinated_claims": hallucination_count,
            "not_found_claims": not_found_count,
            "hallucination_rate": hallucination_count / len(claims) if claims else 0,
            "verification_rate": verified_count / len(claims) if claims else 0
        }
        
        response = {
            "summary": summary,
            "claim_verifications": results
        }
        
        logger.info(f"Batch verification completed: {summary['hallucination_rate']:.2f} hallucination rate")
        return response
        
    except Exception as e:
        logger.error(f"Error verifying claims batch: {e}")
        raise HTTPException(status_code=500, detail="Failed to verify claims")


@router.post("/verify/extract-claims")
async def extract_claims_from_text(
    response_text: str,
    llm_service: LLMService = Depends(get_llm_service)
):
    """Extract individual claims from a response text"""
    try:
        logger.info("Extracting claims from response text")
        
        claims = llm_service.extract_claims_from_response(response_text)
        
        response = {
            "original_text": response_text,
            "extracted_claims": claims,
            "claim_count": len(claims)
        }
        
        logger.info(f"Extracted {len(claims)} claims")
        return response
        
    except Exception as e:
        logger.error(f"Error extracting claims: {e}")
        raise HTTPException(status_code=500, detail="Failed to extract claims")


@router.post("/verify/full-pipeline")
async def full_verification_pipeline(
    query: ClinicalQuery,
    verification_service: VerificationService = Depends(get_verification_service),
    llm_service: LLMService = Depends(get_llm_service)
):
    """Run the full verification pipeline: generate response, then verify it"""
    try:
        logger.info(f"Running full verification pipeline for query: {query.query[:100]}...")
        
        # Step 1: Generate LLM response
        llm_response = llm_service.generate_clinical_response(query)
        
        # Step 2: Create verification request
        verification_request = VerificationRequest(
            query=query,
            llm_response=llm_response
        )
        
        # Step 3: Verify the response
        verification_result = verification_service.verify_response(verification_request)
        
        # Combine results
        full_result = {
            "query": query.query,
            "generated_response": llm_response.dict(),
            "verification_result": verification_result.dict(),
            "pipeline_summary": {
                "total_time": llm_response.response_time + verification_result.processing_time,
                "generation_time": llm_response.response_time,
                "verification_time": verification_result.processing_time,
                "tokens_used": llm_response.tokens_used,
                "hallucination_probability": verification_result.hallucination_detection.hallucination_probability,
                "overall_confidence": verification_result.hallucination_detection.overall_confidence
            }
        }
        
        logger.info(
            f"Full pipeline completed: {full_result['pipeline_summary']['hallucination_probability']:.2f} "
            f"hallucination probability in {full_result['pipeline_summary']['total_time']:.2f}s"
        )
        
        return full_result
        
    except Exception as e:
        logger.error(f"Error in full verification pipeline: {e}")
        raise HTTPException(status_code=500, detail="Failed to run verification pipeline")


@router.get("/verify/stats")
async def get_verification_statistics(
    verification_service: VerificationService = Depends(get_verification_service)
):
    """Get verification system statistics"""
    try:
        stats = verification_service.get_verification_statistics()
        return stats
        
    except Exception as e:
        logger.error(f"Error getting verification statistics: {e}")
        raise HTTPException(status_code=500, detail="Failed to get verification statistics")


@router.get("/verify/thresholds")
async def get_verification_thresholds():
    """Get current verification thresholds"""
    try:
        from ...core.config import settings
        
        thresholds = {
            "similarity_threshold": settings.SIMILARITY_THRESHOLD,
            "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
            "uncertainty_threshold": settings.UNCERTAINTY_THRESHOLD
        }
        
        return thresholds
        
    except Exception as e:
        logger.error(f"Error getting thresholds: {e}")
        raise HTTPException(status_code=500, detail="Failed to get thresholds")
