import numpy as np
from typing import List, Dict, Any, Tuple
import logging
from sklearn.metrics.pairwise import cosine_similarity
from ..core.config import settings
from ..models.schemas import ClaimVerification, VerificationStatus, HallucinationDetection
from .embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


class HallucinationDetector:
    """Service for detecting hallucinations in LLM responses"""
    
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.similarity_threshold = settings.SIMILARITY_THRESHOLD
        self.confidence_threshold = settings.CONFIDENCE_THRESHOLD
        self.uncertainty_threshold = settings.UNCERTAINTY_THRESHOLD
    
    def detect_hallucinations(self, 
                            claims: List[str], 
                            retrieved_documents: List[Dict[str, Any]]) -> HallucinationDetection:
        """Detect hallucinations in LLM response claims"""
        try:
            claim_verifications = []
            
            # Verify each claim against retrieved documents
            for claim in claims:
                verification = self._verify_claim(claim, retrieved_documents)
                claim_verifications.append(verification)
            
            # Categorize claims by verification status
            verified_claims = [cv for cv in claim_verifications if cv.status == VerificationStatus.VERIFIED]
            uncertain_claims = [cv for cv in claim_verifications if cv.status == VerificationStatus.UNCERTAIN]
            hallucinated_claims = [cv for cv in claim_verifications if cv.status == VerificationStatus.HALLUCINATION]
            not_found_claims = [cv for cv in claim_verifications if cv.status == VerificationStatus.NOT_FOUND]
            
            # Calculate overall metrics
            overall_confidence = self._calculate_overall_confidence(claim_verifications)
            hallucination_probability = len(hallucinated_claims) / len(claims) if claims else 0
            uncertainty_score = self._calculate_uncertainty_score(claim_verifications)
            
            detection_result = HallucinationDetection(
                overall_confidence=overall_confidence,
                hallucination_probability=hallucination_probability,
                verified_claims=verified_claims,
                uncertain_claims=uncertain_claims,
                hallucinated_claims=hallucinated_claims,
                uncertainty_score=uncertainty_score
            )
            
            logger.info(f"Detected {len(hallucinated_claims)} potential hallucinations out of {len(claims)} claims")
            return detection_result
            
        except Exception as e:
            logger.error(f"Error detecting hallucinations: {e}")
            raise
    
    def _verify_claim(self, claim: str, documents: List[Dict[str, Any]]) -> ClaimVerification:
        """Verify a single claim against retrieved documents"""
        try:
            if not documents:
                return ClaimVerification(
                    claim=claim,
                    status=VerificationStatus.NOT_FOUND,
                    confidence_score=0.0,
                    similarity_score=0.0,
                    source_documents=[],
                    explanation="No supporting documents found for verification"
                )
            
            # Get claim embedding
            claim_embedding = self.embedding_service.embed_single_text(claim)
            
            # Calculate similarities with all documents
            doc_contents = [doc.get("content", "") for doc in documents]
            doc_embeddings = self.embedding_service.embed_texts(doc_contents)
            
            similarities = cosine_similarity(
                claim_embedding.reshape(1, -1),
                doc_embeddings
            )[0]
            
            # Find best matching document
            best_idx = np.argmax(similarities)
            best_similarity = similarities[best_idx]
            best_doc = documents[best_idx]
            
            # Determine verification status
            status, confidence, explanation = self._determine_verification_status(
                claim, best_similarity, best_doc
            )
            
            # Find all supporting documents
            supporting_docs = []
            for i, (doc, sim) in enumerate(zip(documents, similarities)):
                if sim >= self.similarity_threshold:
                    supporting_docs.append(f"{doc.get('source', 'Unknown')} (similarity: {sim:.3f})")
            
            return ClaimVerification(
                claim=claim,
                status=status,
                confidence_score=confidence,
                similarity_score=float(best_similarity),
                source_documents=supporting_docs,
                explanation=explanation
            )
            
        except Exception as e:
            logger.error(f"Error verifying claim '{claim}': {e}")
            return ClaimVerification(
                claim=claim,
                status=VerificationStatus.UNCERTAIN,
                confidence_score=0.0,
                similarity_score=0.0,
                source_documents=[],
                explanation=f"Error during verification: {str(e)}"
            )
    
    def _determine_verification_status(self, 
                                     claim: str, 
                                     similarity: float, 
                                     document: Dict[str, Any]) -> Tuple[VerificationStatus, float, str]:
        """Determine verification status based on similarity and content analysis"""
        if similarity >= 0.9:
            status = VerificationStatus.VERIFIED
            confidence = similarity
            explanation = f"Strong match found with {similarity:.3f} similarity"
        elif similarity >= self.similarity_threshold:
            status = VerificationStatus.VERIFIED
            confidence = similarity
            explanation = f"Good match found with {similarity:.3f} similarity"
        elif similarity >= 0.4:
            status = VerificationStatus.UNCERTAIN
            confidence = similarity
            explanation = f"Partial match found with {similarity:.3f} similarity - requires further verification"
        else:
            status = VerificationStatus.HALLUCINATION
            confidence = 1.0 - similarity
            explanation = f"No significant match found (similarity: {similarity:.3f}) - potential hallucination"
        
        return status, confidence, explanation
    
    def _calculate_overall_confidence(self, verifications: List[ClaimVerification]) -> float:
        """Calculate overall confidence score for the response"""
        if not verifications:
            return 0.0
        
        # Weight by confidence scores, penalize hallucinations
        total_confidence = 0
        total_weight = 0
        
        for verification in verifications:
            if verification.status == VerificationStatus.VERIFIED:
                weight = 1.0
            elif verification.status == VerificationStatus.UNCERTAIN:
                weight = 0.5
            elif verification.status == VerificationStatus.HALLUCINATION:
                weight = 0.1  # Heavy penalty for hallucinations
            else:  # NOT_FOUND
                weight = 0.3
            
            total_confidence += verification.confidence_score * weight
            total_weight += weight
        
        return total_confidence / total_weight if total_weight > 0 else 0.0
    
    def _calculate_uncertainty_score(self, verifications: List[ClaimVerification]) -> float:
        """Calculate uncertainty score based on verification distribution"""
        if not verifications:
            return 1.0  # Maximum uncertainty when no verifications
        
        status_counts = {
            VerificationStatus.VERIFIED: 0,
            VerificationStatus.UNCERTAIN: 0,
            VerificationStatus.HALLUCINATION: 0,
            VerificationStatus.NOT_FOUND: 0
        }
        
        for verification in verifications:
            status_counts[verification.status] += 1
        
        total = len(verifications)
        
        # Higher uncertainty for more uncertain/hallucinated claims
        uncertainty = (
            status_counts[VerificationStatus.UNCERTAIN] * 0.5 +
            status_counts[VerificationStatus.HALLUCINATION] * 0.8 +
            status_counts[VerificationStatus.NOT_FOUND] * 0.6
        ) / total
        
        return uncertainty
    
    def detect_contradictions(self, claims: List[str]) -> List[Dict[str, Any]]:
        """Detect contradictions between claims"""
        contradictions = []
        
        try:
            # Get embeddings for all claims
            claim_embeddings = self.embedding_service.embed_texts(claims)
            
            # Calculate pairwise similarities
            similarities = cosine_similarity(claim_embeddings)
            
            # Find potential contradictions (low similarity between related claims)
            for i in range(len(claims)):
                for j in range(i + 1, len(claims)):
                    similarity = similarities[i][j]
                    
                    # Check if claims are related but contradictory
                    if similarity < 0.3:  # Low similarity might indicate contradiction
                        # Additional semantic analysis could be added here
                        contradictions.append({
                            "claim1": claims[i],
                            "claim2": claims[j],
                            "similarity": float(similarity),
                            "type": "potential_contradiction"
                        })
            
            return contradictions
            
        except Exception as e:
            logger.error(f"Error detecting contradictions: {e}")
            return []
    
    def calculate_semantic_coherence(self, claims: List[str]) -> float:
        """Calculate semantic coherence score for a set of claims"""
        try:
            if len(claims) <= 1:
                return 1.0
            
            # Get embeddings for all claims
            claim_embeddings = self.embedding_service.embed_texts(claims)
            
            # Calculate pairwise similarities
            similarities = cosine_similarity(claim_embeddings)
            
            # Calculate average similarity (excluding diagonal)
            mask = ~np.eye(similarities.shape[0], dtype=bool)
            avg_similarity = similarities[mask].mean()
            
            return float(avg_similarity)
            
        except Exception as e:
            logger.error(f"Error calculating semantic coherence: {e}")
            return 0.0
