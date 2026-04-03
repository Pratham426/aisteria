import openai
from typing import Dict, Any, Optional
import logging
import time
from ..core.config import settings
from ..models.schemas import LLMResponse, ClinicalQuery

logger = logging.getLogger(__name__)


class LLMService:
    """Service for interacting with Large Language Models"""
    
    def __init__(self):
        self.client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
        self.model = settings.LLM_MODEL
        self.max_tokens = settings.MAX_TOKENS
        self.temperature = settings.TEMPERATURE
    
    def generate_clinical_response(self, query: ClinicalQuery) -> LLMResponse:
        """Generate a clinical response for the given query"""
        try:
            start_time = time.time()
            
            # Construct the prompt with medical context and safety guidelines
            prompt = self._construct_medical_prompt(query)
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": self._get_system_prompt()
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            response_time = time.time() - start_time
            
            llm_response = LLMResponse(
                response=response.choices[0].message.content,
                model_used=self.model,
                tokens_used=response.usage.total_tokens,
                response_time=response_time
            )
            
            logger.info(f"Generated clinical response in {response_time:.2f}s")
            return llm_response
            
        except Exception as e:
            logger.error(f"Error generating clinical response: {e}")
            raise
    
    def _construct_medical_prompt(self, query: ClinicalQuery) -> str:
        """Construct a medical prompt with proper context"""
        prompt_parts = [
            "Clinical Question:",
            query.query,
        ]
        
        if query.context:
            prompt_parts.extend([
                "",
                "Patient Context:",
                query.context
            ])
        
        if query.specialty:
            prompt_parts.extend([
                "",
                "Medical Specialty:",
                query.specialty
            ])
        
        prompt_parts.extend([
            "",
            "Please provide a comprehensive medical response addressing this clinical question. Include relevant considerations, potential diagnoses, and recommended next steps."
        ])
        
        return "\n".join(prompt_parts)
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for medical responses"""
        return """You are a medical AI assistant designed to provide helpful medical information. Your responses should:

1. Be accurate, evidence-based, and medically sound
2. Include appropriate disclaimers about not being a substitute for professional medical advice
3. Consider multiple differential diagnoses when appropriate
4. Suggest when patients should seek professional medical care
5. Avoid definitive diagnoses without proper examination
6. Be clear about uncertainty and limitations

Always prioritize patient safety and include appropriate medical disclaimers. Do not provide specific medication dosages or treatment plans without proper medical supervision."""

    def generate_response_with_context(self, query: str, context_documents: list) -> LLMResponse:
        """Generate response using retrieved context documents"""
        try:
            start_time = time.time()
            
            # Construct context-aware prompt
            context_text = "\n\n".join([
                f"Source: {doc.get('source', 'Unknown')}\n{doc.get('content', '')}"
                for doc in context_documents
            ])
            
            prompt = f"""Based on the following medical sources, please answer the clinical question.

Relevant Medical Information:
{context_text}

Clinical Question: {query}

Please provide a comprehensive response based on the given information. If the information is insufficient, clearly state the limitations."""
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": self._get_system_prompt()
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            response_time = time.time() - start_time
            
            return LLMResponse(
                response=response.choices[0].message.content,
                model_used=self.model,
                tokens_used=response.usage.total_tokens,
                response_time=response_time
            )
            
        except Exception as e:
            logger.error(f"Error generating context-aware response: {e}")
            raise
    
    def extract_claims_from_response(self, response_text: str) -> list:
        """Extract individual claims from a response for verification"""
        try:
            prompt = f"""Extract the key medical claims and statements from the following response. 
Break down the response into individual, verifiable claims. Each claim should be a single sentence or short phrase that can be fact-checked.

Response to analyze:
{response_text}

Please provide the claims as a numbered list, one claim per line."""
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a medical fact-checker. Extract clear, individual claims that can be verified against medical sources."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=1000,
                temperature=0.1
            )
            
            # Parse the numbered list of claims
            claims_text = response.choices[0].message.content
            claims = []
            
            for line in claims_text.split('\n'):
                line = line.strip()
                if line and (line[0].isdigit() or line.startswith('-')):
                    # Remove numbering and clean up
                    claim = line.split('.', 1)[-1].strip() if '.' in line else line[1:].strip()
                    if claim:
                        claims.append(claim)
            
            return claims
            
        except Exception as e:
            logger.error(f"Error extracting claims: {e}")
            # Fallback: split by sentences
            import re
            sentences = re.split(r'[.!?]+', response_text)
            return [s.strip() for s in sentences if s.strip()][:10]  # Limit to 10 claims
    
    def check_health_status(self) -> bool:
        """Check if the LLM service is healthy"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=10
            )
            return True
        except Exception as e:
            logger.error(f"LLM service health check failed: {e}")
            return False
