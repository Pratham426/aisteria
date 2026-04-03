#!/usr/bin/env python3
"""
Simple test server to verify basic functionality on port 8001
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import time
import random

app = FastAPI(title="MedGuard Test Server")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class ClinicalQuery(BaseModel):
    query: str
    context: str = None
    specialty: str = None

class LLMResponse(BaseModel):
    response: str
    model_used: str
    tokens_used: int
    response_time: float

@app.get("/")
async def root():
    return {"message": "MedGuard Test Server is running!"}

@app.get("/api/v1/health")
async def health():
    return {
        "status": "healthy",
        "version": "1.0.0",
        "uptime": 0.0,
        "vector_db_status": "demo",
        "llm_status": "demo"
    }

@app.get("/api/v1/stats")
async def stats():
    return {
        "vector_database": {
            "type": "demo",
            "document_count": 1000,
            "status": "demo"
        },
        "llm_service": {
            "model": "demo-model",
            "status": "demo"
        },
        "verification_thresholds": {
            "similarity_threshold": 0.7,
            "confidence_threshold": 0.6,
            "uncertainty_threshold": 0.5
        }
    }

@app.get("/api/v1/query/specialties")
async def get_specialties():
    return {
        "specialties": [
            "Cardiology", "Pulmonology", "Endocrinology", 
            "Neurology", "Psychiatry", "Pediatrics"
        ],
        "total_count": 6
    }

@app.post("/api/v1/query/clinical")
async def generate_clinical_response(query: ClinicalQuery):
    """Generate a mock clinical response"""
    time.sleep(1)  # Simulate processing time
    
    # Mock responses based on query content
    responses = {
        "hypertension": "Hypertension, or high blood pressure, is a common condition where the force of blood against artery walls is too high. Normal blood pressure is typically less than 120/80 mmHg. Hypertension is defined as having blood pressure consistently 130/80 mmHg or higher. Common symptoms include headaches, shortness of breath, and nosebleeds. Treatment typically involves lifestyle modifications and medications such as ACE inhibitors, beta-blockers, or diuretics.",
        "diabetes": "Type 2 diabetes is a chronic condition that affects the way the body processes blood sugar (glucose). It's characterized by insulin resistance and high blood sugar levels. Common symptoms include increased thirst, frequent urination, unexplained weight loss, and fatigue. Treatment typically includes lifestyle changes, oral medications, and sometimes insulin therapy.",
        "asthma": "Asthma is a respiratory condition characterized by inflammation and narrowing of the airways, causing difficulty in breathing. Common symptoms include wheezing, shortness of breath, chest tightness, and coughing, especially at night or during exercise. Treatment typically includes inhaled corticosteroids to reduce inflammation and bronchodilators to relieve acute symptoms.",
        "default": "This is a comprehensive medical response to your clinical question. Based on current medical guidelines and evidence-based practice, I recommend consulting with a healthcare professional for personalized medical advice. This response is for informational purposes only and should not replace professional medical consultation."
    }
    
    # Select appropriate response
    query_lower = query.query.lower()
    response_text = responses.get("default", responses["default"])
    
    for key in responses:
        if key in query_lower:
            response_text = responses[key]
            break
    
    return LLMResponse(
        response=response_text,
        model_used="demo-gpt-3.5-turbo",
        tokens_used=random.randint(100, 200),
        response_time=1.0
    )

@app.post("/api/v1/query/rag")
async def generate_rag_response(query: ClinicalQuery):
    """Generate a mock RAG-enhanced response"""
    time.sleep(1.5)  # Simulate processing time
    
    # Mock retrieved documents
    retrieved_docs = [
        {
            "content": "Hypertension is a condition where blood pressure is consistently elevated. Normal blood pressure is less than 120/80 mmHg.",
            "source": "Medical Guidelines",
            "relevance_score": 0.92,
            "metadata": {"specialty": "Cardiology"}
        },
        {
            "content": "Common symptoms of hypertension include headaches, dizziness, and vision problems.",
            "source": "Clinical Practice Guidelines",
            "relevance_score": 0.87,
            "metadata": {"specialty": "Cardiology"}
        }
    ]
    
    # Generate response based on query
    query_lower = query.query.lower()
    if "hypertension" in query_lower:
        response_text = "Based on medical sources, hypertension is defined as blood pressure consistently above 130/80 mmHg. The retrieved documents indicate that normal blood pressure is less than 120/80 mmHg. Common symptoms include headaches, dizziness, and vision problems. Management typically involves lifestyle modifications and antihypertensive medications."
    else:
        response_text = "Based on the retrieved medical documents, this is a comprehensive response to your clinical question. The information is sourced from current medical guidelines and clinical practice recommendations."
    
    return {
        "query": query.query,
        "retrieved_documents": retrieved_docs,
        "augmented_response": response_text,
        "model_used": "demo-gpt-3.5-turbo",
        "tokens_used": random.randint(150, 250),
        "response_time": 1.5,
        "retrieval_count": len(retrieved_docs)
    }

@app.post("/api/v1/verify/extract-claims")
async def extract_claims(request: dict):
    """Extract claims from response text"""
    response_text = request.get("response_text", "")
    
    # Mock claim extraction
    claims = [
        "Hypertension is defined as blood pressure above 130/80 mmHg",
        "Normal blood pressure is less than 120/80 mmHg",
        "Common symptoms include headaches and dizziness",
        "Treatment involves lifestyle modifications"
    ]
    
    return {
        "original_text": response_text,
        "extracted_claims": claims,
        "claim_count": len(claims)
    }

@app.post("/api/v1/verify/claims")
async def verify_claims_batch(request: dict):
    """Verify a batch of claims"""
    claims = request.get("claims", [])
    
    # Mock verification results
    verified_claims = []
    for claim in claims:
        verified_claims.append({
            "claim": claim,
            "status": random.choice(["verified", "uncertain", "hallucination"]),
            "confidence_score": random.uniform(0.6, 0.95),
            "similarity_score": random.uniform(0.5, 0.9),
            "source_documents": [f"Medical Source {i}" for i in range(1, random.randint(1, 3))],
            "explanation": "This claim has been verified against medical literature."
        })
    
    # Calculate summary
    verified_count = sum(1 for c in verified_claims if c["status"] == "verified")
    hallucination_count = sum(1 for c in verified_claims if c["status"] == "hallucination")
    
    return {
        "summary": {
            "total_claims": len(claims),
            "verified_claims": verified_count,
            "uncertain_claims": len(claims) - verified_count - hallucination_count,
            "hallucinated_claims": hallucination_count,
            "not_found_claims": 0,
            "hallucination_rate": hallucination_count / len(claims) if claims else 0,
            "verification_rate": verified_count / len(claims) if claims else 0
        },
        "claim_verifications": verified_claims
    }

@app.get("/api/v1/verify/stats")
async def get_verification_stats():
    """Get verification statistics"""
    return {
        "vector_database": {
            "type": "demo",
            "document_count": 1000,
            "status": "demo"
        },
        "llm_service": {
            "model": "demo-gpt-3.5-turbo",
            "status": "demo"
        },
        "verification_thresholds": {
            "similarity_threshold": 0.7,
            "confidence_threshold": 0.6,
            "uncertainty_threshold": 0.5
        }
    }

if __name__ == "__main__":
    print("🚀 Starting MedGuard Test Server...")
    print("📱 Server will be available at: http://localhost:8001")
    print("📚 API Docs: http://localhost:8001/docs")
    
    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="info")
