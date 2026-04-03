from fastapi import APIRouter, HTTPException, Depends
import logging
from typing import Dict, Any

from ...models.schemas import ClinicalQuery, LLMResponse, RAGResponse
from ...services.llm_service import LLMService
from ...services.rag_service import RAGService

logger = logging.getLogger(__name__)

router = APIRouter()


def get_llm_service() -> LLMService:
    """Get LLM service instance"""
    from ...main import app
    if not hasattr(app.state, 'llm_service'):
        raise HTTPException(status_code=503, detail="LLM service not initialized")
    return app.state.llm_service


def get_rag_service() -> RAGService:
    """Get RAG service instance"""
    from ...main import app
    if not hasattr(app.state, 'rag_service'):
        raise HTTPException(status_code=503, detail="RAG service not initialized")
    return app.state.rag_service


@router.post("/query/clinical", response_model=LLMResponse)
async def generate_clinical_response(
    query: ClinicalQuery,
    llm_service: LLMService = Depends(get_llm_service)
):
    """Generate a clinical response for the given query"""
    try:
        logger.info(f"Generating clinical response for query: {query.query[:100]}...")
        
        response = llm_service.generate_clinical_response(query)
        
        logger.info(f"Generated response in {response.response_time:.2f}s using {response.tokens_used} tokens")
        return response
        
    except Exception as e:
        logger.error(f"Error generating clinical response: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate clinical response")


@router.post("/query/rag", response_model=Dict[str, Any])
async def generate_rag_response(
    query: ClinicalQuery,
    rag_service: RAGService = Depends(get_rag_service),
    llm_service: LLMService = Depends(get_llm_service)
):
    """Generate a RAG-enhanced response with document retrieval"""
    try:
        logger.info(f"Generating RAG response for query: {query.query[:100]}...")
        
        # Retrieve relevant documents
        retrieved_docs = rag_service.retrieve_documents(query.query, top_k=5)
        
        # Generate response with context
        llm_response = llm_service.generate_response_with_context(
            query.query,
            [doc.dict() for doc in retrieved_docs]
        )
        
        response = {
            "query": query.query,
            "retrieved_documents": [doc.dict() for doc in retrieved_docs],
            "augmented_response": llm_response.response,
            "model_used": llm_response.model_used,
            "tokens_used": llm_response.tokens_used,
            "response_time": llm_response.response_time,
            "retrieval_count": len(retrieved_docs)
        }
        
        logger.info(f"Generated RAG response with {len(retrieved_docs)} documents")
        return response
        
    except Exception as e:
        logger.error(f"Error generating RAG response: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate RAG response")


@router.post("/query/retrieve")
async def retrieve_documents(
    query: str,
    top_k: int = 5,
    rag_service: RAGService = Depends(get_rag_service)
):
    """Retrieve relevant documents for a query without generating a response"""
    try:
        logger.info(f"Retrieving documents for query: {query[:100]}...")
        
        documents = rag_service.retrieve_documents(query, top_k=top_k)
        
        response = {
            "query": query,
            "documents": [doc.dict() for doc in documents],
            "retrieval_count": len(documents)
        }
        
        logger.info(f"Retrieved {len(documents)} documents")
        return response
        
    except Exception as e:
        logger.error(f"Error retrieving documents: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve documents")


@router.get("/query/specialties")
async def get_available_specialties(
    rag_service: RAGService = Depends(get_rag_service)
):
    """Get list of available medical specialties in the database"""
    try:
        # This is a simplified version - in practice, you'd extract this from the database
        specialties = [
            "Cardiology", "Pulmonology", "Endocrinology", "Neurology", 
            "Psychiatry", "Pediatrics", "Oncology", "Orthopedics",
            "Gastroenterology", "Dermatology", "General"
        ]
        
        return {
            "specialties": specialties,
            "total_count": len(specialties)
        }
        
    except Exception as e:
        logger.error(f"Error getting specialties: {e}")
        raise HTTPException(status_code=500, detail="Failed to get specialties")


@router.get("/query/stats")
async def get_query_statistics(
    rag_service: RAGService = Depends(get_rag_service)
):
    """Get query and database statistics"""
    try:
        doc_count = rag_service.get_document_count()
        
        stats = {
            "database": {
                "document_count": doc_count,
                "vector_db_type": rag_service.vector_db_type,
                "embedding_dimension": rag_service.embedding_service.get_embedding_dimension()
            },
            "performance": {
                "average_retrieval_time": 0.1,  # This would be calculated from actual usage
                "cache_hit_rate": 0.0
            }
        }
        
        return stats
        
    except Exception as e:
        logger.error(f"Error getting query statistics: {e}")
        raise HTTPException(status_code=500, detail="Failed to get query statistics")
