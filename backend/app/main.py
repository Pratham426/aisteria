from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import time
import logging
from contextlib import asynccontextmanager

from .core.config import settings
from .core.logging import setup_logging
from .api.endpoints import query, verification, evaluation
from .models.schemas import HealthResponse

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)

# Store startup time for uptime calculation
startup_time = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    logger.info("Starting MedGuard API...")
    
    # Initialize services
    try:
        from .services.rag_service import RAGService
        from .services.llm_service import LLMService
        
        # Test services
        rag_service = RAGService()
        llm_service = LLMService()
        
        doc_count = rag_service.get_document_count()
        logger.info(f"Vector database initialized with {doc_count} documents")
        
        if llm_service.check_health_status():
            logger.info("LLM service is healthy")
        else:
            logger.warning("LLM service health check failed")
        
        # Store services in app state
        app.state.rag_service = rag_service
        app.state.llm_service = llm_service
        
    except Exception as e:
        logger.error(f"Error initializing services: {e}")
        raise
    
    logger.info("MedGuard API startup completed")
    
    yield
    
    # Shutdown
    logger.info("Shutting down MedGuard API...")


# Create FastAPI app
app = FastAPI(
    title="MedGuard API",
    description="Hallucination Detection & Verification System for Clinical LLM Outputs",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(query.router, prefix="/api/v1", tags=["query"])
app.include_router(verification.router, prefix="/api/v1", tags=["verification"])
app.include_router(evaluation.router, prefix="/api/v1", tags=["evaluation"])


@app.get("/", response_model=dict)
async def root():
    """Root endpoint"""
    return {
        "message": "MedGuard API - Hallucination Detection & Verification System",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health"
    }


@app.get("/api/v1/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        uptime = time.time() - startup_time
        
        # Check vector database
        rag_status = "healthy"
        doc_count = 0
        try:
            if hasattr(app.state, 'rag_service'):
                doc_count = app.state.rag_service.get_document_count()
                rag_status = "healthy" if doc_count > 0 else "empty"
            else:
                rag_status = "not_initialized"
        except Exception as e:
            logger.error(f"Vector DB health check failed: {e}")
            rag_status = "unhealthy"
        
        # Check LLM service
        llm_status = "healthy"
        try:
            if hasattr(app.state, 'llm_service'):
                llm_healthy = app.state.llm_service.check_health_status()
                llm_status = "healthy" if llm_healthy else "unhealthy"
            else:
                llm_status = "not_initialized"
        except Exception as e:
            logger.error(f"LLM service health check failed: {e}")
            llm_status = "unhealthy"
        
        overall_status = "healthy"
        if rag_status not in ["healthy", "empty"] or llm_status != "healthy":
            overall_status = "degraded"
        if rag_status == "unhealthy" or llm_status == "unhealthy":
            overall_status = "unhealthy"
        
        return HealthResponse(
            status=overall_status,
            version="1.0.0",
            uptime=uptime,
            vector_db_status=rag_status,
            llm_status=llm_status
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail="Health check failed")


@app.get("/api/v1/stats")
async def get_system_stats():
    """Get system statistics"""
    try:
        from .services.verification_service import VerificationService
        
        verification_service = VerificationService()
        stats = verification_service.get_verification_statistics()
        
        # Add additional system stats
        stats.update({
            "uptime": time.time() - startup_time,
            "api_version": "1.0.0",
            "environment": "development" if settings.DEBUG else "production"
        })
        
        return stats
        
    except Exception as e:
        logger.error(f"Error getting system stats: {e}")
        raise HTTPException(status_code=500, detail="Failed to get system statistics")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower()
    )
