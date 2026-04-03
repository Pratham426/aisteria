#!/usr/bin/env python3
"""
Simple test server to verify basic functionality
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

app = FastAPI(title="MedGuard Test Server")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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

if __name__ == "__main__":
    print("🚀 Starting MedGuard Test Server...")
    print("📱 Server will be available at: http://localhost:8000")
    print("📚 API Docs: http://localhost:8000/docs")
    
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
