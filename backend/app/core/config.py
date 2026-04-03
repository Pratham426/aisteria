from pydantic_settings import BaseSettings
from typing import Optional
import os


class Settings(BaseSettings):
    # API Keys
    OPENAI_API_KEY: str
    HUGGINGFACE_API_KEY: Optional[str] = None
    PUBMED_API_KEY: Optional[str] = None
    
    # Database Settings
    VECTOR_DB_TYPE: str = "faiss"  # faiss or chroma
    CHROMA_DB_PATH: str = "./data/chroma"
    FAISS_INDEX_PATH: str = "./data/faiss.index"
    
    # Model Settings
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL: str = "gpt-3.5-turbo"
    MAX_TOKENS: int = 2048
    TEMPERATURE: float = 0.1
    
    # Hallucination Detection
    SIMILARITY_THRESHOLD: float = 0.7
    CONFIDENCE_THRESHOLD: float = 0.6
    UNCERTAINTY_THRESHOLD: float = 0.5
    
    # API Settings
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    DEBUG: bool = False
    
    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "./logs/app.log"
    
    # Data Paths
    DATA_CACHE_DIR: str = "./data/cache"
    RAW_DATA_DIR: str = "./data/raw"
    PROCESSED_DATA_DIR: str = "./data/processed"
    EMBEDDINGS_DIR: str = "./data/embeddings"
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()

# Create necessary directories
os.makedirs(settings.DATA_CACHE_DIR, exist_ok=True)
os.makedirs(settings.RAW_DATA_DIR, exist_ok=True)
os.makedirs(settings.PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(settings.EMBEDDINGS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(settings.LOG_FILE), exist_ok=True)
