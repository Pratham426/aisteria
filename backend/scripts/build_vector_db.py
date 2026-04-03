#!/usr/bin/env python3
"""
Script to build vector database from preprocessed medical data
"""

import os
import sys
import json
from pathlib import Path
import logging
from tqdm import tqdm
import numpy as np

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from app.core.config import settings
from app.services.rag_service import RAGService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorDBBuilder:
    """Build vector database from preprocessed medical data"""
    
    def __init__(self):
        self.rag_service = RAGService()
        self.processed_data_dir = Path(settings.PROCESSED_DATA_DIR)
        self.batch_size = 100
    
    def load_rag_corpus(self):
        """Load the preprocessed RAG corpus"""
        corpus_file = self.processed_data_dir / "rag_corpus.json"
        
        if not corpus_file.exists():
            logger.error(f"RAG corpus file not found: {corpus_file}")
            return []
        
        with open(corpus_file, 'r') as f:
            corpus = json.load(f)
        
        logger.info(f"Loaded {len(corpus)} documents from corpus")
        return corpus
    
    def load_sample_documents(self):
        """Load sample documents for quick testing"""
        sample_file = self.processed_data_dir / "sample_documents_processed.json"
        
        if sample_file.exists():
            with open(sample_file, 'r') as f:
                return json.load(f)
        
        # Fallback: create minimal sample documents
        return [
            {
                "content": "Hypertension is a condition where blood pressure is consistently high. Normal blood pressure is less than 120/80 mmHg.",
                "metadata": {
                    "source": "Sample",
                    "specialty": "Cardiology",
                    "type": "condition_definition"
                }
            },
            {
                "content": "Type 2 diabetes is characterized by insulin resistance and high blood sugar levels. Common symptoms include increased thirst and frequent urination.",
                "metadata": {
                    "source": "Sample", 
                    "specialty": "Endocrinology",
                    "type": "condition_definition"
                }
            }
        ]
    
    def build_vector_database(self, use_sample=False):
        """Build the vector database"""
        logger.info("Building vector database...")
        
        # Load documents
        if use_sample:
            documents = self.load_sample_documents()
            logger.info("Using sample documents for quick setup")
        else:
            documents = self.load_rag_corpus()
            
            if not documents:
                logger.warning("No corpus documents found, falling back to sample documents")
                documents = self.load_sample_documents()
        
        if not documents:
            logger.error("No documents found to build vector database")
            return
        
        logger.info(f"Building vector database with {len(documents)} documents")
        
        # Process documents in batches
        total_batches = (len(documents) + self.batch_size - 1) // self.batch_size
        
        for i in tqdm(range(total_batches), desc="Building vector DB"):
            start_idx = i * self.batch_size
            end_idx = min((i + 1) * self.batch_size, len(documents))
            batch_docs = documents[start_idx:end_idx]
            
            try:
                self.rag_service.add_documents(batch_docs)
            except Exception as e:
                logger.error(f"Error processing batch {i}: {e}")
                continue
        
        # Save the index
        try:
            self.rag_service.save_index()
            logger.info("Vector database saved successfully")
        except Exception as e:
            logger.error(f"Error saving vector database: {e}")
        
        logger.info(f"Vector database built with {self.rag_service.get_document_count()} documents")
    
    def test_vector_database(self):
        """Test the vector database with sample queries"""
        logger.info("Testing vector database...")
        
        test_queries = [
            "What is hypertension?",
            "What are the symptoms of diabetes?",
            "How is asthma treated?",
            "What causes heart attacks?",
            "What are the signs of depression?"
        ]
        
        for query in test_queries:
            try:
                results = self.rag_service.retrieve_documents(query, top_k=3)
                
                logger.info(f"\nQuery: {query}")
                logger.info(f"Found {len(results)} results:")
                
                for i, doc in enumerate(results[:2]):  # Show top 2 results
                    logger.info(f"  {i+1}. [{doc.relevance_score:.3f}] {doc.content[:100]}...")
                
            except Exception as e:
                logger.error(f"Error testing query '{query}': {e}")
    
    def get_database_stats(self):
        """Get vector database statistics"""
        doc_count = self.rag_service.get_document_count()
        
        stats = {
            "vector_db_type": self.rag_service.vector_db_type,
            "document_count": doc_count,
            "embedding_dimension": self.rag_service.embedding_service.get_embedding_dimension(),
            "status": "healthy" if doc_count > 0 else "empty"
        }
        
        logger.info(f"Vector Database Stats: {stats}")
        return stats


def main():
    """Main function to build vector database"""
    builder = VectorDBBuilder()
    
    # Check if we should use sample data (for quick testing)
    use_sample = "--sample" in sys.argv or builder.get_database_stats()["document_count"] == 0
    
    try:
        builder.build_vector_database(use_sample=use_sample)
        builder.test_vector_database()
        builder.get_database_stats()
        logger.info("Vector database setup completed successfully")
        
    except Exception as e:
        logger.error(f"Error building vector database: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
