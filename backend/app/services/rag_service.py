import faiss
import chromadb
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import json
import pickle
from pathlib import Path
import logging
from ..core.config import settings
from ..models.schemas import RAGDocument, RAGResponse
from .embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


class RAGService:
    """Retrieval-Augmented Generation service"""
    
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.vector_db_type = settings.VECTOR_DB_TYPE
        self.index = None
        self.documents = []
        self.metadata = []
        self.chroma_client = None
        self.chroma_collection = None
        self._initialize_vector_db()
    
    def _initialize_vector_db(self):
        """Initialize the vector database"""
        try:
            if self.vector_db_type == "faiss":
                self._initialize_faiss()
            elif self.vector_db_type == "chroma":
                self._initialize_chroma()
            else:
                raise ValueError(f"Unsupported vector DB type: {self.vector_db_type}")
            
            logger.info(f"Initialized {self.vector_db_type} vector database")
        except Exception as e:
            logger.error(f"Failed to initialize vector database: {e}")
            raise
    
    def _initialize_faiss(self):
        """Initialize FAISS index"""
        index_path = Path(settings.FAISS_INDEX_PATH)
        
        if index_path.exists():
            # Load existing index
            self.index = faiss.read_index(str(index_path))
            # Load documents and metadata
            docs_path = index_path.with_suffix('.docs')
            meta_path = index_path.with_suffix('.meta')
            
            if docs_path.exists():
                with open(docs_path, 'rb') as f:
                    self.documents = pickle.load(f)
            
            if meta_path.exists():
                with open(meta_path, 'rb') as f:
                    self.metadata = pickle.load(f)
            
            logger.info(f"Loaded existing FAISS index with {len(self.documents)} documents")
        else:
            # Create new index
            embedding_dim = self.embedding_service.get_embedding_dimension()
            self.index = faiss.IndexFlatIP(embedding_dim)  # Inner product for cosine similarity
            logger.info("Created new FAISS index")
    
    def _initialize_chroma(self):
        """Initialize ChromaDB"""
        self.chroma_client = chromadb.PersistentClient(path=settings.CHROMA_DB_PATH)
        self.chroma_collection = self.chroma_client.get_or_create_collection(
            name="medical_documents",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Get existing documents count
        count = self.chroma_collection.count()
        logger.info(f"ChromaDB initialized with {count} documents")
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Add documents to the vector database"""
        try:
            texts = [doc["content"] for doc in documents]
            embeddings = self.embedding_service.embed_texts(texts)
            
            if self.vector_db_type == "faiss":
                self._add_faiss_documents(documents, embeddings)
            elif self.vector_db_type == "chroma":
                self._add_chroma_documents(documents, embeddings)
            
            logger.info(f"Added {len(documents)} documents to vector database")
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            raise
    
    def _add_faiss_documents(self, documents: List[Dict[str, Any]], embeddings: np.ndarray) -> None:
        """Add documents to FAISS index"""
        # Normalize embeddings for cosine similarity
        normalized_embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        
        self.index.add(normalized_embeddings.astype('float32'))
        self.documents.extend([doc["content"] for doc in documents])
        self.metadata.extend([doc.get("metadata", {}) for doc in documents])
    
    def _add_chroma_documents(self, documents: List[Dict[str, Any]], embeddings: np.ndarray) -> None:
        """Add documents to ChromaDB"""
        ids = [f"doc_{i}" for i in range(len(self.documents), len(self.documents) + len(documents))]
        
        self.chroma_collection.add(
            embeddings=embeddings.tolist(),
            documents=[doc["content"] for doc in documents],
            metadatas=[doc.get("metadata", {}) for doc in documents],
            ids=ids
        )
    
    def retrieve_documents(self, query: str, top_k: int = 5) -> List[RAGDocument]:
        """Retrieve relevant documents for a query"""
        try:
            if self.vector_db_type == "faiss":
                return self._retrieve_faiss(query, top_k)
            elif self.vector_db_type == "chroma":
                return self._retrieve_chroma(query, top_k)
        except Exception as e:
            logger.error(f"Error retrieving documents: {e}")
            return []
    
    def _retrieve_faiss(self, query: str, top_k: int) -> List[RAGDocument]:
        """Retrieve documents using FAISS"""
        if self.index.ntotal == 0:
            return []
        
        query_embedding = self.embedding_service.embed_single_text(query)
        # Normalize for cosine similarity
        query_embedding = query_embedding / np.linalg.norm(query_embedding)
        
        # Search
        similarities, indices = self.index.search(
            query_embedding.reshape(1, -1).astype('float32'), 
            min(top_k, self.index.ntotal)
        )
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.documents):
                doc = RAGDocument(
                    content=self.documents[idx],
                    source=self.metadata[idx].get("source", "unknown"),
                    relevance_score=float(similarities[0][i]),
                    metadata=self.metadata[idx]
                )
                results.append(doc)
        
        return results
    
    def _retrieve_chroma(self, query: str, top_k: int) -> List[RAGDocument]:
        """Retrieve documents using ChromaDB"""
        query_embedding = self.embedding_service.embed_single_text(query)
        
        results = self.chroma_collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        
        rag_documents = []
        for i in range(len(results["documents"][0])):
            doc = RAGDocument(
                content=results["documents"][0][i],
                source=results["metadatas"][0][i].get("source", "unknown"),
                relevance_score=1 - results["distances"][0][i],  # Convert distance to similarity
                metadata=results["metadatas"][0][i]
            )
            rag_documents.append(doc)
        
        return rag_documents
    
    def save_index(self) -> None:
        """Save the vector database to disk"""
        try:
            if self.vector_db_type == "faiss" and self.index:
                index_path = Path(settings.FAISS_INDEX_PATH)
                faiss.write_index(self.index, str(index_path))
                
                # Save documents and metadata
                docs_path = index_path.with_suffix('.docs')
                meta_path = index_path.with_suffix('.meta')
                
                with open(docs_path, 'wb') as f:
                    pickle.dump(self.documents, f)
                
                with open(meta_path, 'wb') as f:
                    pickle.dump(self.metadata, f)
                
                logger.info(f"Saved FAISS index with {len(self.documents)} documents")
        except Exception as e:
            logger.error(f"Error saving index: {e}")
    
    def get_document_count(self) -> int:
        """Get the number of documents in the database"""
        if self.vector_db_type == "faiss":
            return self.index.ntotal if self.index else 0
        elif self.vector_db_type == "chroma":
            return self.chroma_collection.count() if self.chroma_collection else 0
        return 0
