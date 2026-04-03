import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import numpy as np
from typing import List, Dict, Any, Optional
import logging
from ..core.config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating embeddings using various models"""
    
    def __init__(self):
        self.model_name = settings.EMBEDDING_MODEL
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.tokenizer = None
        self._load_model()
    
    def _load_model(self):
        """Load the embedding model"""
        try:
            if "biobert" in self.model_name.lower() or "clinicalbert" in self.model_name.lower():
                # Load BioBERT/ClinicalBERT
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.model = AutoModel.from_pretrained(self.model_name)
                self.model.to(self.device)
                self.model.eval()
                logger.info(f"Loaded medical BERT model: {self.model_name}")
            else:
                # Load sentence transformer
                self.model = SentenceTransformer(self.model_name, device=self.device)
                logger.info(f"Loaded sentence transformer: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to load embedding model {self.model_name}: {e}")
            # Fallback to a basic model
            self.model = SentenceTransformer('all-MiniLM-L6-v2', device=self.device)
            logger.info("Fallback to all-MiniLM-L6-v2 model")
    
    def embed_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Generate embeddings for a list of texts"""
        try:
            if isinstance(self.model, SentenceTransformer):
                embeddings = self.model.encode(
                    texts,
                    batch_size=batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True
                )
            else:
                # For BioBERT/ClinicalBERT
                embeddings = []
                for i in range(0, len(texts), batch_size):
                    batch_texts = texts[i:i+batch_size]
                    batch_embeddings = self._embed_bert_batch(batch_texts)
                    embeddings.append(batch_embeddings)
                embeddings = np.vstack(embeddings)
            
            return embeddings
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def _embed_bert_batch(self, texts: List[str]) -> np.ndarray:
        """Embed texts using BERT-based models"""
        embeddings = []
        
        with torch.no_grad():
            for text in texts:
                inputs = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=512
                ).to(self.device)
                
                outputs = self.model(**inputs)
                # Use mean pooling of the last hidden state
                embedding = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
                embeddings.append(embedding[0])
        
        return np.array(embeddings)
    
    def embed_single_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text"""
        return self.embed_texts([text])[0]
    
    def compute_similarity(self, query_embedding: np.ndarray, 
                          document_embeddings: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between query and documents"""
        # Ensure embeddings are normalized
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        doc_norms = document_embeddings / np.linalg.norm(document_embeddings, axis=1, keepdims=True)
        
        # Compute cosine similarity
        similarities = np.dot(doc_norms, query_norm)
        return similarities
    
    def find_most_similar(self, query: str, 
                         documents: List[str], 
                         top_k: int = 5) -> List[Dict[str, Any]]:
        """Find most similar documents to query"""
        query_embedding = self.embed_single_text(query)
        doc_embeddings = self.embed_texts(documents)
        
        similarities = self.compute_similarity(query_embedding, doc_embeddings)
        
        # Get top-k most similar documents
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                "document": documents[idx],
                "similarity_score": float(similarities[idx]),
                "index": int(idx)
            })
        
        return results
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embedding vectors"""
        if isinstance(self.model, SentenceTransformer):
            return self.model.get_sentence_embedding_dimension()
        else:
            # For BERT models, typically 768
            return 768
