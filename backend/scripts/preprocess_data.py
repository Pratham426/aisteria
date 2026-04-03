#!/usr/bin/env python3
"""
Script to preprocess medical datasets for MedGuard
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
import re
from typing import List, Dict, Any
import logging
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from app.core.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocess medical datasets for RAG and training"""
    
    def __init__(self):
        self.raw_data_dir = Path(settings.RAW_DATA_DIR)
        self.processed_data_dir = Path(settings.PROCESSED_DATA_DIR)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        if not text:
            return ""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep medical symbols
        text = re.sub(r'[^\w\s\-\.\,\:\;\(\)\[\]/\%°]', ' ', text)
        
        # Remove extra spaces around punctuation
        text = re.sub(r'\s+([.,;:])', r'\1', text)
        
        return text.strip()
    
    def preprocess_pubmed_qa(self):
        """Preprocess PubMed QA dataset"""
        logger.info("Preprocessing PubMed QA...")
        
        pubmedqa_dir = self.raw_data_dir / "pubmedqa"
        if not pubmedqa_dir.exists():
            logger.warning("PubMed QA directory not found")
            return
        
        # Load PubMed QA data
        try:
            # Look for the data files
            data_file = pubmedqa_dir / "pqal.json"
            if data_file.exists():
                with open(data_file, 'r') as f:
                    data = json.load(f)
                
                processed_data = []
                
                for key, item in tqdm(data.items(), desc="Processing PubMed QA"):
                    # Extract relevant information
                    processed_item = {
                        "id": key,
                        "question": self.clean_text(item.get("question", "")),
                        "context": self.clean_text(item.get("context", "")),
                        "answer": item.get("final_decision", ""),
                        "long_answer": self.clean_text(item.get("long_answer", "")),
                        "reasoning": self.clean_text(item.get("reasoning", "")),
                        "source": "PubMed QA",
                        "specialty": self._extract_specialty(item.get("context", "")),
                        "metadata": {
                            "decision_type": item.get("decision_type", ""),
                            "year": item.get("year", ""),
                            "mesh_tags": item.get("mesh_tags", [])
                        }
                    }
                    processed_data.append(processed_item)
                
                # Save processed data
                output_file = self.processed_data_dir / "pubmedqa_processed.json"
                with open(output_file, 'w') as f:
                    json.dump(processed_data, f, indent=2)
                
                # Also save as CSV for easier analysis
                df = pd.DataFrame(processed_data)
                df.to_csv(self.processed_data_dir / "pubmedqa_processed.csv", index=False)
                
                logger.info(f"Processed {len(processed_data)} PubMed QA examples")
            
        except Exception as e:
            logger.error(f"Error processing PubMed QA: {e}")
    
    def preprocess_medmcqa(self):
        """Preprocess MedMCQA dataset"""
        logger.info("Preprocessing MedMCQA...")
        
        medmcqa_dir = self.raw_data_dir / "medmcqa"
        if not medmcqa_dir.exists():
            logger.warning("MedMCQA directory not found")
            return
        
        try:
            # Process each split
            for split in ["train", "validation", "test"]:
                csv_file = medmcqa_dir / f"{split}.csv"
                if not csv_file.exists():
                    continue
                
                df = pd.read_csv(csv_file)
                processed_data = []
                
                for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing MedMCQA {split}"):
                    # Combine options into context
                    options = [row.get('opa', ''), row.get('opb', ''), 
                              row.get('opc', ''), row.get('opd', '')]
                    options_text = "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options) if opt])
                    
                    processed_item = {
                        "id": row.get('id', ''),
                        "question": self.clean_text(row.get('question', '')),
                        "context": self.clean_text(options_text),
                        "answer": row.get('cop', -1),  # Correct option index
                        "answer_text": options[row.get('cop', 0)] if row.get('cop', -1) >= 0 else "",
                        "explanation": self.clean_text(row.get('exp', '')),
                        "source": "MedMCQA",
                        "specialty": self._extract_specialty(row.get('question', '')),
                        "metadata": {
                            "subject_name": row.get('subject_name', ''),
                            "topic_name": row.get('topic_name', ''),
                            "difficulty": row.get('difficulty', ''),
                            "split": split
                        }
                    }
                    processed_data.append(processed_item)
                
                # Save processed data
                output_file = self.processed_data_dir / f"medmcqa_{split}_processed.json"
                with open(output_file, 'w') as f:
                    json.dump(processed_data, f, indent=2)
                
                logger.info(f"Processed {len(processed_data)} MedMCQA {split} examples")
        
        except Exception as e:
            logger.error(f"Error processing MedMCQA: {e}")
    
    def preprocess_medquad(self):
        """Preprocess MedQuad dataset"""
        logger.info("Preprocessing MedQuad...")
        
        medquad_dir = self.raw_data_dir / "medquad"
        if not medquad_dir.exists():
            logger.warning("MedQuad directory not found")
            return
        
        try:
            # Look for JSON files in the MedQuad directory
            json_files = list(medquad_dir.rglob("*.json"))
            processed_data = []
            
            for json_file in tqdm(json_files, desc="Processing MedQuad files"):
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                # Handle different MedQuad formats
                if isinstance(data, list):
                    items = data
                elif isinstance(data, dict) and 'data' in data:
                    items = data['data']
                else:
                    items = [data]
                
                for item in items:
                    processed_item = {
                        "id": item.get('id', str(len(processed_data))),
                        "question": self.clean_text(item.get('question', '')),
                        "answer": self.clean_text(item.get('answer', '')),
                        "context": self.clean_text(item.get('context', '')),
                        "source": "MedQuad",
                        "specialty": self._extract_specialty(item.get('question', '') + ' ' + item.get('context', '')),
                        "metadata": {
                            "file_source": str(json_file.name),
                            "category": item.get('category', ''),
                            "keywords": item.get('keywords', [])
                        }
                    }
                    processed_data.append(processed_item)
            
            # Save processed data
            output_file = self.processed_data_dir / "medquad_processed.json"
            with open(output_file, 'w') as f:
                json.dump(processed_data, f, indent=2)
            
            df = pd.DataFrame(processed_data)
            df.to_csv(self.processed_data_dir / "medquad_processed.csv", index=False)
            
            logger.info(f"Processed {len(processed_data)} MedQuad examples")
        
        except Exception as e:
            logger.error(f"Error processing MedQuad: {e}")
    
    def preprocess_sample_documents(self):
        """Preprocess sample medical documents"""
        logger.info("Preprocessing sample documents...")
        
        docs_file = self.raw_data_dir / "sample_documents" / "medical_conditions.json"
        if not docs_file.exists():
            logger.warning("Sample documents file not found")
            return
        
        try:
            with open(docs_file, 'r') as f:
                documents = json.load(f)
            
            processed_docs = []
            
            for doc in documents:
                processed_doc = {
                    "id": str(len(processed_docs)),
                    "content": self.clean_text(doc["content"]),
                    "source": doc["source"],
                    "specialty": doc["specialty"],
                    "type": doc["type"],
                    "metadata": doc
                }
                processed_docs.append(processed_doc)
            
            # Save processed documents
            output_file = self.processed_data_dir / "sample_documents_processed.json"
            with open(output_file, 'w') as f:
                json.dump(processed_docs, f, indent=2)
            
            logger.info(f"Processed {len(processed_docs)} sample documents")
        
        except Exception as e:
            logger.error(f"Error processing sample documents: {e}")
    
    def create_rag_corpus(self):
        """Create a unified corpus for RAG"""
        logger.info("Creating RAG corpus...")
        
        corpus_data = []
        
        # Load all processed datasets
        processed_files = list(self.processed_data_dir.glob("*_processed.json"))
        
        for file_path in tqdm(processed_files, desc="Building RAG corpus"):
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                
                for item in data:
                    # Create document for RAG
                    if 'question' in item and 'answer' in item:
                        # QA format
                        content = f"Question: {item.get('question', '')}\nAnswer: {item.get('answer', '')}"
                        if 'explanation' in item and item['explanation']:
                            content += f"\nExplanation: {item['explanation']}"
                    elif 'content' in item:
                        # Document format
                        content = item['content']
                    else:
                        continue
                    
                    rag_doc = {
                        "id": item.get('id', str(len(corpus_data))),
                        "content": content,
                        "source": item.get('source', 'Unknown'),
                        "specialty": item.get('specialty', 'General'),
                        "metadata": item.get('metadata', {})
                    }
                    corpus_data.append(rag_doc)
            
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
                continue
        
        # Save RAG corpus
        corpus_file = self.processed_data_dir / "rag_corpus.json"
        with open(corpus_file, 'w') as f:
            json.dump(corpus_data, f, indent=2)
        
        # Also save as CSV
        df = pd.DataFrame(corpus_data)
        df.to_csv(self.processed_data_dir / "rag_corpus.csv", index=False)
        
        logger.info(f"Created RAG corpus with {len(corpus_data)} documents")
    
    def _extract_specialty(self, text: str) -> str:
        """Extract medical specialty from text"""
        text_lower = text.lower()
        
        specialties = {
            'cardiology': ['heart', 'cardiac', 'cardiovascular', 'blood pressure', 'hypertension', 'myocardial'],
            'pulmonology': ['lung', 'respiratory', 'asthma', 'breathing', 'pulmonary'],
            'endocrinology': ['diabetes', 'hormone', 'thyroid', 'endocrine', 'insulin'],
            'neurology': ['brain', 'neurological', 'seizure', 'stroke', 'migraine'],
            'psychiatry': ['mental', 'depression', 'anxiety', 'psychiatric', 'psychological'],
            'pediatrics': ['child', 'pediatric', 'infant', 'baby', 'children'],
            'oncology': ['cancer', 'tumor', 'chemotherapy', 'malignant', 'oncology'],
            'orthopedics': ['bone', 'joint', 'fracture', 'muscle', 'orthopedic'],
            'gastroenterology': ['stomach', 'digestive', 'gastrointestinal', 'liver', 'colon'],
            'dermatology': ['skin', 'rash', 'dermatological', 'acne', 'dermatology']
        }
        
        for specialty, keywords in specialties.items():
            if any(keyword in text_lower for keyword in keywords):
                return specialty
        
        return 'General'
    
    def generate_statistics(self):
        """Generate dataset statistics"""
        logger.info("Generating dataset statistics...")
        
        stats = {}
        
        # Process each dataset
        processed_files = list(self.processed_data_dir.glob("*_processed.json"))
        
        for file_path in processed_files:
            dataset_name = file_path.stem.replace('_processed', '')
            
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                
                # Calculate statistics
                df = pd.DataFrame(data)
                
                stats[dataset_name] = {
                    "total_examples": len(data),
                    "columns": list(df.columns),
                    "specialties": df.get('specialty', pd.Series(['Unknown'])).value_counts().to_dict(),
                    "avg_question_length": df.get('question', pd.Series([''])).str.len().mean() if 'question' in df.columns else 0,
                    "avg_answer_length": df.get('answer', pd.Series([''])).str.len().mean() if 'answer' in df.columns else 0
                }
            
            except Exception as e:
                logger.error(f"Error generating stats for {dataset_name}: {e}")
                stats[dataset_name] = {"error": str(e)}
        
        # Save statistics
        stats_file = self.processed_data_dir / "dataset_statistics.json"
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info("Dataset statistics generated")
    
    def preprocess_all(self):
        """Run all preprocessing steps"""
        logger.info("Starting data preprocessing...")
        
        preprocessing_steps = [
            ("PubMed QA", self.preprocess_pubmed_qa),
            ("MedMCQA", self.preprocess_medmcqa),
            ("MedQuad", self.preprocess_medquad),
            ("Sample Documents", self.preprocess_sample_documents),
            ("RAG Corpus", self.create_rag_corpus),
            ("Statistics", self.generate_statistics)
        ]
        
        for name, step_func in preprocessing_steps:
            try:
                logger.info(f"Preprocessing {name}...")
                step_func()
                logger.info(f"✅ {name} preprocessing completed")
            except Exception as e:
                logger.error(f"❌ Error preprocessing {name}: {e}")
        
        logger.info("Data preprocessing completed")


def main():
    """Main function to run the data preprocessor"""
    preprocessor = DataPreprocessor()
    preprocessor.preprocess_all()


if __name__ == "__main__":
    main()
