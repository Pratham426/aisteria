#!/usr/bin/env python3
"""
Script to download and prepare medical datasets for MedGuard
"""

import os
import sys
import requests
import json
import pandas as pd
from pathlib import Path
import tarfile
import gzip
import zipfile
from tqdm import tqdm
import logging

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from app.core.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetDownloader:
    """Download and extract medical datasets"""
    
    def __init__(self):
        self.raw_data_dir = Path(settings.RAW_DATA_DIR)
        self.cache_dir = Path(settings.DATA_CACHE_DIR)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def download_pubmed_qa(self):
        """Download PubMed QA dataset"""
        logger.info("Downloading PubMed QA dataset...")
        
        # PubMed QA GitHub repository
        repo_url = "https://github.com/pubmedqa/pubmedqa/archive/refs/heads/master.zip"
        zip_path = self.cache_dir / "pubmedqa.zip"
        extract_dir = self.raw_data_dir / "pubmedqa"
        
        try:
            # Download
            response = requests.get(repo_url, stream=True)
            response.raise_for_status()
            
            with open(zip_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            # Extract
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.raw_data_dir)
            
            # Move to proper location
            extracted = self.raw_data_dir / "pubmedqa-master"
            if extracted.exists():
                extracted.rename(extract_dir)
            
            logger.info(f"PubMed QA downloaded to {extract_dir}")
            
        except Exception as e:
            logger.error(f"Error downloading PubMed QA: {e}")
            raise
    
    def download_medmcqa(self):
        """Download MedMCQA dataset"""
        logger.info("Downloading MedMCQA dataset...")
        
        # MedMCQA from HuggingFace datasets
        try:
            from datasets import load_dataset
            
            # Load and save MedMCQA
            dataset = load_dataset("medmcqa/MedMCQA")
            
            medmcqa_dir = self.raw_data_dir / "medmcqa"
            medmcqa_dir.mkdir(exist_ok=True)
            
            # Save each split
            for split_name, split_data in dataset.items():
                split_df = split_data.to_pandas()
                split_path = medmcqa_dir / f"{split_name}.csv"
                split_df.to_csv(split_path, index=False)
                logger.info(f"Saved {split_name} split with {len(split_df)} examples")
            
        except Exception as e:
            logger.error(f"Error downloading MedMCQA: {e}")
            raise
    
    def download_medquad(self):
        """Download MedQuad dataset for medical QA"""
        logger.info("Downloading MedQuad dataset...")
        
        try:
            # MedQuad from GitHub
            repo_url = "https://github.com/abachaa/medquad/archive/refs/heads/main.zip"
            zip_path = self.cache_dir / "medquad.zip"
            extract_dir = self.raw_data_dir / "medquad"
            
            # Download
            response = requests.get(repo_url, stream=True)
            response.raise_for_status()
            
            with open(zip_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            # Extract
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.raw_data_dir)
            
            # Move to proper location
            extracted = self.raw_data_dir / "medquad-main"
            if extracted.exists():
                extracted.rename(extract_dir)
            
            logger.info(f"MedQuad downloaded to {extract_dir}")
            
        except Exception as e:
            logger.error(f"Error downloading MedQuad: {e}")
            raise
    
    def download_bioasq_samples(self):
        """Download BioASQ sample dataset"""
        logger.info("Downloading BioASQ sample dataset...")
        
        try:
            # BioASQ sample data (using a smaller sample for demo)
            sample_url = "https://raw.githubusercontent.com/BioASQ/BioASQ-data/main/BioASQ-training11b/BioASQ-training11b.json"
            
            bioasq_dir = self.raw_data_dir / "bioasq"
            bioasq_dir.mkdir(exist_ok=True)
            
            response = requests.get(sample_url)
            response.raise_for_status()
            
            with open(bioasq_dir / "sample.json", 'w') as f:
                json.dump(response.json(), f, indent=2)
            
            logger.info(f"BioASQ sample downloaded to {bioasq_dir}")
            
        except Exception as e:
            logger.error(f"Error downloading BioASQ: {e}")
            raise
    
    def download_clinical_trials_sample(self):
        """Download sample ClinicalTrials.gov data"""
        logger.info("Downloading ClinicalTrials.gov sample...")
        
        try:
            # Use the API to download a sample of studies
            api_url = "https://clinicaltrials.gov/api/query/full_studies"
            params = {
                "expr": "cancer",
                "min_rnk": "1",
                "max_rnk": "100",
                "fmt": "json"
            }
            
            response = requests.get(api_url, params=params)
            response.raise_for_status()
            
            clinical_dir = self.raw_data_dir / "clinical_trials"
            clinical_dir.mkdir(exist_ok=True)
            
            with open(clinical_dir / "cancer_studies.json", 'w') as f:
                json.dump(response.json(), f, indent=2)
            
            logger.info(f"ClinicalTrials.gov sample downloaded to {clinical_dir}")
            
        except Exception as e:
            logger.error(f"Error downloading ClinicalTrials.gov: {e}")
            raise
    
    def create_sample_medical_documents(self):
        """Create sample medical documents for testing"""
        logger.info("Creating sample medical documents...")
        
        sample_docs = [
            {
                "content": "Hypertension, or high blood pressure, is a common condition where the force of blood against artery walls is too high. Normal blood pressure is typically less than 120/80 mmHg. Hypertension is defined as having blood pressure consistently 130/80 mmHg or higher.",
                "source": "Medical Guidelines",
                "specialty": "Cardiology",
                "type": "condition_definition"
            },
            {
                "content": "Type 2 diabetes is a chronic condition that affects the way the body processes blood sugar (glucose). It's characterized by insulin resistance and high blood sugar levels. Common symptoms include increased thirst, frequent urination, and unexplained weight loss.",
                "source": "Medical Guidelines",
                "specialty": "Endocrinology",
                "type": "condition_definition"
            },
            {
                "content": "Asthma is a respiratory condition characterized by inflammation and narrowing of the airways, causing difficulty in breathing. Common symptoms include wheezing, shortness of breath, chest tightness, and coughing. Treatment typically includes inhaled corticosteroids and bronchodilators.",
                "source": "Medical Guidelines",
                "specialty": "Pulmonology",
                "type": "condition_definition"
            },
            {
                "content": "Myocardial infarction, commonly known as a heart attack, occurs when blood flow to the heart muscle is blocked. Immediate symptoms include chest pain, shortness of breath, and pain in the arms, back, neck, or jaw. Emergency medical treatment is essential.",
                "source": "Emergency Medicine Guidelines",
                "specialty": "Cardiology",
                "type": "emergency_condition"
            },
            {
                "content": "Depression is a mood disorder characterized by persistent feelings of sadness, loss of interest, and decreased energy. It can affect thoughts, behavior, and overall health. Treatment may include psychotherapy, medication, or both.",
                "source": "Mental Health Guidelines",
                "specialty": "Psychiatry",
                "type": "condition_definition"
            }
        ]
        
        docs_dir = self.raw_data_dir / "sample_documents"
        docs_dir.mkdir(exist_ok=True)
        
        with open(docs_dir / "medical_conditions.json", 'w') as f:
            json.dump(sample_docs, f, indent=2)
        
        logger.info(f"Created {len(sample_docs)} sample medical documents")
    
    def download_all_datasets(self):
        """Download all available datasets"""
        logger.info("Starting download of all medical datasets...")
        
        datasets_to_download = [
            ("PubMed QA", self.download_pubmed_qa),
            ("MedMCQA", self.download_medmcqa),
            ("MedQuad", self.download_medquad),
            ("BioASQ Sample", self.download_bioasq_samples),
            ("ClinicalTrials.gov Sample", self.download_clinical_trials_sample),
            ("Sample Documents", self.create_sample_medical_documents)
        ]
        
        for name, download_func in datasets_to_download:
            try:
                logger.info(f"Downloading {name}...")
                download_func()
                logger.info(f"✅ {name} downloaded successfully")
            except Exception as e:
                logger.error(f"❌ Failed to download {name}: {e}")
                continue
        
        logger.info("Dataset download process completed")


def main():
    """Main function to run the dataset downloader"""
    downloader = DatasetDownloader()
    downloader.download_all_datasets()


if __name__ == "__main__":
    main()
