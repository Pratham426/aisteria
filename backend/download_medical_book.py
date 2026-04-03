#!/usr/bin/env python3
"""
Download and process Google Drive medical book
"""

import requests
import os
from pathlib import Path
import json
import re
from typing import List, Dict

def download_google_drive_file(file_id: str, output_path: str) -> bool:
    """Download file from Google Drive"""
    try:
        # Google Drive download URL
        URL = "https://docs.google.com/uc?export=download"
        
        session = requests.Session()
        
        # Initial request to get confirmation token
        response = session.get(URL, params={'id': file_id}, stream=True)
        
        # Check for confirmation token
        token = get_confirm_token(response)
        
        if token:
            params = {'id': file_id, 'confirm': token}
        else:
            params = {'id': file_id}
        
        # Download the file
        response = session.get(URL, params=params, stream=True)
        
        # Save the file
        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(32768):
                if chunk:
                    f.write(chunk)
        
        print(f"✅ Medical book downloaded to {output_path}")
        return True
        
    except Exception as e:
        print(f"❌ Error downloading medical book: {e}")
        return False

def get_confirm_token(response):
    """Get confirmation token for large files"""
    for key, value in response.cookies.items():
        if key.startswith('download_warning'):
            return value
    return None

def extract_text_from_pdf(pdf_path: str) -> List[str]:
    """Extract text from PDF file"""
    try:
        import PyPDF2
        
        text_content = []
        
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                text = page.extract_text()
                
                if text.strip():
                    text_content.append(text)
        
        print(f"✅ Extracted text from {len(text_content)} pages")
        return text_content
        
    except ImportError:
        print("❌ PyPDF2 not installed. Attempting to install...")
        os.system("pip install PyPDF2")
        return extract_text_from_pdf(pdf_path)
    except Exception as e:
        print(f"❌ Error extracting text from PDF: {e}")
        return []

def process_medical_content(text_content: List[str]) -> List[Dict]:
    """Process medical content into structured format"""
    processed_content = []
    
    for i, page_text in enumerate(text_content):
        # Split into paragraphs/sections
        paragraphs = re.split(r'\n\s*\n', page_text)
        
        for j, paragraph in enumerate(paragraphs):
            if len(paragraph.strip()) > 50:  # Only keep substantial content
                content_item = {
                    "id": f"medical_book_{i}_{j}",
                    "source": "Google Drive Medical Book",
                    "page": i + 1,
                    "paragraph": j + 1,
                    "content": paragraph.strip(),
                    "keywords": extract_medical_keywords(paragraph),
                    "specialty": classify_medical_specialty(paragraph),
                    "content_type": classify_content_type(paragraph)
                }
                processed_content.append(content_item)
    
    print(f"✅ Processed {len(processed_content)} medical content items")
    return processed_content

def extract_medical_keywords(text: str) -> List[str]:
    """Extract medical keywords from text"""
    medical_terms = [
        "anatomy", "physiology", "pathology", "pharmacology", "diagnosis", "treatment",
        "symptoms", "disease", "condition", "syndrome", "therapy", "medication",
        "blood pressure", "heart", "lungs", "brain", "liver", "kidney", "immune",
        "infection", "inflammation", "cancer", "diabetes", "hypertension", "asthma",
        "cardiovascular", "respiratory", "neurological", "endocrine", "gastrointestinal",
        "skeletal", "muscular", "integumentary", "lymphatic", "reproductive", "urinary",
        "clinical", "medical", "health", "patient", "diagnosis", "prognosis",
        "prevention", "screening", "vaccination", "immunization", "epidemiology"
    ]
    
    text_lower = text.lower()
    keywords = []
    
    for term in medical_terms:
        if term in text_lower:
            keywords.append(term)
    
    return keywords[:10]  # Return top 10 keywords

def classify_medical_specialty(text: str) -> str:
    """Classify medical specialty based on content"""
    text_lower = text.lower()
    
    specialties = {
        "Cardiology": ["heart", "cardiovascular", "blood pressure", "hypertension", "cardiac", "myocardial"],
        "Pulmonology": ["lung", "respiratory", "asthma", "breathing", "pulmonary", "oxygen"],
        "Neurology": ["brain", "neurological", "stroke", "seizure", "migraine", "neuron"],
        "Endocrinology": ["diabetes", "insulin", "hormone", "thyroid", "endocrine", "metabolic"],
        "Gastroenterology": ["stomach", "intestinal", "digestive", "liver", "gastrointestinal", "hepatic"],
        "Nephrology": ["kidney", "renal", "urinary", "nephrology", "dialysis"],
        "Immunology": ["immune", "infection", "inflammation", "vaccine", "antibody", "allergy"],
        "Oncology": ["cancer", "tumor", "malignant", "chemotherapy", "radiation", "oncology"],
        "Orthopedics": ["bone", "joint", "skeletal", "fracture", "muscular", "orthopedic"],
        "General Medicine": ["clinical", "patient", "diagnosis", "treatment", "symptoms", "medical"]
    }
    
    for specialty, keywords in specialties.items():
        if any(keyword in text_lower for keyword in keywords):
            return specialty
    
    return "General Medicine"

def classify_content_type(text: str) -> str:
    """Classify the type of medical content"""
    text_lower = text.lower()
    
    if any(word in text_lower for word in ["definition", "is defined as", "refers to"]):
        return "Definition"
    elif any(word in text_lower for word in ["symptom", "signs", "manifestation"]):
        return "Symptoms"
    elif any(word in text_lower for word in ["diagnosis", "diagnostic", "test", "examination"]):
        return "Diagnosis"
    elif any(word in text_lower for word in ["treatment", "therapy", "medication", "drug"]):
        return "Treatment"
    elif any(word in text_lower for word in ["cause", "etiology", "risk factor", "pathogenesis"]):
        return "Etiology"
    elif any(word in text_lower for word in ["prevention", "prophylaxis", "avoidance"]):
        return "Prevention"
    elif any(word in text_lower for word in ["prognosis", "outcome", "complication"]):
        return "Prognosis"
    else:
        return "General Information"

def main():
    """Main function to download and process medical book"""
    print("🚀 Starting medical book download and processing...")
    
    # Google Drive file ID
    file_id = "0B7HZIUBvCH1EbTZuejEwZ0s1R1k"
    
    # Create data directory
    data_dir = Path("data/raw/medical_book")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Download the medical book
    book_path = data_dir / "medical_reference.pdf"
    
    if not book_path.exists():
        print("📥 Downloading medical book from Google Drive...")
        if not download_google_drive_file(file_id, str(book_path)):
            print("❌ Failed to download medical book")
            return
    else:
        print("✅ Medical book already exists")
    
    # Extract text from PDF
    print("📄 Extracting text from medical book...")
    text_content = extract_text_from_pdf(str(book_path))
    
    if not text_content:
        print("❌ Failed to extract text from medical book")
        return
    
    # Process medical content
    print("🔍 Processing medical content...")
    processed_content = process_medical_content(text_content)
    
    # Save processed content
    output_path = data_dir / "medical_book_processed.json"
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(processed_content, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Medical book processing completed!")
    print(f"📚 Total content items: {len(processed_content)}")
    print(f"📁 Saved to: {output_path}")
    
    # Display statistics
    specialties = {}
    content_types = {}
    
    for item in processed_content:
        specialty = item.get("specialty", "Unknown")
        content_type = item.get("content_type", "Unknown")
        
        specialties[specialty] = specialties.get(specialty, 0) + 1
        content_types[content_type] = content_types.get(content_type, 0) + 1
    
    print("\n📊 Content Statistics:")
    print("By Specialty:")
    for specialty, count in sorted(specialties.items(), key=lambda x: x[1], reverse=True):
        print(f"  {specialty}: {count}")
    
    print("\nBy Content Type:")
    for content_type, count in sorted(content_types.items(), key=lambda x: x[1], reverse=True):
        print(f"  {content_type}: {count}")

if __name__ == "__main__":
    main()
