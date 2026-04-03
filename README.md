# MedGuard: AI-Powered Medical Response System with Hallucination Detection

🎯 **Objective**: Advanced medical AI system that generates accurate clinical responses with real-time hallucination detection using authoritative medical sources.

## 🧠 Core Features

1. **Primary Medical Knowledge Source**: Google Drive medical textbook (636 pages, 635 entries)
2. **Secondary Knowledge Base**: PubMed QA dataset (1000 authentic medical Q&A pairs)
3. **Intelligent Query Processing**: 
   - Keyword-based matching with medical specialty classification
   - Content-type matching (symptoms, diagnosis, treatment, definitions)
   - Page-level citations from medical reference book
4. **Advanced Hallucination Detection**:
   - Dual-source verification (Medical book + PubMed QA)
   - Confidence scoring with similarity metrics
   - Claim-by-claim analysis with source attribution
5. **User-Friendly Interface**: React frontend with real-time verification
6. **Comprehensive Evaluation**: Performance metrics and visual analytics

## 🛠️ Tech Stack

- **Backend**: Python, FastAPI, PyPDF2
- **Frontend**: React, Material-UI, @tanstack/react-query
- **Medical Knowledge**: Google Drive medical book + PubMed QA
- **Verification**: Similarity scoring, keyword matching
- **Deployment**: Docker, Docker Compose

## 📁 Project Structure

```
medguard/
├── backend/
│   ├── create_data_driven_backend.py    # Main backend server
│   ├── download_medical_book.py         # Medical book downloader
│   ├── data/
│   │   ├── raw/
│   │   │   ├── pubmedqa/                # PubMed QA dataset
│   │   │   └── medical_book/            # Downloaded medical book
│   │   └── processed/
│   ├── scripts/
│   │   ├── evaluate_model.py
│   │   └── generate_simple_evaluation_graphs.py
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── pages/                       # React components
│   │   │   ├── QueryInterface.js
│   │   │   ├── VerificationResults.js
│   │   │   ├── Evaluation.js
│   │   │   └── Dashboard.js
│   │   └── services/
│   │       └── api.js                   # API service
│   ├── public/
│   ├── package.json
│   └── Dockerfile
├── notebooks/
│   └── demo.ipynb                        # Comprehensive demo
├── docs/
│   ├── DEPLOYMENT.md                     # Deployment guide
│   └── API_REFERENCE.md                  # API documentation
├── docker-compose.yml                    # Production deployment
├── docker-compose.dev.yml                # Development deployment
├── start_services.py                     # Service startup script
└── .env.example                          # Environment template
```

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Node.js 16+
- Git

### Installation

1. **Clone the repository**:
```bash
git clone https://github.com/Pratham426/aisteria.git
cd aisteria
```

2. **Setup backend**:
```bash
cd backend
pip install -r requirements.txt
pip install PyPDF2 requests fastapi uvicorn
```

3. **Download medical book** (automatic):
```bash
python download_medical_book.py
```

4. **Start backend**:
```bash
python create_data_driven_backend.py
```

5. **Setup frontend**:
```bash
cd frontend
npm install
npm start
```

6. **Access the application**:
- Frontend: http://localhost:3000
- Backend API: http://localhost:8007
- API Docs: http://localhost:8007/docs

### Docker Setup
```bash
# Development
docker-compose -f docker-compose.dev.yml up

# Production
docker-compose up -d
```

## 📊 Knowledge Base

### Primary Source: Medical Reference Book
- **636 pages** of comprehensive medical content
- **635 structured entries** with page citations
- **10 medical specialties**: Cardiology, Pulmonology, Neurology, etc.
- **7 content types**: Definitions, Symptoms, Diagnosis, Treatment, etc.

### Secondary Source: PubMed QA
- **1000 authentic medical Q&A pairs**
- **Evidence-based responses** from PubMed literature
- **Research-backed medical information**

## 🔧 API Endpoints

### Query Endpoints
- `POST /api/v1/query/clinical` - Generate clinical response
- `POST /api/v1/query/rag` - RAG-enhanced response with sources
- `GET /api/v1/query/specialties` - Get medical specialties

### Verification Endpoints
- `POST /api/v1/verify/extract-claims` - Extract claims from response
- `POST /api/v1/verify/claims` - Verify claims against knowledge base
- `POST /api/v1/verify/response` - Full response verification

### System Endpoints
- `GET /api/v1/health` - Health check
- `GET /api/v1/stats` - System statistics

## 🎯 Features

### Medical Book Priority System
- Medical book content gets **5x priority** over PubMed QA
- Page-level citations for all medical book responses
- Content-type matching for better query relevance

### Enhanced Verification
- **Medical book verification first** (98% confidence max)
- **PubMed QA fallback** (95% confidence max)
- **Dual-source verification** with source attribution

### User Interface
- **Query Interface**: Ask medical questions with context
- **Verification Results**: Claim-by-claim analysis
- **Evaluation Dashboard**: System performance metrics
- **RAG Mode**: View retrieved documents

## 📈 Example Usage

### Query Examples
```javascript
// Hypertension query
{
  "query": "What are the symptoms of hypertension?",
  "context": "45-year-old male patient",
  "specialty": "Cardiology"
}

// Diabetes query  
{
  "query": "How is diabetes diagnosed?",
  "context": "Patient with increased thirst",
  "specialty": "Endocrinology"
}
```

### Response Format
```json
{
  "response": "**Medical Reference (Page 287) - Cardiology**\n\n[Authoritative medical content from textbook]...",
  "model_used": "Medical Reference Book + PubMed QA",
  "tokens_used": 245,
  "response_time": 0.034
}
```

## ⚠️ Medical Disclaimer

**This system is for educational and research purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of qualified healthcare providers with any questions you may have regarding a medical condition.**

## � Evaluation Metrics

- **Response Quality**: Token count, response time
- **Verification Accuracy**: Confidence scores, similarity metrics
- **Knowledge Base Coverage**: 1,635 total medical entries
- **Source Attribution**: Page citations and source references

## 🔬 Research Applications

- **Medical Education**: Teaching evidence-based medicine
- **Clinical Decision Support**: Assisting healthcare providers
- **Research Validation**: Verifying medical AI responses
- **Patient Safety**: Detecting potential hallucinations

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- **PubMed QA Dataset**: Authentic medical Q&A pairs
- **Google Drive Medical Book**: Comprehensive medical reference
- **FastAPI**: Modern Python web framework
- **React**: User interface framework
- **Material-UI**: React component library

---

**Built with ❤️ for safer medical AI**
