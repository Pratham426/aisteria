# MedGuard API Reference

This document provides comprehensive API documentation for the MedGuard Hallucination Detection & Verification System.

## Base URL

```
Production: https://your-domain.com/api/v1
Development: http://localhost:8000/api/v1
```

## Authentication

Currently, the API does not require authentication. In production, implement appropriate authentication mechanisms.

## Response Format

All API responses follow this structure:

```json
{
  "data": {},
  "message": "Success",
  "status": "success"
}
```

Error responses:
```json
{
  "detail": "Error description",
  "status": "error"
}
```

## Health & System Endpoints

### GET /health

Check the health status of the system.

**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "uptime": 3600.5,
  "vector_db_status": "healthy",
  "llm_status": "healthy"
}
```

### GET /stats

Get comprehensive system statistics.

**Response:**
```json
{
  "vector_database": {
    "type": "faiss",
    "document_count": 50000,
    "status": "healthy"
  },
  "llm_service": {
    "model": "gpt-3.5-turbo",
    "status": "healthy"
  },
  "verification_thresholds": {
    "similarity_threshold": 0.7,
    "confidence_threshold": 0.6,
    "uncertainty_threshold": 0.5
  }
}
```

## Query Endpoints

### POST /query/clinical

Generate a clinical response for a given query.

**Request Body:**
```json
{
  "query": "What are the symptoms of hypertension?",
  "context": "45-year-old male patient",
  "specialty": "Cardiology"
}
```

**Response:**
```json
{
  "response": "Hypertension often presents with...",
  "model_used": "gpt-3.5-turbo",
  "tokens_used": 150,
  "response_time": 2.3
}
```

### POST /query/rag

Generate a RAG-enhanced response with document retrieval.

**Request Body:**
```json
{
  "query": "What are the symptoms of hypertension?",
  "context": "45-year-old male patient",
  "specialty": "Cardiology"
}
```

**Response:**
```json
{
  "query": "What are the symptoms of hypertension?",
  "retrieved_documents": [
    {
      "content": "Hypertension is a condition...",
      "source": "Medical Guidelines",
      "relevance_score": 0.85,
      "metadata": {}
    }
  ],
  "augmented_response": "Based on medical sources...",
  "model_used": "gpt-3.5-turbo",
  "tokens_used": 180,
  "response_time": 3.1
}
```

### POST /query/retrieve

Retrieve relevant documents without generating a response.

**Request Body:**
```json
{
  "query": "hypertension symptoms",
  "top_k": 5
}
```

**Response:**
```json
{
  "query": "hypertension symptoms",
  "documents": [
    {
      "content": "Hypertension symptoms include...",
      "source": "Medical Guidelines",
      "relevance_score": 0.92,
      "metadata": {}
    }
  ],
  "retrieval_count": 5
}
```

### GET /query/specialties

Get list of available medical specialties.

**Response:**
```json
{
  "specialties": [
    "Cardiology",
    "Pulmonology",
    "Endocrinology",
    "Neurology",
    "Psychiatry"
  ],
  "total_count": 5
}
```

### GET /query/stats

Get query and database statistics.

**Response:**
```json
{
  "database": {
    "document_count": 50000,
    "vector_db_type": "faiss",
    "embedding_dimension": 384
  },
  "performance": {
    "average_retrieval_time": 0.1,
    "cache_hit_rate": 0.75
  }
}
```

## Verification Endpoints

### POST /verify/response

Verify an LLM response for hallucinations and accuracy.

**Request Body:**
```json
{
  "query": {
    "query": "What are the symptoms of hypertension?",
    "context": "45-year-old male patient",
    "specialty": "Cardiology"
  },
  "llm_response": {
    "response": "Hypertension symptoms include headaches...",
    "model_used": "gpt-3.5-turbo",
    "tokens_used": 150,
    "response_time": 2.3
  }
}
```

**Response:**
```json
{
  "original_response": "Hypertension symptoms include...",
  "hallucination_detection": {
    "overall_confidence": 0.85,
    "hallucination_probability": 0.15,
    "verified_claims": [
      {
        "claim": "Hypertension can cause headaches",
        "status": "verified",
        "confidence_score": 0.92,
        "similarity_score": 0.88,
        "source_documents": ["Medical Guidelines (similarity: 0.880)"],
        "explanation": "Strong match found with 0.880 similarity"
      }
    ],
    "uncertain_claims": [],
    "hallucinated_claims": [],
    "uncertainty_score": 0.2
  },
  "verification_timestamp": 1672531200.0,
  "processing_time": 1.5,
  "medical_disclaimer": "⚠️ MEDICAL DISCLAIMER: This information..."
}
```

### POST /verify/claims

Verify a batch of individual claims.

**Request Body:**
```json
{
  "claims": [
    "Hypertension can cause headaches",
    "Normal blood pressure is 120/80 mmHg",
    "Hypertension only affects elderly people"
  ]
}
```

**Response:**
```json
{
  "summary": {
    "total_claims": 3,
    "verified_claims": 2,
    "uncertain_claims": 0,
    "hallucinated_claims": 1,
    "not_found_claims": 0,
    "hallucination_rate": 0.33,
    "verification_rate": 0.67
  },
  "claim_verifications": [
    {
      "claim": "Hypertension can cause headaches",
      "status": "verified",
      "confidence_score": 0.92,
      "similarity_score": 0.88,
      "source_documents": ["Medical Guidelines (similarity: 0.880)"],
      "explanation": "Strong match found with 0.880 similarity"
    }
  ]
}
```

### POST /verify/extract-claims

Extract individual claims from a response text.

**Request Body:**
```json
{
  "response_text": "Hypertension is a condition where blood pressure is elevated. It can cause headaches and dizziness. Normal blood pressure is 120/80 mmHg."
}
```

**Response:**
```json
{
  "original_text": "Hypertension is a condition...",
  "extracted_claims": [
    "Hypertension is a condition where blood pressure is elevated",
    "It can cause headaches and dizziness",
    "Normal blood pressure is 120/80 mmHg"
  ],
  "claim_count": 3
}
```

### POST /verify/full-pipeline

Run the complete verification pipeline: generate response, then verify it.

**Request Body:**
```json
{
  "query": "What are the symptoms of hypertension?",
  "context": "45-year-old male patient",
  "specialty": "Cardiology"
}
```

**Response:**
```json
{
  "query": "What are the symptoms of hypertension?",
  "generated_response": {
    "response": "Hypertension symptoms include...",
    "model_used": "gpt-3.5-turbo",
    "tokens_used": 150,
    "response_time": 2.3
  },
  "verification_result": {
    "hallucination_detection": {
      "overall_confidence": 0.85,
      "hallucination_probability": 0.15
    }
  },
  "pipeline_summary": {
    "total_time": 3.8,
    "generation_time": 2.3,
    "verification_time": 1.5,
    "tokens_used": 150,
    "hallucination_probability": 0.15,
    "overall_confidence": 0.85
  }
}
```

### GET /verify/stats

Get verification system statistics.

**Response:**
```json
{
  "vector_database": {
    "type": "faiss",
    "document_count": 50000,
    "status": "healthy"
  },
  "llm_service": {
    "model": "gpt-3.5-turbo",
    "status": "healthy"
  },
  "verification_thresholds": {
    "similarity_threshold": 0.7,
    "confidence_threshold": 0.6,
    "uncertainty_threshold": 0.5
  }
}
```

### GET /verify/thresholds

Get current verification thresholds.

**Response:**
```json
{
  "similarity_threshold": 0.7,
  "confidence_threshold": 0.6,
  "uncertainty_threshold": 0.5
}
```

## Evaluation Endpoints

### POST /evaluation/run

Run evaluation on a dataset.

**Request Body:**
```json
{
  "dataset_name": "pubmedqa",
  "sample_size": 100,
  "use_rag": false
}
```

**Response:**
```json
{
  "task_id": "uuid-string",
  "status": "started",
  "message": "Evaluation task started successfully"
}
```

### GET /evaluation/task/{task_id}

Get evaluation task status and results.

**Response:**
```json
{
  "task_id": "uuid-string",
  "status": "completed",
  "progress": 1.0,
  "results": {
    "dataset_size": 100,
    "processed_samples": 95,
    "confusion_matrix": {
      "true_positives": 80,
      "false_positives": 5,
      "true_negatives": 10,
      "false_negatives": 0
    },
    "metrics": {
      "precision": 0.94,
      "recall": 1.0,
      "f1_score": 0.97,
      "accuracy": 0.95
    }
  }
}
```

### GET /evaluation/tasks

List all evaluation tasks.

**Response:**
```json
{
  "tasks": [
    {
      "task_id": "uuid-string",
      "status": "completed",
      "progress": 1.0,
      "results": {}
    }
  ],
  "total_tasks": 1
}
```

### GET /evaluation/datasets

List available evaluation datasets.

**Response:**
```json
{
  "datasets": [
    {
      "name": "pubmedqa",
      "size": 1000,
      "source": "processed/pubmedqa_processed.json",
      "last_updated": 1672531200.0,
      "description": "PubMed QA dataset for medical QA evaluation"
    }
  ],
  "total_count": 1
}
```

### GET /evaluation/metrics

Get available evaluation metrics descriptions.

**Response:**
```json
{
  "precision": "True positives / (True positives + False positives) - Ability to correctly identify hallucinations",
  "recall": "True positives / (True positives + False negatives) - Ability to find all hallucinations",
  "f1_score": "2 * (Precision * Recall) / (Precision + Recall) - Harmonic mean of precision and recall",
  "accuracy": "(True positives + True negatives) / Total - Overall correctness",
  "bleu_score": "BLEU metric for comparing generated text with reference text",
  "rouge_score": "ROUGE metric for summarization quality",
  "bert_score": "BERT-based semantic similarity score",
  "calibration_error": "Expected calibration error for confidence estimates"
}
```

## Error Codes

| Status Code | Description | Solution |
|-------------|-------------|----------|
| 400 | Bad Request | Check request format and parameters |
| 401 | Unauthorized | Provide valid authentication |
| 403 | Forbidden | Check permissions |
| 404 | Not Found | Verify endpoint URL |
| 429 | Rate Limited | Reduce request frequency |
| 500 | Internal Server Error | Check server logs |
| 503 | Service Unavailable | Service temporarily down |

## Rate Limiting

- **Standard endpoints**: 100 requests/minute
- **Evaluation endpoints**: 10 requests/minute
- **Batch processing**: 5 requests/minute

## SDK Examples

### Python

```python
import requests

# Initialize client
base_url = "http://localhost:8000/api/v1"

# Generate clinical response
response = requests.post(f"{base_url}/query/clinical", json={
    "query": "What are the symptoms of hypertension?",
    "context": "45-year-old male patient",
    "specialty": "Cardiology"
})

result = response.json()
print(result["response"])
```

### JavaScript

```javascript
// Initialize client
const baseUrl = 'http://localhost:8000/api/v1';

// Generate clinical response
const response = await fetch(`${baseUrl}/query/clinical`, {
    method: 'POST',
    headers: {
        'Content-Type': 'application/json',
    },
    body: JSON.stringify({
        query: "What are the symptoms of hypertension?",
        context: "45-year-old male patient",
        specialty: "Cardiology"
    })
});

const result = await response.json();
console.log(result.response);
```

### cURL

```bash
# Generate clinical response
curl -X POST "http://localhost:8000/api/v1/query/clinical" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the symptoms of hypertension?",
    "context": "45-year-old male patient",
    "specialty": "Cardiology"
  }'
```

## WebSocket Support (Future)

Real-time updates for long-running evaluation tasks:

```javascript
const ws = new WebSocket('ws://localhost:8000/ws/evaluation/{task_id}');

ws.onmessage = function(event) {
    const data = JSON.parse(event.data);
    console.log('Progress:', data.progress);
};
```

## SDK Libraries

Official SDKs:
- [Python SDK](https://github.com/your-org/medguard-python)
- [JavaScript SDK](https://github.com/your-org/medguard-js)
- [Java SDK](https://github.com/your-org/medguard-java)

## Support

For API support:
- Documentation: [https://docs.medguard.ai](https://docs.medguard.ai)
- Issues: [GitHub Issues](https://github.com/your-org/medguard/issues)
- Email: support@medguard.ai

## Changelog

### v1.0.0
- Initial API release
- Core verification endpoints
- Evaluation pipeline
- Docker support

### v1.1.0 (Planned)
- WebSocket support
- Batch processing improvements
- Additional evaluation metrics
- Enhanced error handling
