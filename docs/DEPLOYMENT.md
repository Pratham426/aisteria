# MedGuard Deployment Guide

This guide covers various deployment options for the MedGuard Hallucination Detection & Verification System.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Environment Setup](#environment-setup)
- [Docker Deployment](#docker-deployment)
- [Manual Deployment](#manual-deployment)
- [Cloud Deployment](#cloud-deployment)
- [Production Considerations](#production-considerations)
- [Monitoring & Maintenance](#monitoring--maintenance)
- [Troubleshooting](#troubleshooting)

## Prerequisites

### System Requirements

- **CPU**: 4+ cores recommended
- **RAM**: 8GB+ minimum, 16GB+ recommended
- **Storage**: 50GB+ free space
- **GPU**: Optional, but recommended for faster embedding generation

### Software Requirements

- Docker & Docker Compose
- Python 3.9+ (for manual deployment)
- Node.js 16+ (for manual deployment)
- Git

### API Keys Required

- **OpenAI API Key**: For LLM generation
- **HuggingFace API Key**: For accessing transformer models
- **PubMed API Key** (optional): For accessing PubMed data

## Environment Setup

1. **Clone the repository**:
```bash
git clone https://github.com/your-username/medguard.git
cd medguard
```

2. **Set up environment variables**:
```bash
cp .env.example .env
```

3. **Edit the `.env` file** with your configuration:
```bash
# Required API Keys
OPENAI_API_KEY=your_openai_api_key_here
HUGGINGFACE_API_KEY=your_huggingface_api_key_here

# Optional
PUBMED_API_KEY=your_pubmed_api_key_here

# Model Settings
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
LLM_MODEL=gpt-3.5-turbo

# Detection Thresholds
SIMILARITY_THRESHOLD=0.7
CONFIDENCE_THRESHOLD=0.6
```

## Docker Deployment (Recommended)

### Production Deployment

1. **Build and start services**:
```bash
docker-compose up -d
```

2. **Initialize the system**:
```bash
# Download and process datasets
docker-compose exec backend python scripts/download_datasets.py
docker-compose exec backend python scripts/preprocess_data.py

# Build vector database
docker-compose exec backend python scripts/build_vector_db.py
```

3. **Verify deployment**:
```bash
# Check health status
curl http://localhost:8000/api/v1/health

# Access frontend
open http://localhost:3000
```

### Development Deployment

For development with hot reloading:

```bash
docker-compose -f docker-compose.dev.yml up -d
```

## Manual Deployment

### Backend Setup

1. **Install Python dependencies**:
```bash
cd backend
pip install -r requirements.txt
```

2. **Set up environment**:
```bash
cp .env.example .env
# Edit .env with your settings
```

3. **Initialize data**:
```bash
python scripts/download_datasets.py
python scripts/preprocess_data.py
python scripts/build_vector_db.py
```

4. **Start the backend**:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Frontend Setup

1. **Install Node.js dependencies**:
```bash
cd frontend
npm install
```

2. **Set environment variables**:
```bash
echo "REACT_APP_API_URL=http://localhost:8000" > .env
```

3. **Start the frontend**:
```bash
npm start
```

## Cloud Deployment

### AWS Deployment

#### Using ECS (Elastic Container Service)

1. **Build and push Docker images**:
```bash
# Build backend image
docker build -t medguard-backend ./backend
docker tag medguard-backend:latest your-registry/medguard-backend:latest
docker push your-registry/medguard-backend:latest

# Build frontend image
docker build -t medguard-frontend ./frontend
docker tag medguard-frontend:latest your-registry/medguard-frontend:latest
docker push your-registry/medguard-frontend:latest
```

2. **Create ECS task definition** with the Docker images

3. **Set up Application Load Balancer** for routing

4. **Configure environment variables** in ECS task definition

#### Using EC2

1. **Launch EC2 instance** with Docker installed

2. **Clone repository and deploy**:
```bash
git clone https://github.com/your-username/medguard.git
cd medguard
docker-compose up -d
```

### Google Cloud Platform

#### Using Cloud Run

1. **Build and deploy backend**:
```bash
gcloud builds submit --tag gcr.io/PROJECT-ID/medguard-backend ./backend
gcloud run deploy medguard-backend --image gcr.io/PROJECT-ID/medguard-backend --platform managed
```

2. **Build and deploy frontend**:
```bash
gcloud builds submit --tag gcr.io/PROJECT-ID/medguard-frontend ./frontend
gcloud run deploy medguard-frontend --image gcr.io/PROJECT-ID/medguard-frontend --platform managed
```

### Azure Deployment

#### Using Container Instances

1. **Create resource group**:
```bash
az group create --name medguard-rg --location eastus
```

2. **Deploy containers**:
```bash
# Backend
az container create \
  --resource-group medguard-rg \
  --name medguard-backend \
  --image your-registry/medguard-backend:latest \
  --ports 8000

# Frontend  
az container create \
  --resource-group medguard-rg \
  --name medguard-frontend \
  --image your-registry/medguard-frontend:latest \
  --ports 3000
```

## Production Considerations

### Security

1. **API Key Management**:
   - Use AWS Secrets Manager, Azure Key Vault, or similar
   - Rotate API keys regularly
   - Never commit API keys to version control

2. **Network Security**:
   - Use HTTPS/TLS encryption
   - Implement firewall rules
   - Use VPN for administrative access

3. **Authentication**:
   - Implement user authentication
   - Use API rate limiting
   - Add request validation

### Performance

1. **Caching**:
   - Redis for session management
   - Cache frequent queries
   - Use CDN for static assets

2. **Scaling**:
   - Horizontal scaling with load balancers
   - Auto-scaling based on CPU/memory usage
   - Database connection pooling

3. **Monitoring**:
   - Application performance monitoring
   - Log aggregation (ELK stack, etc.)
   - Health checks and alerting

### Data Management

1. **Backups**:
   - Regular database backups
   - Vector database backups
   - Configuration backups

2. **Data Privacy**:
   - Encrypt sensitive data at rest
   - Comply with HIPAA/GDPR
   - Implement data retention policies

## Monitoring & Maintenance

### Health Checks

The system includes built-in health checks:

```bash
# Backend health
curl http://localhost:8000/api/v1/health

# System statistics
curl http://localhost:8000/api/v1/stats
```

### Logging

Logs are configured to output to:
- Console (Docker logs)
- File (`./logs/app.log`)
- Structured JSON format

### Monitoring Stack

Recommended monitoring tools:
- **Prometheus**: Metrics collection
- **Grafana**: Visualization
- **Alertmanager**: Alerting
- **ELK Stack**: Log aggregation

### Maintenance Tasks

1. **Regular Updates**:
```bash
# Update dependencies
docker-compose pull
docker-compose up -d
```

2. **Data Refresh**:
```bash
# Update medical datasets
docker-compose exec backend python scripts/download_datasets.py
docker-compose exec backend python scripts/preprocess_data.py
```

3. **Performance Tuning**:
   - Monitor response times
   - Adjust similarity thresholds
   - Optimize vector database

## Troubleshooting

### Common Issues

#### Backend Won't Start

**Problem**: Backend fails to start with API key errors

**Solution**:
1. Check `.env` file configuration
2. Verify API keys are valid
3. Check network connectivity to API providers

#### High Memory Usage

**Problem**: System uses excessive memory

**Solution**:
1. Reduce batch sizes in configuration
2. Use smaller embedding models
3. Implement query result caching

#### Slow Response Times

**Problem**: API responses are slow

**Solution**:
1. Check vector database size
2. Optimize FAISS/ChromaDB settings
3. Consider GPU acceleration

#### Frontend Connection Issues

**Problem**: Frontend can't connect to backend

**Solution**:
1. Verify CORS settings
2. Check API URL configuration
3. Ensure backend is running

### Debug Mode

Enable debug logging:

```bash
# Set environment variable
export LOG_LEVEL=DEBUG

# Or in .env file
LOG_LEVEL=DEBUG
```

### Performance Profiling

Profile the application:

```bash
# Backend profiling
docker-compose exec backend python -m cProfile -o profile.stats scripts/evaluate_model.py

# Memory usage
docker-compose exec backend python -m memory_profiler scripts/evaluate_model.py
```

## Scaling Guide

### Horizontal Scaling

1. **Load Balancer Setup**:
```nginx
upstream medguard_backend {
    server backend1:8000;
    server backend2:8000;
    server backend3:8000;
}
```

2. **Database Scaling**:
   - Use managed database services
   - Implement read replicas
   - Consider sharding for large datasets

### Auto-scaling Configuration

#### Kubernetes Example

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: medguard-backend-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: medguard-backend
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
```

## Support

For deployment issues:
1. Check the [troubleshooting section](#troubleshooting)
2. Review application logs
3. Check system health endpoints
4. Create an issue on GitHub

## License

This deployment guide is part of the MedGuard project. See the main LICENSE file for details.
