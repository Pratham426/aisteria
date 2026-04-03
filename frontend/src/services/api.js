import axios from 'axios';

// Create axios instance with default configuration
const apiClient = axios.create({
  baseURL: process.env.REACT_APP_API_URL || 'http://localhost:8000',
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
});

// Request interceptor
apiClient.interceptors.request.use(
  (config) => {
    // Add any request preprocessing here
    console.log(`Making ${config.method?.toUpperCase()} request to ${config.url}`);
    return config;
  },
  (error) => {
    console.error('Request error:', error);
    return Promise.reject(error);
  }
);

// Response interceptor
apiClient.interceptors.response.use(
  (response) => {
    return response;
  },
  (error) => {
    console.error('Response error:', error.response?.data || error.message);
    
    // Handle specific error cases
    if (error.response?.status === 503) {
      error.message = 'Service temporarily unavailable. Please try again later.';
    } else if (error.response?.status === 500) {
      error.message = 'Internal server error. Please try again later.';
    } else if (error.code === 'ECONNABORTED') {
      error.message = 'Request timeout. Please check your connection and try again.';
    }
    
    return Promise.reject(error);
  }
);

// API service methods
export const apiService = {
  // Health check
  getHealth: () => apiClient.get('/api/v1/health'),
  
  // Query endpoints
  generateClinicalResponse: (query) => apiClient.post('/api/v1/query/clinical', query),
  generateRagResponse: (query) => apiClient.post('/api/v1/query/rag', query),
  retrieveDocuments: (query, topK = 5) => 
    apiClient.post('/api/v1/query/retrieve', { query, top_k: topK }),
  getQueryStats: () => apiClient.get('/api/v1/query/stats'),
  getSpecialties: () => apiClient.get('/api/v1/query/specialties'),
  
  // Verification endpoints
  verifyResponse: (request) => apiClient.post('/api/v1/verify/response', request),
  verifyClaimsBatch: (claims) => apiClient.post('/api/v1/verify/claims', claims),
  extractClaims: (responseText) => 
    apiClient.post('/api/v1/verify/extract-claims', { response_text: responseText }),
  runFullPipeline: (query) => apiClient.post('/api/v1/verify/full-pipeline', query),
  getVerificationStats: () => apiClient.get('/api/v1/verify/stats'),
  getVerificationThresholds: () => apiClient.get('/api/v1/verify/thresholds'),
  
  // Evaluation endpoints
  runEvaluation: (request) => apiClient.post('/api/v1/evaluation/run', request),
  getEvaluationTask: (taskId) => apiClient.get(`/api/v1/evaluation/task/${taskId}`),
  listEvaluationTasks: () => apiClient.get('/api/v1/evaluation/tasks'),
  listDatasets: () => apiClient.get('/api/v1/evaluation/datasets'),
  getEvaluationMetrics: () => apiClient.get('/api/v1/evaluation/metrics'),
  
  // System endpoints
  getSystemStats: () => apiClient.get('/api/v1/stats'),
};

// Export the axios client for direct use if needed
export { apiClient };

// Utility function for handling API errors
export const handleApiError = (error) => {
  if (error.response) {
    // Server responded with error status
    return {
      message: error.response.data?.detail || error.message,
      status: error.response.status,
      data: error.response.data,
    };
  } else if (error.request) {
    // Request was made but no response received
    return {
      message: 'Network error. Please check your connection.',
      status: null,
      data: null,
    };
  } else {
    // Something else happened
    return {
      message: error.message || 'An unexpected error occurred.',
      status: null,
      data: null,
    };
  }
};

// Utility function for creating form data
export const createFormData = (data) => {
  const formData = new FormData();
  Object.keys(data).forEach(key => {
    if (data[key] !== null && data[key] !== undefined) {
      formData.append(key, data[key]);
    }
  });
  return formData;
};
