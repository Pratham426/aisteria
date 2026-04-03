import React, { useState, useEffect } from 'react';
import {
  Paper,
  Typography,
  TextField,
  Button,
  Box,
  Grid,
  Card,
  CardContent,
  Chip,
  Alert,
  CircularProgress,
  FormControl,
  InputLabel,
  Select,
  MenuItem,
  Divider,
  Accordion,
  AccordionSummary,
  AccordionDetails,
} from '@mui/material';
import {
  Send,
  ExpandMore,
  MedicalServices,
  Psychology,
  Search,
  Lightbulb,
} from '@mui/icons-material';
import ReactMarkdown from 'react-markdown';
import { apiService } from '../services/api';

const QueryInterface = () => {
  const [query, setQuery] = useState('');
  const [context, setContext] = useState('');
  const [specialty, setSpecialty] = useState('');
  const [specialties, setSpecialties] = useState([]);
  const [useRag, setUseRag] = useState(true);
  const [loading, setLoading] = useState(false);
  const [response, setResponse] = useState(null);
  const [error, setError] = useState(null);
  const [retrievedDocs, setRetrievedDocs] = useState([]);

  useEffect(() => {
    fetchSpecialties();
  }, []);

  const fetchSpecialties = async () => {
    try {
      const response = await apiService.getSpecialties();
      setSpecialties(response.data.specialties || []);
    } catch (err) {
      console.error('Failed to fetch specialties:', err);
      setError('Failed to load medical specialties');
    }
  };

  const handleSubmit = async () => {
    if (!query.trim()) {
      setError('Please enter a clinical query');
      return;
    }

    setLoading(true);
    setError(null);
    setResponse(null);
    setRetrievedDocs([]);

    try {
      const queryData = {
        query: query.trim(),
        context: context.trim() || undefined,
        specialty: specialty || undefined,
      };

      let response;
      if (useRag) {
        response = await apiService.generateRagResponse(queryData);
        setRetrievedDocs(response.data.retrieved_documents || []);
        setResponse(response.data);
      } else {
        response = await apiService.generateClinicalResponse(queryData);
        setResponse(response.data);
      }

    } catch (err) {
      console.error('Query error:', err);
      const errorMessage = err?.response?.data?.detail || 
                           err?.message || 
                           'Failed to generate response';
      setError(errorMessage);
    } finally {
      setLoading(false);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && e.ctrlKey) {
      handleSubmit();
    }
  };

  const getVerificationColor = (status) => {
    switch (status) {
      case 'verified': return 'success';
      case 'uncertain': return 'warning';
      case 'hallucination': return 'error';
      default: return 'default';
    }
  };

  const exampleQueries = [
    "What are the common symptoms of hypertension?",
    "How is type 2 diabetes diagnosed?",
    "What are the treatment options for asthma?",
    "What causes myocardial infarction?",
    "How is depression typically treated?",
  ];

  return (
    <Box>
      <Typography variant="h4" gutterBottom sx={{ fontWeight: 600 }}>
        Clinical Query Interface
      </Typography>
      
      <Typography variant="body1" color="text.secondary" sx={{ mb: 3 }}>
        Ask medical questions and get AI-generated responses with verification
      </Typography>

      <Grid container spacing={3}>
        {/* Query Input */}
        <Grid item xs={12} md={8}>
          <Paper sx={{ p: 3 }}>
            <Typography variant="h6" gutterBottom>
              <MedicalServices sx={{ mr: 1, verticalAlign: 'middle' }} />
              Clinical Query
            </Typography>

            <TextField
              fullWidth
              multiline
              rows={3}
              label="Medical Question"
              placeholder="e.g., What are the symptoms of hypertension and how is it diagnosed?"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyPress={handleKeyPress}
              disabled={loading}
              sx={{ mb: 2 }}
            />

            <TextField
              fullWidth
              multiline
              rows={2}
              label="Patient Context (Optional)"
              placeholder="e.g., 45-year-old male with family history of heart disease..."
              value={context}
              onChange={(e) => setContext(e.target.value)}
              disabled={loading}
              sx={{ mb: 2 }}
            />

            <Grid container spacing={2} sx={{ mb: 2 }}>
              <Grid item xs={12} sm={6}>
                <FormControl fullWidth>
                  <InputLabel>Medical Specialty</InputLabel>
                  <Select
                    value={specialty}
                    onChange={(e) => setSpecialty(e.target.value)}
                    disabled={loading}
                  >
                    <MenuItem value="">All Specialties</MenuItem>
                    {specialties.map((spec) => (
                      <MenuItem key={spec} value={spec}>
                        {spec}
                      </MenuItem>
                    ))}
                  </Select>
                </FormControl>
              </Grid>
              
              <Grid item xs={12} sm={6}>
                <FormControl fullWidth>
                  <InputLabel>Response Mode</InputLabel>
                  <Select
                    value={useRag ? 'rag' : 'standard'}
                    onChange={(e) => setUseRag(e.target.value === 'rag')}
                    disabled={loading}
                  >
                    <MenuItem value="rag">RAG-Enhanced</MenuItem>
                    <MenuItem value="standard">Standard LLM</MenuItem>
                  </Select>
                </FormControl>
              </Grid>
            </Grid>

            <Box display="flex" gap={2} alignItems="center">
              <Button
                variant="contained"
                startIcon={<Send />}
                onClick={handleSubmit}
                disabled={loading || !query.trim()}
                size="large"
              >
                {loading ? 'Generating...' : 'Generate Response'}
              </Button>
              
              {useRag && (
                <Chip
                  icon={<Search />}
                  label="RAG Mode"
                  color="primary"
                  size="small"
                />
              )}
            </Box>

            {error && (
              <Alert severity="error" sx={{ mt: 2 }}>
                {typeof error === 'string' ? error : error?.message || 'An error occurred'}
              </Alert>
            )}
          </Paper>
        </Grid>

        {/* Example Queries */}
        <Grid item xs={12} md={4}>
          <Paper sx={{ p: 3 }}>
            <Typography variant="h6" gutterBottom>
              <Lightbulb sx={{ mr: 1, verticalAlign: 'middle' }} />
              Example Queries
            </Typography>
            
            <Box>
              {exampleQueries.map((example, index) => (
                <Button
                  key={index}
                  variant="outlined"
                  size="small"
                  sx={{ 
                    mb: 1, 
                    mr: 1,
                    textTransform: 'none',
                    justifyContent: 'flex-start'
                  }}
                  onClick={() => setQuery(example)}
                  disabled={loading}
                  fullWidth
                >
                  {example}
                </Button>
              ))}
            </Box>
          </Paper>
        </Grid>
      </Grid>

      {/* Loading State */}
      {loading && (
        <Paper sx={{ p: 3, mt: 3, textAlign: 'center' }}>
          <CircularProgress size={40} sx={{ mb: 2 }} />
          <Typography>Generating clinical response...</Typography>
        </Paper>
      )}

      {/* Response Results */}
      {response && !loading && (
        <Grid container spacing={3} sx={{ mt: 3 }}>
          {/* Generated Response */}
          <Grid item xs={12} md={8}>
            <Paper sx={{ p: 3 }}>
              <Typography variant="h6" gutterBottom>
                <Psychology sx={{ mr: 1, verticalAlign: 'middle' }} />
                AI-Generated Response
              </Typography>
              
              <Box sx={{ mb: 2 }}>
                <Chip
                  label={`Model: ${response.model_used || 'Unknown'}`}
                  size="small"
                  sx={{ mr: 1 }}
                />
                <Chip
                  label={`Tokens: ${response.tokens_used || 0}`}
                  size="small"
                  sx={{ mr: 1 }}
                />
                <Chip
                  label={`Time: ${(response.response_time || 0).toFixed(2)}s`}
                  size="small"
                />
              </Box>

              <Box
                sx={{
                  p: 2,
                  backgroundColor: 'grey.50',
                  borderRadius: 1,
                  border: '1px solid',
                  borderColor: 'grey.200',
                }}
              >
                <ReactMarkdown>
                  {response.response || response.augmented_response}
                </ReactMarkdown>
              </Box>

              <Box sx={{ mt: 2 }}>
                <Button
                  variant="outlined"
                  onClick={() => {
                    // Navigate to verification page
                    window.location.href = '/verification';
                  }}
                >
                  Verify This Response
                </Button>
              </Box>
            </Paper>
          </Grid>

          {/* Retrieved Documents (RAG mode) */}
          {useRag && retrievedDocs.length > 0 && (
            <Grid item xs={12} md={4}>
              <Paper sx={{ p: 3 }}>
                <Typography variant="h6" gutterBottom>
                  <Search sx={{ mr: 1, verticalAlign: 'middle' }} />
                  Retrieved Documents
                </Typography>
                
                {retrievedDocs.slice(0, 5).map((doc, index) => (
                  <Card key={index} sx={{ mb: 2 }}>
                    <CardContent sx={{ pb: 1 }}>
                      <Box sx={{ mb: 1 }}>
                        <Chip
                          label={`Score: ${(doc.relevance_score || 0).toFixed(3)}`}
                          size="small"
                          color={doc.relevance_score > 0.7 ? 'success' : 'default'}
                        />
                      </Box>
                      
                      <Typography variant="body2" sx={{ mb: 1 }}>
                        {doc.content?.substring(0, 150)}...
                      </Typography>
                      
                      <Typography variant="caption" color="text.secondary">
                        Source: {doc.source || 'Unknown'}
                      </Typography>
                    </CardContent>
                  </Card>
                ))}
              </Paper>
            </Grid>
          )}
        </Grid>
      )}
    </Box>
  );
};

export default QueryInterface;
