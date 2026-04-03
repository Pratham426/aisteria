import React, { useState } from 'react';
import {
  Paper,
  Typography,
  Box,
  Grid,
  Card,
  CardContent,
  Chip,
  Alert,
  LinearProgress,
  Accordion,
  AccordionSummary,
  AccordionDetails,
  List,
  ListItem,
  ListItemText,
  Divider,
  Button,
  TextField,
} from '@mui/material';
import {
  ExpandMore,
  CheckCircle,
  Warning,
  Error,
  Search,
  Psychology,
  Assessment,
  Refresh,
} from '@mui/icons-material';
import ReactMarkdown from 'react-markdown';
import { apiService } from '../services/api';

const VerificationResults = () => {
  const [queryText, setQueryText] = useState('');
  const [responseText, setResponseText] = useState('');
  const [loading, setLoading] = useState(false);
  const [verificationResult, setVerificationResult] = useState(null);
  const [error, setError] = useState(null);

  const handleVerify = async () => {
    if (!queryText.trim() || !responseText.trim()) {
      setError('Please provide both query and response text');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      // First extract claims from the response
      const claimsResponse = await apiService.extractClaims(responseText);
      const claims = claimsResponse.data.extracted_claims;

      // Then verify the claims
      const verificationResponse = await apiService.verifyClaimsBatch(claims);
      
      setVerificationResult(verificationResponse.data);
    } catch (err) {
      console.error('Verification error:', err);
      const errorMessage = err?.response?.data?.detail || 
                           err?.message || 
                           'Failed to verify response';
      setError(errorMessage);
    } finally {
      setLoading(false);
    }
  };

  const getStatusIcon = (status) => {
    switch (status) {
      case 'verified': return <CheckCircle color="success" />;
      case 'uncertain': return <Warning color="warning" />;
      case 'hallucination': return <Error color="error" />;
      default: return <Search />;
    }
  };

  const getStatusColor = (status) => {
    switch (status) {
      case 'verified': return 'success';
      case 'uncertain': return 'warning';
      case 'hallucination': return 'error';
      default: return 'default';
    }
  };

  const exampleResponse = `Hypertension, or high blood pressure, is a common condition affecting millions worldwide. It's defined as having blood pressure consistently above 130/80 mmHg. Common risk factors include obesity, smoking, and family history. Treatment typically involves lifestyle modifications and medications such as ACE inhibitors. Regular monitoring is essential for effective management.`;

  const exampleQuery = "What is hypertension and how is it treated?";

  return (
    <Box>
      <Typography variant="h4" gutterBottom sx={{ fontWeight: 600 }}>
        Verification Results
      </Typography>
      
      <Typography variant="body1" color="text.secondary" sx={{ mb: 3 }}>
        Analyze and verify medical responses for potential hallucinations
      </Typography>

      <Grid container spacing={3}>
        {/* Input Section */}
        <Grid item xs={12} md={6}>
          <Paper sx={{ p: 3 }}>
            <Typography variant="h6" gutterBottom>
              <Search sx={{ mr: 1, verticalAlign: 'middle' }} />
              Clinical Query
            </Typography>
            
            <TextField
              fullWidth
              multiline
              rows={3}
              label="Original Query"
              placeholder="Enter the original medical question..."
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              disabled={loading}
              sx={{ mb: 2 }}
            />

            <Button
              variant="outlined"
              size="small"
              onClick={() => setQueryText(exampleQuery)}
              disabled={loading}
            >
              Use Example
            </Button>
          </Paper>
        </Grid>

        <Grid item xs={12} md={6}>
          <Paper sx={{ p: 3 }}>
            <Typography variant="h6" gutterBottom>
              <Psychology sx={{ mr: 1, verticalAlign: 'middle' }} />
              AI Response
            </Typography>
            
            <TextField
              fullWidth
              multiline
              rows={3}
              label="AI-Generated Response"
              placeholder="Paste the AI-generated medical response..."
              value={responseText}
              onChange={(e) => setResponseText(e.target.value)}
              disabled={loading}
              sx={{ mb: 2 }}
            />

            <Button
              variant="outlined"
              size="small"
              onClick={() => setResponseText(exampleResponse)}
              disabled={loading}
            >
              Use Example
            </Button>
          </Paper>
        </Grid>

        <Grid item xs={12}>
          <Box textAlign="center">
            <Button
              variant="contained"
              size="large"
              startIcon={<Assessment />}
              onClick={handleVerify}
              disabled={loading || !queryText.trim() || !responseText.trim()}
            >
              {loading ? 'Analyzing...' : 'Verify Response'}
            </Button>
          </Box>
        </Grid>
      </Grid>

      {/* Error Display */}
      {error && (
        <Alert severity="error" sx={{ mt: 3 }}>
          {typeof error === 'string' ? error : error?.message || 'An error occurred'}
        </Alert>
      )}

      {/* Loading State */}
      {loading && (
        <Paper sx={{ p: 3, mt: 3, textAlign: 'center' }}>
          <LinearProgress sx={{ mb: 2 }} />
          <Typography>Analyzing response for hallucinations...</Typography>
        </Paper>
      )}

      {/* Verification Results */}
      {verificationResult && !loading && (
        <Grid container spacing={3} sx={{ mt: 3 }}>
          {/* Summary Statistics */}
          <Grid item xs={12} md={4}>
            <Paper sx={{ p: 3 }}>
              <Typography variant="h6" gutterBottom>
                Verification Summary
              </Typography>
              
              <Box sx={{ mb: 2 }}>
                <Typography variant="body2" color="text.secondary">
                  Total Claims
                </Typography>
                <Typography variant="h4">
                  {verificationResult.summary.total_claims}
                </Typography>
              </Box>

              <Grid container spacing={1}>
                <Grid item xs={6}>
                  <Box sx={{ textAlign: 'center', p: 1, bgcolor: 'success.light', borderRadius: 1 }}>
                    <Typography variant="h6" color="success.dark">
                      {verificationResult.summary.verified_claims}
                    </Typography>
                    <Typography variant="caption">Verified</Typography>
                  </Box>
                </Grid>
                <Grid item xs={6}>
                  <Box sx={{ textAlign: 'center', p: 1, bgcolor: 'warning.light', borderRadius: 1 }}>
                    <Typography variant="h6" color="warning.dark">
                      {verificationResult.summary.uncertain_claims}
                    </Typography>
                    <Typography variant="caption">Uncertain</Typography>
                  </Box>
                </Grid>
                <Grid item xs={6}>
                  <Box sx={{ textAlign: 'center', p: 1, bgcolor: 'error.light', borderRadius: 1 }}>
                    <Typography variant="h6" color="error.dark">
                      {verificationResult.summary.hallucinated_claims}
                    </Typography>
                    <Typography variant="caption">Hallucinations</Typography>
                  </Box>
                </Grid>
                <Grid item xs={6}>
                  <Box sx={{ textAlign: 'center', p: 1, bgcolor: 'grey.200', borderRadius: 1 }}>
                    <Typography variant="h6" color="text.secondary">
                      {verificationResult.summary.not_found_claims}
                    </Typography>
                    <Typography variant="caption">Not Found</Typography>
                  </Box>
                </Grid>
              </Grid>

              <Box sx={{ mt: 2 }}>
                <Typography variant="body2" color="text.secondary">
                  Hallucination Rate
                </Typography>
                <LinearProgress
                  variant="determinate"
                  value={verificationResult.summary.hallucination_rate * 100}
                  color={verificationResult.summary.hallucination_rate > 0.3 ? 'error' : 'success'}
                  sx={{ mb: 1 }}
                />
                <Typography variant="body2">
                  {(verificationResult.summary.hallucination_rate * 100).toFixed(1)}%
                </Typography>
              </Box>
            </Paper>
          </Grid>

          {/* Detailed Claim Analysis */}
          <Grid item xs={12} md={8}>
            <Paper sx={{ p: 3 }}>
              <Typography variant="h6" gutterBottom>
                Detailed Claim Analysis
              </Typography>
              
              <List>
                {verificationResult.claim_verifications.map((claim, index) => (
                  <React.Fragment key={index}>
                    <ListItem alignItems="flex-start">
                      <Box sx={{ mr: 2, mt: 1 }}>
                        {getStatusIcon(claim.status)}
                      </Box>
                      <ListItemText
                        primary={
                          <Box>
                            <Typography variant="body2" sx={{ mb: 1 }}>
                              {claim.claim}
                            </Typography>
                            <Chip
                              label={claim.status}
                              color={getStatusColor(claim.status)}
                              size="small"
                              sx={{ mr: 1 }}
                            />
                            <Chip
                              label={`Confidence: ${(claim.confidence_score * 100).toFixed(1)}%`}
                              size="small"
                              variant="outlined"
                            />
                          </Box>
                        }
                        secondary={
                          <Box sx={{ mt: 1 }}>
                            <Typography variant="caption" color="text.secondary">
                              {claim.explanation}
                            </Typography>
                            {claim.source_documents && claim.source_documents.length > 0 && (
                              <Box sx={{ mt: 1 }}>
                                <Typography variant="caption" color="primary">
                                  Sources: {claim.source_documents.slice(0, 2).join(', ')}
                                </Typography>
                              </Box>
                            )}
                          </Box>
                        }
                      />
                    </ListItem>
                    {index < verificationResult.claim_verifications.length - 1 && (
                      <Divider variant="inset" component="li" />
                    )}
                  </React.Fragment>
                ))}
              </List>
            </Paper>
          </Grid>

          {/* Medical Disclaimer */}
          <Grid item xs={12}>
            <Alert severity="warning" sx={{ mt: 2 }}>
              <Typography variant="subtitle2" gutterBottom>
                ⚠️ Medical Disclaimer
              </Typography>
              <Typography variant="body2">
                This verification system is for research and educational purposes only. 
                It is not a substitute for professional medical advice. Always consult 
                qualified healthcare providers for medical decisions.
              </Typography>
            </Alert>
          </Grid>
        </Grid>
      )}
    </Box>
  );
};

export default VerificationResults;
