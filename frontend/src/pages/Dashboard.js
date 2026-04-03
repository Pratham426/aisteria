import React, { useState, useEffect } from 'react';
import {
  Grid,
  Card,
  CardContent,
  Typography,
  Box,
  Paper,
  LinearProgress,
  Alert,
  Chip,
  List,
  ListItem,
  ListItemText,
  Divider,
} from '@mui/material';
import {
  HealthAndSafety,
  Speed,
  Memory,
  CheckCircle,
  Warning,
  Error,
  TrendingUp,
  Assessment,
} from '@mui/icons-material';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { apiService } from '../services/api';

const Dashboard = () => {
  const [systemStats, setSystemStats] = useState(null);
  const [healthStatus, setHealthStatus] = useState(null);
  const [verificationStats, setVerificationStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    const fetchDashboardData = async () => {
      try {
        setLoading(true);
        
        // Fetch all dashboard data in parallel
        const [healthResp, statsResp, verificationResp] = await Promise.all([
          apiService.getHealth(),
          apiService.getSystemStats(),
          apiService.getVerificationStats().catch(() => null), // This might fail if not initialized
        ]);

        setHealthStatus(healthResp.data);
        setSystemStats(statsResp.data);
        setVerificationStats(verificationResp?.data || null);
        
      } catch (err) {
        console.error('Dashboard data fetch error:', err);
        setError('Failed to load dashboard data');
      } finally {
        setLoading(false);
      }
    };

    fetchDashboardData();
    
    // Set up periodic refresh
    const interval = setInterval(fetchDashboardData, 30000); // Refresh every 30 seconds
    return () => clearInterval(interval);
  }, []);

  const getStatusColor = (status) => {
    switch (status) {
      case 'healthy': return 'success';
      case 'degraded': return 'warning';
      case 'unhealthy': return 'error';
      default: return 'default';
    }
  };

  const getStatusIcon = (status) => {
    switch (status) {
      case 'healthy': return <CheckCircle color="success" />;
      case 'degraded': return <Warning color="warning" />;
      case 'unhealthy': return <Error color="error" />;
      default: return <HealthAndSafety />;
    }
  };

  // Mock performance data for the chart
  const performanceData = [
    { time: '00:00', responseTime: 0.8, accuracy: 0.92 },
    { time: '04:00', responseTime: 0.6, accuracy: 0.94 },
    { time: '08:00', responseTime: 0.9, accuracy: 0.91 },
    { time: '12:00', responseTime: 1.1, accuracy: 0.89 },
    { time: '16:00', responseTime: 0.7, accuracy: 0.93 },
    { time: '20:00', responseTime: 0.5, accuracy: 0.95 },
  ];

  if (loading) {
    return (
      <Box display="flex" justifyContent="center" alignItems="center" minHeight="400px">
        <Typography>Loading dashboard...</Typography>
      </Box>
    );
  }

  if (error) {
    return (
      <Alert severity="error" sx={{ mb: 2 }}>
        {error}
      </Alert>
    );
  }

  return (
    <Box sx={{ flexGrow: 1 }}>
      <Typography variant="h4" gutterBottom sx={{ fontWeight: 600 }}>
        MedGuard Dashboard
      </Typography>
      
      <Typography variant="body1" color="text.secondary" sx={{ mb: 3 }}>
        Real-time monitoring of the Clinical AI Verification System
      </Typography>

      {/* Status Cards */}
      <Grid container spacing={3} sx={{ mb: 4 }}>
        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent>
              <Box display="flex" alignItems="center" mb={1}>
                {getStatusIcon(healthStatus?.status)}
                <Typography variant="h6" sx={{ ml: 1 }}>
                  System Status
                </Typography>
              </Box>
              <Chip
                label={healthStatus?.status || 'Unknown'}
                color={getStatusColor(healthStatus?.status)}
                size="small"
              />
              <Typography variant="body2" color="text.secondary" sx={{ mt: 1 }}>
                Uptime: {Math.floor(healthStatus?.uptime || 0)}s
              </Typography>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent>
              <Box display="flex" alignItems="center" mb={1}>
                <Memory color="primary" />
                <Typography variant="h6" sx={{ ml: 1 }}>
                  Vector DB
                </Typography>
              </Box>
              <Typography variant="h4" color="primary">
                {systemStats?.vector_database?.document_count || 0}
              </Typography>
              <Typography variant="body2" color="text.secondary">
                Documents
              </Typography>
              <Chip
                label={systemStats?.vector_database?.status || 'Unknown'}
                color={systemStats?.vector_database?.status === 'healthy' ? 'success' : 'default'}
                size="small"
                sx={{ mt: 1 }}
              />
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent>
              <Box display="flex" alignItems="center" mb={1}>
                <Speed color="secondary" />
                <Typography variant="h6" sx={{ ml: 1 }}>
                  LLM Model
                </Typography>
              </Box>
              <Typography variant="body2" noWrap>
                {systemStats?.llm_service?.model || 'Unknown'}
              </Typography>
              <Chip
                label={systemStats?.llm_service?.status || 'Unknown'}
                color={systemStats?.llm_service?.status === 'healthy' ? 'success' : 'error'}
                size="small"
                sx={{ mt: 1 }}
              />
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent>
              <Box display="flex" alignItems="center" mb={1}>
                <Assessment color="info" />
                <Typography variant="h6" sx={{ ml: 1 }}>
                  Verification
                </Typography>
              </Box>
              <Typography variant="h4" color="info.main">
                {verificationStats?.verification_thresholds?.similarity_threshold || 0.7}
              </Typography>
              <Typography variant="body2" color="text.secondary">
                Similarity Threshold
              </Typography>
            </CardContent>
          </Card>
        </Grid>
      </Grid>

      {/* Performance Chart and System Details */}
      <Grid container spacing={3}>
        <Grid item xs={12} md={8}>
          <Paper sx={{ p: 3 }}>
            <Typography variant="h6" gutterBottom>
              <TrendingUp sx={{ mr: 1, verticalAlign: 'middle' }} />
              Performance Metrics
            </Typography>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={performanceData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="time" />
                <YAxis yAxisId="left" />
                <YAxis yAxisId="right" orientation="right" />
                <Tooltip />
                <Line
                  yAxisId="left"
                  type="monotone"
                  dataKey="responseTime"
                  stroke="#8884d8"
                  name="Response Time (s)"
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="accuracy"
                  stroke="#82ca9d"
                  name="Accuracy"
                />
              </LineChart>
            </ResponsiveContainer>
          </Paper>
        </Grid>

        <Grid item xs={12} md={4}>
          <Paper sx={{ p: 3 }}>
            <Typography variant="h6" gutterBottom>
              System Information
            </Typography>
            <List dense>
              <ListItem>
                <ListItemText
                  primary="API Version"
                  secondary={systemStats?.api_version || '1.0.0'}
                />
              </ListItem>
              <Divider />
              <ListItem>
                <ListItemText
                  primary="Environment"
                  secondary={systemStats?.environment || 'Unknown'}
                />
              </ListItem>
              <Divider />
              <ListItem>
                <ListItemText
                  primary="Vector DB Type"
                  secondary={systemStats?.vector_database?.type || 'Unknown'}
                />
              </ListItem>
              <Divider />
              <ListItem>
                <ListItemText
                  primary="Embedding Dimension"
                  secondary={systemStats?.vector_database?.embedding_dimension || 'Unknown'}
                />
              </ListItem>
            </List>
          </Paper>
        </Grid>
      </Grid>

      {/* Recent Activity */}
      <Grid item xs={12} sx={{ mt: 3 }}>
        <Paper sx={{ p: 3 }}>
          <Typography variant="h6" gutterBottom>
            Recent Verification Activity
          </Typography>
          <Typography variant="body2" color="text.secondary">
            No recent activity to display. Start by submitting a clinical query for verification.
          </Typography>
        </Paper>
      </Grid>
    </Box>
  );
};

export default Dashboard;
