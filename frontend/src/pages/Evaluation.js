import React, { useState, useEffect } from 'react';
import {
  Paper,
  Typography,
  Box,
  Grid,
  Card,
  CardContent,
  Button,
  Select,
  MenuItem,
  FormControl,
  InputLabel,
  LinearProgress,
  Alert,
  List,
  ListItem,
  ListItemText,
  Divider,
  Chip,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
} from '@mui/material';
import {
  Assessment,
  PlayArrow,
  Refresh,
  Speed,
  Accuracy,
  TrendingUp,
} from '@mui/icons-material';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, BarChart, Bar } from 'recharts';
import { apiService } from '../services/api';

const Evaluation = () => {
  const [datasets, setDatasets] = useState([]);
  const [selectedDataset, setSelectedDataset] = useState('');
  const [sampleSize, setSampleSize] = useState(100);
  const [useRag, setUseRag] = useState(false);
  const [evaluationTasks, setEvaluationTasks] = useState([]);
  const [currentTask, setCurrentTask] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchDatasets();
    fetchEvaluationTasks();
    
    // Set up polling for task updates
    const interval = setInterval(fetchEvaluationTasks, 5000);
    return () => clearInterval(interval);
  }, []);

  const fetchDatasets = async () => {
    try {
      const response = await apiService.listDatasets();
      setDatasets(response.data.datasets || []);
    } catch (err) {
      console.error('Failed to fetch datasets:', err);
    }
  };

  const fetchEvaluationTasks = async () => {
    try {
      const response = await apiService.listEvaluationTasks();
      setEvaluationTasks(response.data.tasks || []);
      
      // Update current task if it exists
      if (currentTask) {
        const updatedTask = response.data.tasks.find(t => t.task_id === currentTask.task_id);
        if (updatedTask) {
          setCurrentTask(updatedTask);
        }
      }
    } catch (err) {
      console.error('Failed to fetch evaluation tasks:', err);
    }
  };

  const runEvaluation = async () => {
    if (!selectedDataset) {
      setError('Please select a dataset');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const response = await apiService.runEvaluation({
        dataset_name: selectedDataset,
        sample_size: sampleSize,
        use_rag: useRag,
      });

      setCurrentTask(response.data);
      
      // Start polling for this specific task
      const pollInterval = setInterval(async () => {
        try {
          const taskResponse = await apiService.getEvaluationTask(response.data.task_id);
          const task = taskResponse.data;
          setCurrentTask(task);
          
          if (task.status === 'completed' || task.status === 'failed') {
            clearInterval(pollInterval);
            fetchEvaluationTasks(); // Refresh all tasks
          }
        } catch (err) {
          console.error('Error polling task:', err);
          clearInterval(pollInterval);
        }
      }, 2000);

    } catch (err) {
      console.error('Evaluation error:', err);
      const errorMessage = err?.response?.data?.detail || 
                           err?.message || 
                           'Failed to start evaluation';
      setError(errorMessage);
    } finally {
      setLoading(false);
    }
  };

  const getStatusColor = (status) => {
    switch (status) {
      case 'completed': return 'success';
      case 'running': return 'primary';
      case 'failed': return 'error';
      default: return 'default';
    }
  };

  // Mock data for charts
  const performanceData = [
    { metric: 'Precision', value: 0.85, rag: 0.92 },
    { metric: 'Recall', value: 0.78, rag: 0.88 },
    { metric: 'F1-Score', value: 0.81, rag: 0.90 },
    { metric: 'Accuracy', value: 0.89, rag: 0.94 },
  ];

  const timeSeriesData = [
    { time: 'Week 1', precision: 0.82, recall: 0.75, f1: 0.78 },
    { time: 'Week 2', precision: 0.84, recall: 0.77, f1: 0.80 },
    { time: 'Week 3', precision: 0.85, recall: 0.78, f1: 0.81 },
    { time: 'Week 4', precision: 0.87, recall: 0.80, f1: 0.83 },
  ];

  return (
    <Box>
      <Typography variant="h4" gutterBottom sx={{ fontWeight: 600 }}>
        Model Evaluation
      </Typography>
      
      <Typography variant="body1" color="text.secondary" sx={{ mb: 3 }}>
        Evaluate hallucination detection performance on medical datasets
      </Typography>

      <Grid container spacing={3}>
        {/* Evaluation Configuration */}
        <Grid item xs={12} md={8}>
          <Paper sx={{ p: 3 }}>
            <Typography variant="h6" gutterBottom>
              <Assessment sx={{ mr: 1, verticalAlign: 'middle' }} />
              Run Evaluation
            </Typography>

            <Grid container spacing={2} sx={{ mb: 2 }}>
              <Grid item xs={12} sm={6}>
                <FormControl fullWidth>
                  <InputLabel>Dataset</InputLabel>
                  <Select
                    value={selectedDataset}
                    onChange={(e) => setSelectedDataset(e.target.value)}
                    disabled={loading}
                  >
                    {datasets.map((dataset) => (
                      <MenuItem key={dataset.name} value={dataset.name}>
                        {dataset.name} ({dataset.size} samples)
                      </MenuItem>
                    ))}
                  </Select>
                </FormControl>
              </Grid>

              <Grid item xs={12} sm={6}>
                <FormControl fullWidth>
                  <InputLabel>Sample Size</InputLabel>
                  <Select
                    value={sampleSize}
                    onChange={(e) => setSampleSize(e.target.value)}
                    disabled={loading}
                  >
                    <MenuItem value={50}>50 samples</MenuItem>
                    <MenuItem value={100}>100 samples</MenuItem>
                    <MenuItem value={200}>200 samples</MenuItem>
                    <MenuItem value={500}>500 samples</MenuItem>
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
                    <MenuItem value="standard">Standard LLM</MenuItem>
                    <MenuItem value="rag">RAG-Enhanced</MenuItem>
                  </Select>
                </FormControl>
              </Grid>
            </Grid>

            <Box display="flex" gap={2}>
              <Button
                variant="contained"
                startIcon={<PlayArrow />}
                onClick={runEvaluation}
                disabled={loading || !selectedDataset}
                size="large"
              >
                {loading ? 'Starting...' : 'Run Evaluation'}
              </Button>
              
              <Button
                variant="outlined"
                startIcon={<Refresh />}
                onClick={fetchEvaluationTasks}
                disabled={loading}
              >
                Refresh Tasks
              </Button>
            </Box>

            {error && (
              <Alert severity="error" sx={{ mt: 2 }}>
                {typeof error === 'string' ? error : error?.message || 'An error occurred'}
              </Alert>
            )}
          </Paper>
        </Grid>

        {/* Current Task Status */}
        <Grid item xs={12} md={4}>
          <Paper sx={{ p: 3 }}>
            <Typography variant="h6" gutterBottom>
              Current Task
            </Typography>
            
            {currentTask ? (
              <Box>
                <Chip
                  label={currentTask.status}
                  color={getStatusColor(currentTask.status)}
                  sx={{ mb: 2 }}
                />
                
                <Typography variant="body2" color="text.secondary" gutterBottom>
                  Task ID: {currentTask.task_id}
                </Typography>
                
                {currentTask.status === 'running' && (
                  <Box>
                    <Typography variant="body2" gutterBottom>
                      Progress: {(currentTask.progress * 100).toFixed(1)}%
                    </Typography>
                    <LinearProgress
                      variant="determinate"
                      value={currentTask.progress * 100}
                      sx={{ mb: 2 }}
                    />
                  </Box>
                )}
                
                {currentTask.status === 'completed' && currentTask.results && (
                  <Box>
                    <Typography variant="subtitle2" gutterBottom>
                      Results
                    </Typography>
                    <Typography variant="body2">
                      Precision: {currentTask.results.metrics?.precision?.toFixed(3) || 'N/A'}
                    </Typography>
                    <Typography variant="body2">
                      Recall: {currentTask.results.metrics?.recall?.toFixed(3) || 'N/A'}
                    </Typography>
                    <Typography variant="body2">
                      F1-Score: {currentTask.results.metrics?.f1_score?.toFixed(3) || 'N/A'}
                    </Typography>
                  </Box>
                )}
              </Box>
            ) : (
              <Typography variant="body2" color="text.secondary">
                No active evaluation task
              </Typography>
            )}
          </Paper>
        </Grid>
      </Grid>

      {/* Performance Charts */}
      <Grid container spacing={3} sx={{ mt: 3 }}>
        <Grid item xs={12} md={6}>
          <Paper sx={{ p: 3 }}>
            <Typography variant="h6" gutterBottom>
              <Speed sx={{ mr: 1, verticalAlign: 'middle' }} />
              Performance Metrics
            </Typography>
            <ResponsiveContainer width="100%" height={250}>
              <BarChart data={performanceData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="metric" />
                <YAxis domain={[0, 1]} />
                <Tooltip />
                <Bar dataKey="value" fill="#1976d2" name="Standard" />
                <Bar dataKey="rag" fill="#388e3c" name="RAG" />
              </BarChart>
            </ResponsiveContainer>
          </Paper>
        </Grid>

        <Grid item xs={12} md={6}>
          <Paper sx={{ p: 3 }}>
            <Typography variant="h6" gutterBottom>
              <TrendingUp sx={{ mr: 1, verticalAlign: 'middle' }} />
              Performance Trend
            </Typography>
            <ResponsiveContainer width="100%" height={250}>
              <LineChart data={timeSeriesData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="time" />
                <YAxis domain={[0.7, 0.9]} />
                <Tooltip />
                <Line type="monotone" dataKey="precision" stroke="#1976d2" name="Precision" />
                <Line type="monotone" dataKey="recall" stroke="#388e3c" name="Recall" />
                <Line type="monotone" dataKey="f1" stroke="#f57c00" name="F1-Score" />
              </LineChart>
            </ResponsiveContainer>
          </Paper>
        </Grid>
      </Grid>

      {/* Recent Evaluation Tasks */}
      <Grid item xs={12} sx={{ mt: 3 }}>
        <Paper sx={{ p: 3 }}>
          <Typography variant="h6" gutterBottom>
            Recent Evaluation Tasks
          </Typography>
          
          {evaluationTasks.length > 0 ? (
            <TableContainer>
              <Table>
                <TableHead>
                  <TableRow>
                    <TableCell>Task ID</TableCell>
                    <TableCell>Dataset</TableCell>
                    <TableCell>Status</TableCell>
                    <TableCell>Progress</TableCell>
                    <TableCell>Results</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {evaluationTasks.slice(0, 10).map((task) => (
                    <TableRow key={task.task_id}>
                      <TableCell>
                        <Typography variant="body2" sx={{ fontFamily: 'monospace' }}>
                          {task.task_id.substring(0, 8)}...
                        </Typography>
                      </TableCell>
                      <TableCell>
                        <Typography variant="body2">
                          {task.results?.dataset_name || 'Unknown'}
                        </Typography>
                      </TableCell>
                      <TableCell>
                        <Chip
                          label={task.status}
                          color={getStatusColor(task.status)}
                          size="small"
                        />
                      </TableCell>
                      <TableCell>
                        {task.status === 'running' ? (
                          <Box sx={{ width: 100 }}>
                            <LinearProgress
                              variant="determinate"
                              value={task.progress * 100}
                            />
                            <Typography variant="caption">
                              {(task.progress * 100).toFixed(1)}%
                            </Typography>
                          </Box>
                        ) : (
                          <Typography variant="body2">-</Typography>
                        )}
                      </TableCell>
                      <TableCell>
                        {task.status === 'completed' && task.results?.metrics ? (
                          <Typography variant="body2">
                            F1: {task.results.metrics.f1_score?.toFixed(3)}
                          </Typography>
                        ) : (
                          <Typography variant="body2" color="text.secondary">
                            {task.status === 'failed' ? 'Failed' : 'Pending'}
                          </Typography>
                        )}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </TableContainer>
          ) : (
            <Typography variant="body2" color="text.secondary">
              No evaluation tasks found. Run an evaluation to see results here.
            </Typography>
          )}
        </Paper>
      </Grid>
    </Box>
  );
};

export default Evaluation;
