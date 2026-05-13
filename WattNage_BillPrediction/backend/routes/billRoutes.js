import express from 'express';
import { runPipeline, getPipelineStatus, getPrediction } from '../controllers/billController.js';
import { protect, requireEmailVerification } from '../middleware/auth.js';
import { billLimiter, pipelineLimiter } from '../middleware/rateLimiter.js';

const router = express.Router();

// Auth middleware applied to all bill routes
router.use(protect);
router.use(requireEmailVerification);

router.post('/run-pipeline',   pipelineLimiter, runPipeline);
router.get('/pipeline-status', billLimiter,     getPipelineStatus);
router.get('/predictions',     billLimiter,     getPrediction);

export default router;