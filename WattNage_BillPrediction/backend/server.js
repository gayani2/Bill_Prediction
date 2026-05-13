/**
 * server.js — WattNage Bill Prediction Backend
 * ─────────────────────────────────────────────────────────────
 * This is your existing server.js TRIMMED to run only the bill
 * prediction feature. All other routes (admin, staff, reports,
 * analytics, notifications, device) are removed so this starts
 * cleanly with just:
 *
 *   POST  /api/bill/run-pipeline
 *   GET   /api/bill/pipeline-status
 *   GET   /api/bill/predictions
 *   GET   /health
 *
 * When you are ready to use this inside your FULL server, just
 * copy billRoutes, billController, billMlClient back in —
 * they are already wired in your original server.js.
 */

import 'dotenv/config';
import express      from 'express';
import mongoose     from 'mongoose';
import cookieParser from 'cookie-parser';
import helmet       from 'helmet';
import cors         from 'cors';
import hpp          from 'hpp';

import connectDB    from './config/database.js';
import billRoutes   from './routes/billRoutes.js';

import { errorHandler, notFound } from './middleware/errorHandler.js';
import { generalLimiter }         from './middleware/rateLimiter.js';
import { protect, requireEmailVerification } from './middleware/auth.js';

// ── Required environment variables ───────────────────────────
const REQUIRED_ENV = [
    'JWT_ACCESS_SECRET',
    'JWT_REFRESH_SECRET',
    'JWT_EMAIL_SECRET',
    'MONGODB_URI',
    'BILL_ML_API_URL',
    'BILL_ML_API_KEY',
    'BILL_ML_INTERNAL_SECRET',
];

const missingEnv = REQUIRED_ENV.filter((k) => !process.env[k]);
if (missingEnv.length > 0) {
    console.error(`❌ Missing required environment variables: ${missingEnv.join(', ')}`);
    process.exit(1);
}

// ── Connect to MongoDB ────────────────────────────────────────
connectDB();

// ── Express app setup ─────────────────────────────────────────
const app = express();

app.use(helmet({ crossOriginEmbedderPolicy: false }));
app.set('trust proxy', 1);

// CORS — allow your React frontend origin
const ALLOWED_ORIGINS = (process.env.FRONTEND_URL || 'http://localhost:5173')
    .split(',')
    .map((o) => o.trim());

app.use(cors({
    origin: (origin, callback) => {
        if (!origin || ALLOWED_ORIGINS.includes(origin)) callback(null, true);
        else callback(new Error(`CORS: origin '${origin}' not allowed`));
    },
    credentials: true,
    optionsSuccessStatus: 200,
}));

app.use(express.json({ limit: '100kb' }));
app.use(express.urlencoded({ extended: true, limit: '100kb' }));
app.use(cookieParser());
app.use(hpp());
app.use('/api', generalLimiter);

// ── Health check ──────────────────────────────────────────────
app.get('/health', (req, res) => {
    res.status(200).json({
        success:   true,
        message:   'WattNage bill server is running',
        timestamp: new Date().toISOString(),
    });
});

// ── Bill prediction routes ────────────────────────────────────
// Endpoints:
//   POST /api/bill/run-pipeline      — trigger ML pipeline
//   GET  /api/bill/pipeline-status   — poll status
//   GET  /api/bill/predictions       — get result
app.use('/api/bill', billRoutes);

// ── Error handlers ────────────────────────────────────────────
app.use(notFound);
app.use(errorHandler);

// ── Start server ──────────────────────────────────────────────
const PORT = process.env.PORT || 5000;
const server = app.listen(PORT, () => {
    console.log(`🚀 Bill prediction server running on port ${PORT}`);
    console.log(`   Health:      http://localhost:${PORT}/health`);
    console.log(`   Run pipeline: POST http://localhost:${PORT}/api/bill/run-pipeline`);
    console.log(`   Get result:   GET  http://localhost:${PORT}/api/bill/predictions`);
});

process.on('unhandledRejection', (err) => {
    console.error('❌ UNHANDLED REJECTION:', err.name, err.message);
    server.close(() => process.exit(1));
});

process.on('uncaughtException', (err) => {
    console.error('❌ UNCAUGHT EXCEPTION:', err.name, err.message);
    process.exit(1);
});

export default app;