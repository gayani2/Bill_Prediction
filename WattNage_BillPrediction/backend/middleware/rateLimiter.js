/**
 * middleware/rateLimiter.js
 * All rate limiters used by the bill prediction server
 */
import rateLimit from 'express-rate-limit';

// ── generalLimiter — applied to all /api/* routes ─────────────
// 100 requests per 15 minutes per IP
export const generalLimiter = rateLimit({
    windowMs:        parseInt(process.env.RATE_LIMIT_WINDOW_MS) || 15 * 60 * 1000,
    max:             parseInt(process.env.RATE_LIMIT_MAX_REQUESTS) || 100,
    standardHeaders: true,
    legacyHeaders:   false,
    message: {
        success: false,
        message: 'Too many requests. Please slow down and try again later.',
    },
});

// ── billLimiter — applied to GET /pipeline-status and /predictions ──
// 30 requests per minute (frontend polls every 4 seconds during pipeline run)
export const billLimiter = rateLimit({
    windowMs:        1 * 60 * 1000,
    max:             30,
    standardHeaders: true,
    legacyHeaders:   false,
    message: {
        success: false,
        message: 'Too many bill requests. Please wait a moment.',
    },
});

// ── pipelineLimiter — applied to POST /run-pipeline ──────────
// 5 triggers per minute (pipeline is expensive — CPU + DB)
export const pipelineLimiter = rateLimit({
    windowMs:        1 * 60 * 1000,
    max:             5,
    standardHeaders: true,
    legacyHeaders:   false,
    message: {
        success: false,
        message: 'Pipeline trigger limit reached. Please wait before trying again.',
    },
});