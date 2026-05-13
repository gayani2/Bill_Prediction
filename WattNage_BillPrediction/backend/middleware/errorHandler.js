/**
 * middleware/errorHandler.js
 * Global error handler and 404 handler
 */

// ── asyncHandler — wraps async route handlers ─────────────────
export const asyncHandler = (fn) => (req, res, next) =>
    Promise.resolve(fn(req, res, next)).catch(next);

// ── createAppError — creates a structured operational error ───
export const createAppError = (message, statusCode) => {
    const err = new Error(message);
    err.statusCode   = statusCode;
    err.isOperational = true;
    return err;
};

// ── notFound — 404 handler ────────────────────────────────────
export const notFound = (req, res, next) => {
    const err = new Error(`Route not found: ${req.originalUrl}`);
    err.statusCode = 404;
    next(err);
};

// ── errorHandler — global error handler ──────────────────────
export const errorHandler = (err, req, res, next) => {
    let statusCode = err.statusCode || 500;
    let message    = err.message    || 'Internal Server Error';

    // Mongoose bad ObjectId
    if (err.name === 'CastError') {
        statusCode = 400;
        message    = 'Invalid ID format';
    }

    // Mongoose duplicate key
    if (err.code === 11000) {
        statusCode = 409;
        const field = Object.keys(err.keyValue || {})[0] || 'field';
        message    = `${field} already exists`;
    }

    // Mongoose validation error
    if (err.name === 'ValidationError') {
        statusCode = 400;
        message    = Object.values(err.errors).map((e) => e.message).join(', ');
    }

    // JWT errors
    if (err.name === 'JsonWebTokenError')  { statusCode = 401; message = 'Invalid token'; }
    if (err.name === 'TokenExpiredError')  { statusCode = 401; message = 'Token expired'; }

    // Don't leak stack traces in production
    const stack = process.env.NODE_ENV === 'development' ? err.stack : undefined;

    res.status(statusCode).json({
        success: false,
        message,
        ...(stack && { stack }),
    });
};