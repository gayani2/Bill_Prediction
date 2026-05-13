/**
 * errors.js — Application error helpers.
 *
 * Operational errors (expected failures) are flagged with isOperational=true
 * so the global error handler can distinguish them from programming bugs.
 */

export class AppError extends Error {
    constructor(message, statusCode) {
        super(message);
        this.statusCode = statusCode;
        this.isOperational = true;
        Error.captureStackTrace(this, this.constructor);
    }
}

/**
 * Factory shorthand so callers don't need to import the class.
 * @param {string} message
 * @param {number} statusCode
 * @returns {AppError}
 */
export const createAppError = (message, statusCode) => new AppError(message, statusCode);
