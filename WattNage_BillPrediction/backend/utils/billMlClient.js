/**
 * billMlClient.js
 * ─────────────────────────────────────────────────────────────
 * Secure server-to-server HTTP client for the Bill Prediction
 * Python API (port 8001).
 *
 * Mirrors mlClient.js exactly — same security model, same retry
 * logic, same error normalisation — but reads its own separate
 * env vars so the two ML services are completely independent.
 *
 * Env vars required (add to Node.js .env):
 *   BILL_ML_API_URL         e.g. http://127.0.0.1:8001
 *   BILL_ML_API_KEY         ≥32 char hex — matches Python API_KEY
 *   BILL_ML_INTERNAL_SECRET ≥32 char hex — matches Python INTERNAL_SECRET
 *
 * The anomaly detection env vars (ML_API_URL, ML_API_KEY,
 * ML_INTERNAL_SECRET) are NOT touched — that service is unchanged.
 *
 * FIX — Bug 1 (shared AbortController):
 *   Previously a single AbortController and its setTimeout were
 *   created ONCE before the retry loop.  On the first failed
 *   attempt the retry delay (500 ms) could expire while the
 *   timeout was still ticking, so the second fetch received an
 *   already-signalled (or imminently-aborting) controller and
 *   was cancelled before it ever hit the network.
 *
 *   Fix: a fresh AbortController + clearTimeout pair is created
 *   at the TOP of every loop iteration.  Each attempt gets its
 *   own independent BILL_ML_TIMEOUT_MS window.  The controller
 *   is always cleared in both the success path and every catch
 *   branch so no timer leaks between retries.
 */

import { createAppError } from './errors.js';

const BILL_ML_API_URL         = process.env.BILL_ML_API_URL;
const BILL_ML_API_KEY         = process.env.BILL_ML_API_KEY;
const BILL_ML_INTERNAL_SECRET = process.env.BILL_ML_INTERNAL_SECRET;
const BILL_ML_TIMEOUT_MS      = parseInt(process.env.BILL_ML_TIMEOUT_MS) || 20_000;
const BILL_ML_MAX_RETRIES     = 2;

if (!BILL_ML_API_URL || !BILL_ML_API_KEY || !BILL_ML_INTERNAL_SECRET) {
    throw new Error(
        'Missing required environment variables: ' +
        'BILL_ML_API_URL, BILL_ML_API_KEY, BILL_ML_INTERNAL_SECRET. ' +
        'Add them to your Node.js .env file.'
    );
}

const BASE_URL = BILL_ML_API_URL.replace(/\/+$/, '');

/**
 * Make an authenticated request to the Bill Prediction Python API.
 *
 * @param {string}      path   - e.g. '/run-pipeline/000000000000'
 * @param {string}      method - 'GET' | 'POST'
 * @param {object|null} body   - JSON body for POST requests
 * @returns {Promise<object>} Parsed JSON response
 * @throws  AppError with a customer-safe message
 */
export const callBillMLApi = async (path, method = 'GET', body = null) => {
    const url = `${BASE_URL}${path}`;

    let lastError;

    for (let attempt = 1; attempt <= BILL_ML_MAX_RETRIES; attempt++) {
        // ── BUG FIX: create a fresh controller + timer for EVERY attempt ──
        // The old code created one controller before the loop, so after the
        // first attempt's retry delay the second fetch was handed a controller
        // that was either already aborted or about to be aborted — silently
        // killing every retry.  Each attempt now has its own independent
        // BILL_ML_TIMEOUT_MS window.
        const controller = new AbortController();
        const timeoutId  = setTimeout(() => controller.abort(), BILL_ML_TIMEOUT_MS);

        try {
            const options = {
                method,
                headers: {
                    'Content-Type':      'application/json',
                    'X-API-Key':         BILL_ML_API_KEY,
                    'X-Internal-Secret': BILL_ML_INTERNAL_SECRET,
                    'X-Request-Source':  'nodejs-gateway',
                },
                signal: controller.signal,
            };

            if (body && method !== 'GET') {
                options.body = JSON.stringify(body);
            }

            const response = await fetch(url, options);
            clearTimeout(timeoutId); // ← cancel timer immediately on any response

            let responseData;
            try {
                responseData = await response.json();
            } catch {
                responseData = { detail: 'Bill ML API returned a non-JSON response.' };
            }

            if (response.ok) return responseData;

            const statusCode = response.status;

            // ── Non-retryable client errors — throw immediately ──
            if (statusCode === 404) {
                throw createAppError(
                    'No bill prediction found for your device yet. Run the pipeline first.',
                    404
                );
            }
            if (statusCode === 409) {
                throw createAppError(
                    'A bill prediction is already running for your device. Please wait.',
                    409
                );
            }
            if (statusCode === 401 || statusCode === 403) {
                console.error('[billMlClient] Auth failure:', responseData);
                throw createAppError('Internal service error. Please try again later.', 500);
            }
            if (statusCode === 429) {
                throw createAppError('Service is busy. Please try again in a moment.', 429);
            }

            // ── 5xx errors — retry if attempts remain ──
            lastError = createAppError(
                responseData?.detail || 'Bill ML service returned an unexpected error.',
                statusCode >= 500 ? 502 : statusCode
            );

            if (attempt < BILL_ML_MAX_RETRIES && statusCode >= 500) {
                await new Promise((r) => setTimeout(r, attempt * 500));
                continue; // fresh controller created at top of next iteration
            }

            throw lastError;

        } catch (err) {
            clearTimeout(timeoutId); // ← always cancel timer before leaving this attempt

            if (err.name === 'AbortError') {
                throw createAppError(
                    'The bill prediction service did not respond in time. Please try again.',
                    504
                );
            }

            if (err.isOperational) throw err;

            lastError = err;

            if (attempt < BILL_ML_MAX_RETRIES) {
                await new Promise((r) => setTimeout(r, attempt * 500));
                continue; // fresh controller created at top of next iteration
            }

            console.error('[billMlClient] Unhandled error:', err.message);
            throw createAppError(
                'Unable to reach the bill prediction service. Please try again later.',
                502
            );
        }
    }

    throw lastError;
};