/**
 * HOW_TO_REGISTER_ROUTES.js
 * ─────────────────────────────────────────────────────────────
 * This is NOT a standalone file — it shows you EXACTLY what
 * lines to add to your existing backend server/app entry file
 * (usually app.js, server.js, or index.js).
 *
 * Find the section where your other routes are registered
 * (e.g. app.use('/api/auth', authRoutes)) and ADD the
 * highlighted lines below near the end of that section.
 * ─────────────────────────────────────────────────────────────
 */

// ── ADD this import at the top of your app.js / server.js ──
import billRoutes from './routes/billRoutes.js';

// ── ADD this line where you register other routes ──
// (after your auth middleware and other route registrations)
app.use('/api/bill', billRoutes);

/*
 After adding these two lines, the following endpoints become active:

   POST  /api/bill/run-pipeline      — triggers the ML pipeline
   GET   /api/bill/pipeline-status   — polls whether pipeline is done
   GET   /api/bill/predictions       — fetches the prediction result

 All three endpoints require:
   1. A valid JWT in the Authorization header (enforced by `protect` middleware)
   2. Verified email (enforced by `requireEmailVerification` middleware)
   3. The user document in MongoDB must have: deviceId and lastBilledDate set
*/
