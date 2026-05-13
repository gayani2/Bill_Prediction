/**
 * routes/authRoutes.js  (updated — complete-profile route added)
 *
 * New route:
 *   PUT /api/auth/complete-profile → save phone/address/city/postalCode/location
 *                                    for Google OAuth users after first sign-in
 */

import express from 'express';
import {
    register,
    login,
    logout,
    refreshToken,
    verifyEmail,
    resendVerificationEmail,
    forgotPassword,
    resetPassword,
    getMe,
    updatePassword,
    updateProfile,
    getActiveSessions,
    revokeSession,
    getPreferences,
    updatePreferences,
    completeProfile,          // NEW
} from '../controllers/authController.js';
import {
    googleRedirect,
    googleCallback,
    unlinkGoogle,
} from '../controllers/googleAuthController.js';
import { protect } from '../middleware/auth.js';
import {
    validateRegister,
    validateLogin,
    validateForgotPassword,
    validateResetPassword,
    validateUpdatePassword,
    validateUpdateProfile,
    validateUpdatePreferences,
} from '../middleware/validation.js';
import {
    authLimiter,
    passwordResetLimiter,
    emailVerificationLimiter,
    createAccountLimiter,
    refreshTokenLimiter,
    googleAuthLimiter,
} from '../middleware/rateLimiter.js';

const router = express.Router();

// ── Public routes ──────────────────────────────────────────────
router.post('/register', createAccountLimiter, validateRegister, register);
router.post('/login', authLimiter, validateLogin, login);
router.post('/refresh-token', refreshTokenLimiter, refreshToken);

router.get('/verify-email/:token', verifyEmail);
router.post('/resend-verification', emailVerificationLimiter, resendVerificationEmail);
router.post('/forgot-password', passwordResetLimiter, validateForgotPassword, forgotPassword);
router.post('/reset-password/:token', passwordResetLimiter, validateResetPassword, resetPassword);

// ── Google OAuth routes (public — no access token needed) ─────
router.get('/google', googleAuthLimiter, googleRedirect);
router.get('/google/callback', googleAuthLimiter, googleCallback);

// ── Protected routes (require valid access token) ─────────────
router.use(protect);

router.get('/me', getMe);
router.post('/logout', logout);
router.put('/update-password', validateUpdatePassword, updatePassword);
router.put('/update-profile', validateUpdateProfile, updateProfile);
router.get('/sessions', getActiveSessions);
router.delete('/sessions/:index', revokeSession);

// ── Preferences ───────────────────────────────────────────────
router.get('/preferences', getPreferences);
router.put('/preferences', validateUpdatePreferences, updatePreferences);

// ── Google unlink (protected) ─────────────────────────────────
router.delete('/google/unlink', unlinkGoogle);

// ── Complete profile after Google OAuth sign-up (NEW) ─────────
// No extra validation middleware — fields are all optional.
// The controller validates coordinate ranges itself.
router.put('/complete-profile', completeProfile);

export default router;