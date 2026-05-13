/**
 * middleware/auth.js
 * ─────────────────────────────────────────────────────────────
 * protect                  — verifies JWT, attaches full req.user
 * requireEmailVerification — blocks unverified users
 *
 * The billController reads req.user.deviceId — this only works
 * because protect() does a FULL User.findById() DB lookup, which
 * returns the user document including deviceId and lastBilledDate.
 * It does NOT just decode the JWT payload (which might be stale).
 */

import jwt  from 'jsonwebtoken';
import User from '../models/User.js';

// ── protect ───────────────────────────────────────────────────
export const protect = async (req, res, next) => {
    let token;

    // Accept token from Authorization header OR cookie
    if (req.headers.authorization?.startsWith('Bearer ')) {
        token = req.headers.authorization.split(' ')[1];
    } else if (req.cookies?.accessToken) {
        token = req.cookies.accessToken;
    }

    if (!token) {
        return res.status(401).json({
            success: false,
            message: 'Not authenticated. Please log in.',
        });
    }

    try {
        // Verify and decode the JWT
        const decoded = jwt.verify(token, process.env.JWT_ACCESS_SECRET);

        // Always do a fresh DB lookup — this is what makes req.user.deviceId work.
        // JWT payload may not include deviceId (it was set by staff after token issued).
        const user = await User.findById(decoded.id).select(
            '+deviceId +lastBilledDate +isEmailVerified +role +loginAttempts +lockUntil'
        );

        if (!user) {
            return res.status(401).json({
                success: false,
                message: 'User no longer exists.',
            });
        }

        // Check account lock
        if (user.lockUntil && user.lockUntil > Date.now()) {
            return res.status(423).json({
                success: false,
                message: 'Account temporarily locked. Try again later.',
            });
        }

        req.user = user;
        next();
    } catch (err) {
        if (err.name === 'TokenExpiredError') {
            return res.status(401).json({
                success: false,
                message: 'Session expired. Please log in again.',
            });
        }
        return res.status(401).json({
            success: false,
            message: 'Invalid token. Please log in again.',
        });
    }
};

// ── requireEmailVerification ──────────────────────────────────
export const requireEmailVerification = (req, res, next) => {
    if (!req.user?.isEmailVerified) {
        return res.status(403).json({
            success: false,
            message: 'Please verify your email address before using this feature.',
        });
    }
    next();
};

// ── authorize (role-based access) ────────────────────────────
export const authorize = (...roles) => (req, res, next) => {
    if (!roles.includes(req.user?.role)) {
        return res.status(403).json({
            success: false,
            message: `Access denied. Required role: ${roles.join(' or ')}.`,
        });
    }
    next();
};