/**
 * models/User.js
 * Mongoose User model — only the fields needed by the bill prediction feature.
 * The protect middleware does User.findById(decoded.id) to attach req.user.
 * The billController then reads req.user.deviceId and checks req.user.role.
 */
import mongoose from 'mongoose';
import bcrypt   from 'bcryptjs';

const userSchema = new mongoose.Schema(
    {
        name:              { type: String, required: true, trim: true },
        email:             { type: String, required: true, unique: true, lowercase: true, trim: true },
        password:          { type: String, select: false },
        role:              { type: String, enum: ['user', 'staff', 'admin'], default: 'user' },

        // ── Device assignment (set by staff panel) ────────────
        // The bill prediction pipeline reads BOTH of these fields.
        // If either is missing the pipeline returns "no device linked".
        deviceId:          { type: String, default: null },
        lastBilledDate:    { type: Date,   default: null },

        // ── Email verification ─────────────────────────────────
        isEmailVerified:   { type: Boolean, default: false },
        emailVerifyToken:  { type: String,  select: false },
        emailVerifyExpire: { type: Date,    select: false },

        // ── Password reset ─────────────────────────────────────
        resetPasswordToken:  { type: String, select: false },
        resetPasswordExpire: { type: Date,   select: false },

        // ── Login protection ───────────────────────────────────
        loginAttempts: { type: Number, default: 0 },
        lockUntil:     { type: Date,   default: null },

        // ── Google OAuth ───────────────────────────────────────
        googleId: { type: String, default: null },
    },
    { timestamps: true }
);

// Hash password before saving
userSchema.pre('save', async function (next) {
    if (!this.isModified('password') || !this.password) return next();
    const salt = await bcrypt.genSalt(parseInt(process.env.BCRYPT_SALT_ROUNDS) || 12);
    this.password = await bcrypt.hash(this.password, salt);
    next();
});

// Compare entered password with stored hash
userSchema.methods.matchPassword = async function (enteredPassword) {
    if (!this.password) return false;
    return await bcrypt.compare(enteredPassword, this.password);
};

const User = mongoose.model('User', userSchema);
export default User;