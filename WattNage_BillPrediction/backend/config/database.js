/**
 * config/database.js
 * MongoDB connection using MONGODB_URI from .env
 */
import mongoose from 'mongoose';

const connectDB = async () => {
    try {
        const conn = await mongoose.connect(process.env.MONGODB_URI, {
            // These options silence deprecation warnings
            serverSelectionTimeoutMS: 10000,
            socketTimeoutMS: 45000,
            tlsAllowInvalidCertificates: true,
        });
        console.log(`✅ MongoDB connected: ${conn.connection.host}`);
    } catch (error) {
        console.error(`❌ MongoDB connection failed: ${error.message}`);
        process.exit(1);
    }
};

export default connectDB;