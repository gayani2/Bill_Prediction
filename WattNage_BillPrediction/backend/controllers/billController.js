

import { callBillMLApi } from '../utils/billMlClient.js';
import { asyncHandler }  from '../middleware/errorHandler.js';

// ─────────────────────────────────────────────────────────────
// POST /api/bill/run-pipeline
// ─────────────────────────────────────────────────────────────
export const runPipeline = asyncHandler(async (req, res) => {
    const { deviceId } = req.user;

    if (!deviceId) {
        return res.status(404).json({
            success: false,
            message: 'No IoT device is linked to your account yet. Please contact support.',
        });
    }

    const data = await callBillMLApi(`/run-pipeline/${deviceId}`, 'POST');

    res.status(200).json({
        success: true,
        message: data.message || 'Pipeline started.',
        status:  data.status  || 'running',
        pollUrl: `/api/bill/pipeline-status`,
    });
});

// ─────────────────────────────────────────────────────────────
// GET /api/bill/pipeline-status
// ─────────────────────────────────────────────────────────────
export const getPipelineStatus = asyncHandler(async (req, res) => {
    const { deviceId } = req.user;

    if (!deviceId) {
        return res.status(404).json({
            success: false,
            message: 'No IoT device is linked to your account yet.',
        });
    }

    const data = await callBillMLApi(`/pipeline-status/${deviceId}`, 'GET');

    res.status(200).json(data);
});

// ─────────────────────────────────────────────────────────────
// GET /api/bill/predictions
// ─────────────────────────────────────────────────────────────
export const getPrediction = asyncHandler(async (req, res) => {
    const { deviceId } = req.user;

    if (!deviceId) {
        return res.status(404).json({
            success: false,
            message: 'No IoT device is linked to your account yet.',
        });
    }

    const data = await callBillMLApi(`/api/predictions/${deviceId}`, 'GET');

    res.status(200).json(data);
});