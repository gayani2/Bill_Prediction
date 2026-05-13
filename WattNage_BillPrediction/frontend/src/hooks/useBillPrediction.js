/**
 * useBillPrediction.js  (fixed — mirrors useAnomalyNotifications pattern)
 * ─────────────────────────────────────────────────────────────
 * ROOT CAUSE OF THE BUG:
 *   The original hook read user.deviceId from AuthContext to build
 *   URL paths like /api/bill/run-pipeline/${deviceId}. If the JWT
 *   or getMe response doesn't include deviceId, the hook sees
 *   null and shows "No device linked" even though the device IS
 *   assigned in MongoDB.
 *
 * THE FIX (mirrors useAnomalyNotifications exactly):
 *   The frontend NO LONGER sends deviceId. API paths have no
 *   device ID in them. The Node.js controller reads deviceId
 *   from req.user (protect middleware DB lookup) — exactly how
 *   the anomaly system works. The frontend only needs to know
 *   whether the user is authenticated, not their deviceId.
 *
 *   The "no device" state is now detected by the server returning
 *   a 404 with the message "No IoT device is linked", rather than
 *   the frontend checking user.deviceId locally.
 */

import { useState, useEffect, useRef, useCallback } from 'react';
import { useAuth } from '../context/AuthContext';
import api from '../services/api';

const POLL_INTERVAL_MS       = 4_000;
const POLL_TIMEOUT_MS        = 660_000;
const FETCH_AFTER_DONE_DELAY = 800;

export function useBillPrediction() {
    const { user, isAuthenticated } = useAuth();

    const [data,           setData]           = useState(null);
    const [isRunning,      setIsRunning]      = useState(false);
    const [pipelineStatus, setPipelineStatus] = useState(null);
    const [error,          setError]          = useState(null);
    const [hasDevice,      setHasDevice]      = useState(true);  // optimistic
    const [lastFetchedAt,  setLastFetchedAt]  = useState(null);

    const pollRef      = useRef(null);
    const pollStartRef = useRef(null);

    const clearError = useCallback(() => setError(null), []);

    const stopPolling = useCallback(() => {
        if (pollRef.current) {
            clearInterval(pollRef.current);
            pollRef.current = null;
        }
    }, []);

    // ── Fetch latest prediction result ───────────────────────
    const fetchPrediction = useCallback(async () => {
        try {
            const res = await api.get('/bill/predictions');
            setData(res.data);
            setLastFetchedAt(new Date());
            setHasDevice(true);
            setError(null);
        } catch (err) {
            if (err?.response?.status === 404) {
                // Could be "no device" OR "pipeline not run yet"
                const msg = err?.response?.data?.message ?? '';
                if (msg.toLowerCase().includes('no iot device') || msg.toLowerCase().includes('not linked') || msg.toLowerCase().includes('no device linked')) {
                    setHasDevice(false);
                }
                // 404 = no prediction yet is not a hard error — just show ready state
            } else {
                setError(err?.response?.data?.message || 'Failed to load prediction results.');
            }
        }
    }, []);

    // ── Poll pipeline status ─────────────────────────────────
    const startPolling = useCallback(() => {
        pollStartRef.current = Date.now();

        pollRef.current = setInterval(async () => {
            if (Date.now() - pollStartRef.current > POLL_TIMEOUT_MS) {
                stopPolling();
                setIsRunning(false);
                setPipelineStatus('error');
                setError('The prediction pipeline timed out. Please try again.');
                return;
            }

            try {
                const res = await api.get('/bill/pipeline-status');
                const status = res.data?.status;
                setPipelineStatus(status);

                if (status === 'done') {
                    stopPolling();
                    setIsRunning(false);
                    setTimeout(fetchPrediction, FETCH_AFTER_DONE_DELAY);
                } else if (status === 'error') {
                    stopPolling();
                    setIsRunning(false);
                    setError(
                        res.data?.error
                            ? `Pipeline error: ${res.data.error}`
                            : 'The prediction pipeline encountered an error. Please try again.'
                    );
                }
            } catch {
                // Network hiccup — keep polling
            }
        }, POLL_INTERVAL_MS);
    }, [stopPolling, fetchPrediction]);

    // ── Trigger pipeline ─────────────────────────────────────
    const triggerAndFetch = useCallback(async () => {
        if (!isAuthenticated || isRunning) return;

        setError(null);
        setIsRunning(true);
        setPipelineStatus('running');

        try {
            await api.post('/bill/run-pipeline');
        } catch (err) {
            if (err?.response?.status === 409) {
                // Already running — just start polling
                startPolling();
                return;
            }
            if (err?.response?.status === 404) {
                // No device linked
                setHasDevice(false);
                setIsRunning(false);
                setPipelineStatus(null);
                return;
            }
            setIsRunning(false);
            setPipelineStatus('error');
            setError(
                err?.response?.data?.message ||
                'Could not start the prediction pipeline. Please try again.'
            );
            return;
        }

        startPolling();
    }, [isAuthenticated, isRunning, startPolling]);

    // ── On mount: silently load existing result + check status ─
    useEffect(() => {
        if (!isAuthenticated || user?.role !== 'user') return;

        fetchPrediction();

        api.get('/bill/pipeline-status')
            .then((res) => {
                const status = res.data?.status;
                setPipelineStatus(status);
                if (status === 'running') {
                    setIsRunning(true);
                    startPolling();
                }
            })
            .catch(() => {/* no status yet — fine */});

        return () => stopPolling();
    }, [isAuthenticated, user?.role]); // eslint-disable-line react-hooks/exhaustive-deps

    return {
        data,
        isRunning,
        pipelineStatus,
        error,
        hasDevice,
        lastFetchedAt,
        clearError,
        triggerAndFetch,
    };
}