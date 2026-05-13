# WattNage — Bill Prediction Module

WattNage is an IoT-based electricity monitoring system. Each customer has a smart energy meter that sends a reading every 5 seconds to MongoDB. The Bill Prediction module uses those readings to forecast how much the customer's electricity bill will be at the end of the current 30-day billing cycle — before the cycle ends.

---

## What It Does

1. A user logs into the WattNage web app and opens the Bill Prediction page
2. They click **Run Bill Prediction**
3. A machine learning pipeline runs in the background (1–3 minutes)
4. The dashboard appears showing:
   - Estimated total bill in Rs with CEB tier (A / B / C / D)
   - Predicted vs actual kWh for each day
   - Area chart with confidence band
   - 30-day daily breakdown table
   - KPI cards: projected kWh, current spend, days remaining, daily average

---

## System Architecture

```
React (port 5173)
      │  HTTP via axios
      ▼
Node.js / Express (port 5000)       ← only layer the browser talks to
      │  Authenticated internal HTTP
      ▼
Python / FastAPI (port 8001)        ← ML pipeline lives here
      │  pymongo
      ▼
MongoDB (remote at db.wattnage.com) ← readings, users, predictions
```

The browser never touches Python directly. Node.js acts as a secure proxy — it reads `deviceId` from the authenticated session (not from the frontend) before calling Python.

---

## Project Structure

```
WattNage_BillPrediction/
├── ML/
│   ├── BillPrediction.py       ← full ML pipeline (data → features → model → forecast → bill)
│   ├── main.py                 ← FastAPI server that runs the pipeline as a background task
│   ├── config.py               ← reads all settings from ML/.env
│   ├── logger.py               ← structured JSON logging
│   ├── requirements.txt        ← Python packages
│   └── .env                    
│
├── backend/
│   ├── controller/billController.js        ← 3 route handlers
│   ├── routes/billRoutes.js                ← POST/GET /api/bill/...
│   ├── utils/billMlClient.js               ← authenticated Node → Python HTTP client
│   ├── middleware/rateLimiter.additions.js ← merge into your existing rateLimiter.js
│   ├── HOW_TO_REGISTER_ROUTES.js           ← 2 lines to add to app.js
│   └── .env                    
│
└── frontend/
    ├── src/pages/BillPrediction.jsx        ← full dashboard UI
    ├── src/hooks/useBillPrediction.js      ← polling hook + state management
    └── .env                    
```

---

## How the ML Pipeline Works

### Step 1 — Load data

Raw 5-second readings are loaded from MongoDB with a bounded window:

```
lastBilledDate − 90 days  →  lastBilledDate + 30 days
```

Only 6 fields are fetched (deviceId, timestamp, power, energy, voltage, current) to keep memory usage low. This caps the load at ~2.1 million documents regardless of device age.

### Step 2 — Aggregate to daily rows

5-second readings are aggregated into one feature row per day:

- **Consumption:** daily kWh, rolling means (3d / 7d / 14d), lag values (1d / 2d / 3d / 7d)
- **Time-of-day:** peak kWh (6–10am, 6–11pm), off-peak, night, midday fractions
- **Power stats:** avg, max, min, std, spike count, load factor
- **Cycle position:** day number, cumulative kWh, days remaining, progress %
- **Trend:** 7-day linear slope
- **Seasonality:** Fourier sin/cos terms for weekly patterns

### Step 3 — Split the dataset

```
|←──── 90 days of history ────→|←── Days 1–14 ──→|←── Days 15–30 ──→|
         TRAIN part 1               TRAIN part 2          TEST
   Past behaviour of               First half of       Second half —
   this device                     this cycle          model predicts,
                                                       compare vs actual
```

| Split | What it contains | Why |
|---|---|---|
| `train_history` | Up to 90 days before billing cycle starts | Teaches the model the device's long-term usage pattern |
| `train_d1_14` | Days 1–14 of the current billing cycle | Shows the model how this specific cycle is trending |
| `test_d15_30` | Days 15–30 (held out) | Validates forecast accuracy if real data already exists |

### Step 4 — Feature selection & outlier removal

- IQR filter (1.5×) removes outlier days from training targets
- XGBoost feature importance ranks all candidate features
- Highly correlated pairs (>0.90) are pruned
- Top 20 features are kept

### Step 5 — Hyperparameter tuning

5 XGBoost configurations are evaluated using **walk-forward cross-validation** (TimeSeriesSplit, 5 folds). Time order is always preserved — no future data leaks into training. The config with the lowest MAE is selected.

### Step 6 — Train final model

An ensemble is trained on all training data:
- **XGBoost** — weight 55%
- **LightGBM** — weight 45%

### Step 7 — Forecast Days 15–30

The model predicts `daily_kWh` one day at a time. Each prediction is fed back as a lag feature for the next day (autoregressive). A 95% confidence band is built from test-split residuals.

### Step 8 — Calculate the bill

```
Days 1–14 (actual kWh)  +  Days 15–30 (predicted kWh)  =  projected_monthly_kWh
```

CEB stepped tariff is applied to get the final bill in Rs:

| Block | Rate |
|---|---|
| 0–60 kWh | Rs 12.75 / kWh |
| 61–90 kWh | Rs 18.50 / kWh + fixed charge |
| 91–120 kWh | Rs 24.00 / kWh + fixed charge |
| 121–180 kWh | Rs 41.00 / kWh + fixed charge |
| 181–210 kWh | Rs 61.00 / kWh + fixed charge |
| 210+ kWh | Rs 61.00 / kWh |

The result, tier (A–D), and 30-day daily breakdown are saved to the `bill_predictions_30day` MongoDB collection.

---

## API Endpoints

All endpoints require a valid JWT + verified email. `deviceId` is read server-side from `req.user` — the frontend never sends it.

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/bill/run-pipeline` | Starts the ML pipeline for the logged-in user's device |
| `GET` | `/api/bill/pipeline-status` | Polls pipeline progress (running / done / error) |
| `GET` | `/api/bill/predictions` | Returns the latest prediction result |

---

## Prerequisites

| Tool | Required version |
|---|---|
| Python | 3.11 or 3.12 |
| Node.js | 18 or 20 |
| npm | 9 or 10 |
| MongoDB | Remote — already in `.env` files |

---

## Setup & Running

### Python ML service
```bash
cd ML
python3 -m venv venv
source venv/bin/activate        # Mac/Linux
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8001
```

### Node.js backend
```bash
cd backend
npm install
npm run dev
```
Add to `app.js`:
```js
import billRoutes from './routes/billRoutes.js';
app.use('/api/bill', billRoutes);
```

### React frontend
```bash
cd frontend
npm install
npm install recharts lucide-react
npm run dev
```

---

## Required MongoDB Setup

Each user document in the `users` collection must have:

```json
{
  "deviceId": "your-device-id",
  "lastBilledDate": "2025-04-01T00:00:00Z"
}
```

These are set by staff via the staff panel. Without them the pipeline returns `404 — No IoT device linked`.

---

## Key Environment Variables

| File | Variable | Value |
|---|---|---|
| `ML/.env` | `MONGO_URI` | MongoDB connection string |
| `ML/.env` | `API_KEY` | Must match `BILL_ML_API_KEY` in backend |
| `ML/.env` | `INTERNAL_SECRET` | Must match `BILL_ML_INTERNAL_SECRET` in backend |
| `backend/.env` | `BILL_ML_API_URL` | `http://127.0.0.1:8001` |
| `frontend/.env` | `VITE_API_BASE_URL` | `http://localhost:5000` |
