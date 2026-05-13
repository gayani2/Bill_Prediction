#!/usr/bin/env python3
# ============================================================
# ELECTRICITY BILL PREDICTION — v9  (staff-panel integration)
# ============================================================
#
# KEY CHANGE FROM v8:
#   The ML pipeline previously read deviceId + lastBilledDate
#   from a separate 'userDetails' MongoDB collection.
#
#   In production, the staff panel is the single source of truth
#   for both of these values — staff assign a device to a user
#   account and then set the lastBilledDate through the panel.
#
#   v9 reads DIRECTLY from the 'users' collection (Mongoose User
#   model) where the staff panel writes.  The 'userDetails'
#   collection and its fallback logic are removed entirely.
#
#   WHAT CHANGED (production changes only — ML logic untouched):
#   ✅ _load_users() now queries the 'users' collection
#   ✅ Filters users WHERE deviceId exists AND lastBilledDate set
#   ✅ Clear error if a user has a device but no billing date
#   ✅ MONGO_USERS_COLLECTION config key added (default: 'users')
#   ✅ All other ML logic, features, and model code unchanged
#
# CORRECT SPLIT LOGIC:
#
#   lastBilledDate  (from MongoDB users collection, set by staff)
#        │
#        ▼
#   ┌─────────────────────────┬──────────────┬──────────────┐
#   │   TRAINING DATA         │  TRAIN cont. │    TEST      │
#   │   All history BEFORE    │  Days 1–14   │  Days 15–30  │
#   │   lastBilledDate        │  of current  │  XGBoost     │
#   │   (full past behaviour) │  billing     │  predicts,   │
#   │                         │  cycle       │  compare vs  │
#   │                         │              │  actual      │
#   └─────────────────────────┴──────────────┴──────────────┘
#
# ============================================================

import argparse
import sys
import warnings
from datetime import datetime, timezone, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pymongo import MongoClient
from sklearn.linear_model import Ridge  # noqa: F401 — kept for future ensemble use
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from xgboost import XGBRegressor

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

from config import settings
from logger import get_logger

warnings.filterwarnings('ignore')

log = get_logger(__name__)

# ============================================================
# CONFIGURATION
# ============================================================

MONGO_URI               = settings.mongo_uri
DB_NAME                 = settings.mongo_db_name
READINGS_COLLECTION     = settings.mongo_readings_collection
# v9: users collection is where the staff panel writes deviceId + lastBilledDate
USERS_COLLECTION        = settings.mongo_users_collection
PREDICTIONS_COLLECTION  = settings.mongo_predictions_collection

LOCAL_TIMEZONE   = 'Asia/Colombo'
READINGS_PER_DAY = 17280
MAX_GAP_SECONDS  = 30
MAX_KWH_PER_5S   = 2.0
MIN_COVERAGE_PCT = 80
MIN_DAILY_KWH    = 0.1

KNOWN_DAYS    = 14
TOTAL_DAYS    = 30
FORECAST_DAYS = TOTAL_DAYS - KNOWN_DAYS   # 16 days to predict

# Maximum days of historical data loaded from MongoDB before the billing cycle start.
# 90 days yields ~90 daily feature rows — well above the CV minimum of 20.
# Increase if you observe model quality degrading for devices with highly
# seasonal consumption patterns.
HISTORY_LOOKBACK_DAYS = 90

CV_N_SPLITS    = 5
TOP_K_FEATURES = 20

BILL_TIERS = {
    'Tier-A (0–1K)'  : (0,     1_000),
    'Tier-B (1K–3K)' : (1_000, 3_000),
    'Tier-C (3K–6K)' : (3_000, 6_000),
    'Tier-D (6K+)'   : (6_000, float('inf')),
}
TIER_LABELS = list(BILL_TIERS.keys())

HP_GRID = [
    {'n_estimators': 300,  'max_depth': 3, 'learning_rate': 0.05,  'subsample': 0.8, 'colsample_bytree': 0.7, 'min_child_weight': 3},
    {'n_estimators': 500,  'max_depth': 4, 'learning_rate': 0.03,  'subsample': 0.8, 'colsample_bytree': 0.7, 'min_child_weight': 3},
    {'n_estimators': 700,  'max_depth': 4, 'learning_rate': 0.02,  'subsample': 0.9, 'colsample_bytree': 0.8, 'min_child_weight': 2},
    {'n_estimators': 500,  'max_depth': 3, 'learning_rate': 0.02,  'subsample': 0.7, 'colsample_bytree': 0.6, 'min_child_weight': 5},
    {'n_estimators': 1000, 'max_depth': 3, 'learning_rate': 0.01,  'subsample': 0.8, 'colsample_bytree': 0.7, 'min_child_weight': 5},
]

_POOL_CONFIG = {
    "maxPoolSize":              10,
    "minPoolSize":              1,
    "maxIdleTimeMS":            30_000,
    "serverSelectionTimeoutMS": 15_000,
    "connectTimeoutMS":         5_000,
    "socketTimeoutMS":          30_000,
    "retryWrites":              True,
    "retryReads":               True,
}
_MAX_CONNECT_RETRIES = 3
_RETRY_DELAY_SECONDS = 2

_mongo_client: MongoClient | None = None


def _get_mongo_client() -> MongoClient:
    global _mongo_client
    if _mongo_client is not None:
        return _mongo_client

    import time
    last_exc = None
    for attempt in range(1, _MAX_CONNECT_RETRIES + 1):
        try:
            client = MongoClient(MONGO_URI, **_POOL_CONFIG)
            client.admin.command("ping")
            _mongo_client = client
            log.info("MongoDB connected", extra={"attempt": attempt, "db": DB_NAME})
            return _mongo_client
        except Exception as exc:
            last_exc = exc
            log.warning(
                "MongoDB connection attempt failed",
                extra={"attempt": attempt, "max": _MAX_CONNECT_RETRIES, "error": str(exc)},
            )
            if attempt < _MAX_CONNECT_RETRIES:
                time.sleep(_RETRY_DELAY_SECONDS * attempt)

    raise ConnectionError(
        f"Could not connect to MongoDB after {_MAX_CONNECT_RETRIES} attempts: {last_exc}"
    )


def _set_pipeline_status(device_id: str, status: str, error: str | None = None) -> None:
    try:
        db  = _get_mongo_client()[DB_NAME]
        doc = {
            "deviceId":   device_id,
            "status":     status,
            "updated_at": datetime.now(timezone.utc),
            "model":      "bill_prediction_v9",
        }
        if error:
            doc["error"] = error
        db["pipeline_status"].replace_one({"deviceId": device_id}, doc, upsert=True)
    except Exception as exc:
        log.warning("Could not write pipeline status", extra={"error": str(exc)})


# ============================================================
# TARIFF CALCULATOR
# ============================================================
def calculate_bill(kwh):
    if kwh <= 0: return 0.0
    total = min(kwh, 60) * 12.75
    if kwh > 60:  total += min(kwh - 60,  30) * (18.50 + 400 / 30)
    if kwh > 90:  total += min(kwh - 90,  30) * (24.00 + 600 / 30)
    if kwh > 120: total += min(kwh - 120, 60) * (41.00 + 500 / 60)
    if kwh > 180:
        t5 = kwh - 180
        total += min(t5, 30) * (61.00 + 600 / 30)
        if t5 > 30: total += (t5 - 30) * 61.00
    return round(total, 2)

def kwh_to_tier(kwh_monthly):
    bill = calculate_bill(kwh_monthly)
    for label, (lo, hi) in BILL_TIERS.items():
        if lo < bill <= hi: return label
    return TIER_LABELS[0] if bill <= 0 else TIER_LABELS[-1]


# ============================================================
# STEP 1: MongoDB connection
# ============================================================
def _connect(device_id: str):
    log.info("Connecting to MongoDB", extra={"device_id": device_id, "db": DB_NAME})
    client           = _get_mongo_client()
    db               = client[DB_NAME]
    readings_col     = db[READINGS_COLLECTION]
    users_col        = db[USERS_COLLECTION]        # v9: staff panel users collection
    predictions_col  = db[PREDICTIONS_COLLECTION]
    log.info("MongoDB connection ready", extra={"device_id": device_id})
    return db, readings_col, users_col, predictions_col


# ============================================================
# STEP 2: Load deviceId + lastBilledDate from the users collection
#
# v9 CHANGE: previously read from a separate 'userDetails'
# collection with flexible field name detection.  Now reads
# directly from the Mongoose 'users' collection where the staff
# panel writes.  Fields are fixed: 'deviceId', 'lastBilledDate'.
#
# A user document is eligible for ML processing when:
#   1. deviceId field is present and non-empty
#   2. lastBilledDate field is present and non-null
#
# If a device has no lastBilledDate set, the pipeline raises a
# clear error instead of using a fallback — in production the
# staff member MUST set this through the panel before the ML
# can run.
# ============================================================
def _load_users(device_id: str, readings_col, users_col) -> pd.DataFrame:
    log.info(
        "Fetching deviceId + lastBilledDate from users collection",
        extra={"device_id": device_id, "collection": USERS_COLLECTION},
    )

    # Build query — always filter to the target device
    query = {
        "deviceId":      device_id,
        "lastBilledDate": {"$ne": None, "$exists": True},
    }

    user_doc = users_col.find_one(
        query,
        projection={"deviceId": 1, "lastBilledDate": 1, "_id": 0},
    )

    if user_doc is None:
        # Check whether the device exists at all vs. just missing billing date
        any_doc = users_col.find_one(
            {"deviceId": device_id},
            projection={"deviceId": 1, "lastBilledDate": 1, "_id": 0},
        )
        if any_doc is None:
            raise ValueError(
                f"Device '{device_id}' not found in users collection. "
                f"Has the device been assigned to a customer account via the staff panel?"
            )
        else:
            raise ValueError(
                f"Device '{device_id}' exists but has no lastBilledDate set. "
                f"A staff member must set the billing date via the staff panel before "
                f"the bill prediction pipeline can run."
            )

    raw_lbd = user_doc["lastBilledDate"]
    lbd     = pd.to_datetime(raw_lbd, utc=True)

    cs  = lbd.tz_convert(LOCAL_TIMEZONE).date()
    d14 = cs + timedelta(days=KNOWN_DAYS)
    d30 = cs + timedelta(days=TOTAL_DAYS)

    log.info("Billing cycle resolved from users collection", extra={
        "device_id":   device_id,
        "source":      "staff panel (users collection)",
        "cycle_start": str(cs),
        "train_end":   str(d14),
        "test_end":    str(d30),
    })

    users_df = pd.DataFrame([{
        "deviceId":      device_id,
        "lastBilledDate": lbd,
    }])

    log.info("User data ready", extra={"count": len(users_df)})
    return users_df


# ============================================================
# STEP 3: Load + preprocess raw 5s readings
# ============================================================
def _load_readings(device_id: str, readings_col, users_df: pd.DataFrame) -> pd.DataFrame:
    """
    Load 5-second sensor readings for device_id from MongoDB.

    FIX — Issue 8 (unbounded memory load):
      The original query had no date filter and no field projection:
        readings_col.find({"deviceId": device_id})
      At 17,280 readings/day a device running for one year accumulates
      ~6.3 million documents.  Loading them all into a Pandas DataFrame
      at once uses ~4–5 GB of RAM and takes minutes, making the pipeline
      unusable for any device older than a few months.

      Fix — date filter:
        We only need readings from (lastBilledDate − HISTORY_LOOKBACK_DAYS)
        onwards.  The ML training uses historical daily features before the
        billing cycle start, but XGBoost gains no meaningful quality from
        patterns older than HISTORY_LOOKBACK_DAYS days (90 days = 90 daily
        feature rows, well above the cross-validation minimum of 20).
        We also include the full current billing cycle (Days 1–30) and add
        a 1-day safety buffer to guard against timezone edge cases near the
        lookback boundary.
        Total window: 90 days history + 30 days current cycle + 1 buffer
        = ~121 days maximum, capping raw document load at ~2.1 million
        regardless of device age.

      Fix — field projection:
        Only the six fields actually used by the preprocessing pipeline
        are fetched: deviceId, timestamp, power, energy, voltage, current.
        The remaining fields (board, quality, createdAt, updatedAt, __v)
        are Mongoose metadata not referenced anywhere in the ML logic.
        Projecting them out reduces network transfer and DataFrame memory
        by roughly 35–40%.

      ML quality is fully preserved:
        _build_splits() uses readings in three windows:
          1. hist_dates  = all dates strictly before cycle_start
          2. d1_14       = cycle_start to cycle_start + 14 days
          3. d15_30      = cycle_start + 14 days to cycle_start + 30 days
        With a 90-day lookback, window 1 still contains up to 90 daily
        rows — far more than needed.  The XGBoost/LightGBM hyperparameter
        search requires only CV_N_SPLITS * 4 = 20 rows minimum.
    """
    # ── Compute the query window from lastBilledDate ──────────────────────────
    # users_df always has exactly one row (single-device pipeline).
    lbd_utc     = users_df.iloc[0]['lastBilledDate']           # UTC-aware Timestamp
    cs          = lbd_utc.tz_convert(LOCAL_TIMEZONE).date()    # local cycle start

    # Lower bound: 90 days before cycle start, plus 1-day safety buffer
    lookback_start_local = cs - timedelta(days=HISTORY_LOOKBACK_DAYS + 1)

    # Upper bound: cycle end (day 30) plus 1-day safety buffer
    cycle_end_local      = cs + timedelta(days=TOTAL_DAYS + 1)

    # Convert local date boundaries to UTC ISO strings for the MongoDB query.
    # Using midnight UTC is safe: pd.to_datetime(..., utc=True) handles any
    # stored timezone offset correctly during preprocessing.
    lookback_start_utc = datetime.combine(lookback_start_local, datetime.min.time()).replace(
        tzinfo=timezone.utc
    )
    cycle_end_utc = datetime.combine(cycle_end_local, datetime.min.time()).replace(
        tzinfo=timezone.utc
    )

    log.info("Loading raw readings from MongoDB", extra={
        "device_id":      device_id,
        "query_from_utc": str(lookback_start_utc.date()),
        "query_to_utc":   str(cycle_end_utc.date()),
        "lookback_days":  HISTORY_LOOKBACK_DAYS,
    })

    # ── Query: device filter + date range + field projection ─────────────────
    mongo_filter = {
        "deviceId":  device_id,
        "timestamp": {
            "$gte": lookback_start_utc,
            "$lt":  cycle_end_utc,
        },
    }

    # Project only the fields used by the preprocessing pipeline.
    # _id is excluded (0) to avoid ObjectId serialisation overhead.
    # board, quality, createdAt, updatedAt, __v are intentionally omitted.
    mongo_projection = {
        "_id":       0,
        "deviceId":  1,
        "timestamp": 1,
        "power":     1,   # watts — drives energy_kwh_interval = (power/1000)*(gap/3600)
        "energy":    1,   # cumulative kWh — used only for meter reset detection
        "voltage":   1,   # avg_voltage / std_voltage features
        "current":   1,   # avg_current / std_current features
    }

    readings_df = pd.DataFrame(
        list(readings_col.find(mongo_filter, mongo_projection))
    )

    if len(readings_df) == 0:
        raise ValueError(
            f"No readings found for device '{device_id}' in the window "
            f"{lookback_start_utc.date()} → {cycle_end_utc.date()}. "
            f"Ensure the device is transmitting data and lastBilledDate is correct."
        )

    readings_df = readings_df[readings_df['deviceId'].notna()].copy()
    readings_df['timestamp'] = pd.to_datetime(readings_df['timestamp'], utc=True)
    readings_df = readings_df.sort_values(['deviceId', 'timestamp']).reset_index(drop=True)

    log.info("Raw readings loaded", extra={
        "total":    len(readings_df),
        "date_min": str(readings_df['timestamp'].min().date()),
        "date_max": str(readings_df['timestamp'].max().date()),
    })

    log.info("Preprocessing 5s intervals")
    readings_df['time_gap_s'] = (
        readings_df.groupby('deviceId')['timestamp']
        .diff().dt.total_seconds().fillna(5)
    )
    readings_df['energy_diff']         = readings_df.groupby('deviceId')['energy'].diff()
    readings_df['is_reset']            = readings_df['energy_diff'] < 0
    readings_df['energy_kwh_interval'] = (
        (readings_df['power'] / 1000) * (readings_df['time_gap_s'] / 3600)
    ).clip(lower=0, upper=MAX_KWH_PER_5S * (readings_df['time_gap_s'] / 5).clip(lower=1))
    readings_df['local_ts']   = readings_df['timestamp'].dt.tz_convert(LOCAL_TIMEZONE)
    readings_df['date']       = readings_df['local_ts'].dt.date
    readings_df['hour_local'] = readings_df['local_ts'].dt.hour

    log.info("Preprocessing complete", extra={
        "readings": len(readings_df),
        "resets":   int(readings_df['is_reset'].sum()),
    })
    return readings_df


# ============================================================
# STEP 4: Daily feature builder
# ============================================================
PEAK_HOURS  = list(range(6, 10)) + list(range(18, 23))
NIGHT_HOURS = list(range(0, 5))

def build_daily_features(dev_readings, cycle_start):
    """Aggregate 5s readings to daily feature rows."""
    if len(dev_readings) == 0: return None

    cv_fn = lambda x: x.std()/x.mean() if x.mean() > 0 else 0
    lf_fn = lambda x: x.mean()/x.max()  if x.max()  > 0 else 0

    daily = dev_readings.groupby('date').agg(
        daily_kwh     = ('energy_kwh_interval', 'sum'),
        reading_count = ('energy_kwh_interval', 'count'),
        avg_power     = ('power', 'mean'),
        max_power     = ('power', 'max'),
        min_power     = ('power', 'min'),
        std_power     = ('power', 'std'),
        median_power  = ('power', 'median'),
        avg_voltage   = ('voltage', 'mean'),
        std_voltage   = ('voltage', 'std'),
        avg_current   = ('current', 'mean'),
        std_current   = ('current', 'std'),
    ).reset_index()

    daily['coverage_pct'] = daily['reading_count'] / READINGS_PER_DAY * 100
    daily['low_coverage'] = daily['coverage_pct'] < MIN_COVERAGE_PCT

    for mask, pfx in [
        (dev_readings['hour_local'].isin(PEAK_HOURS),       'peak'),
        (~dev_readings['hour_local'].isin(PEAK_HOURS),      'offpeak'),
        (dev_readings['hour_local'].isin(NIGHT_HOURS),      'night'),
        (dev_readings['hour_local'].isin(range(10, 14)),    'midday'),
    ]:
        sub = dev_readings[mask].groupby('date').agg(
            **{f'{pfx}_kwh': ('energy_kwh_interval','sum'),
               f'{pfx}_power': ('power','mean')}
        ).reset_index()
        daily = daily.merge(sub, on='date', how='left')

    var_d = dev_readings.groupby('date').agg(
        power_cv          = ('power', cv_fn),
        load_factor       = ('power', lf_fn),
        power_spike_count = ('power', lambda x: (x.diff().abs() > 500).sum()),
        energy_entropy    = ('energy_kwh_interval', lambda x: (
            -(x[x>0]/x.sum()*np.log(x[x>0]/x.sum()+1e-10)).sum()
            if x.sum()>0 else 0)),
    ).reset_index()
    daily = daily.merge(var_d, on='date', how='left').fillna(0)
    daily = daily[daily['daily_kwh'] > MIN_DAILY_KWH].copy()
    if len(daily) < 3: return None

    daily['Day_of_Billing_Cycle'] = [(d - cycle_start).days + 1 for d in daily['date']]
    daily = daily.sort_values('Day_of_Billing_Cycle').reset_index(drop=True)

    for w in [3, 7, 14]:
        daily[f'rolling_mean_{w}d'] = daily['daily_kwh'].rolling(w, min_periods=1).mean()
        daily[f'rolling_std_{w}d']  = daily['daily_kwh'].rolling(w, min_periods=1).std().fillna(0)
        daily[f'rolling_max_{w}d']  = daily['daily_kwh'].rolling(w, min_periods=1).max()
        daily[f'rolling_min_{w}d']  = daily['daily_kwh'].rolling(w, min_periods=1).min()

    for lag in [1, 2, 3, 7]:
        daily[f'lag_{lag}d'] = daily['daily_kwh'].shift(lag).fillna(daily['daily_kwh'].mean())

    slopes = []
    for i in range(len(daily)):
        w = daily['daily_kwh'].values[max(0,i-6):i+1]
        slopes.append(float(np.polyfit(np.arange(len(w)), w, 1)[0]) if len(w)>=3 else 0.0)
    daily['trend_slope_7d'] = slopes

    daily['cumulative_kwh']  = daily['daily_kwh'].cumsum()
    daily['Cumulative_Bill'] = daily['cumulative_kwh'].apply(calculate_bill)
    daily['daily_bill']      = daily['Cumulative_Bill'].diff().fillna(
                                   daily['Cumulative_Bill'].iloc[0])

    daily['day_of_week'] = pd.to_datetime(daily['date']).dt.dayofweek
    daily['is_weekend']  = (daily['day_of_week'] >= 5).astype(int)
    daily['is_monday']   = (daily['day_of_week'] == 0).astype(int)
    daily['is_friday']   = (daily['day_of_week'] == 4).astype(int)

    daily['projected_monthly_kwh'] = (
        daily['cumulative_kwh'] / daily['Day_of_Billing_Cycle'] * TOTAL_DAYS
    )
    daily['cycle_progress_pct'] = daily['Day_of_Billing_Cycle'] / TOTAL_DAYS * 100
    daily['days_remaining']     = TOTAL_DAYS - daily['Day_of_Billing_Cycle']

    daily['peak_to_offpeak_ratio'] = daily['peak_kwh']  / (daily['offpeak_kwh'] + 1e-6)
    daily['night_fraction']        = daily['night_kwh'] / (daily['daily_kwh']    + 1e-6)
    daily['peak_fraction']         = daily['peak_kwh']  / (daily['daily_kwh']    + 1e-6)
    daily['midday_fraction']       = daily['midday_kwh']/ (daily['daily_kwh']    + 1e-6)
    daily['power_range']           = daily['max_power'] -  daily['min_power']

    day_idx = daily['Day_of_Billing_Cycle'].values
    for k in range(1, 4):
        daily[f'fourier_sin_w{k}'] = np.sin(2*np.pi*k*day_idx/7)
        daily[f'fourier_cos_w{k}'] = np.cos(2*np.pi*k*day_idx/7)

    return daily


# ============================================================
# STEP 5: Build TRAIN and TEST sets
# ============================================================
def _build_splits(device_id: str, users_df: pd.DataFrame, readings_df: pd.DataFrame):
    log.info("Building train/test splits", extra={"device_id": device_id})

    train_frames = []
    test_frames  = []

    for _, user in users_df.iterrows():
        dev_id  = user['deviceId']
        lbd_utc = user['lastBilledDate']
        cs      = lbd_utc.tz_convert(LOCAL_TIMEZONE).date()
        d14     = cs + timedelta(days=KNOWN_DAYS)
        d30     = cs + timedelta(days=TOTAL_DAYS)

        dev       = readings_df[readings_df['deviceId'] == dev_id].copy()
        all_dates = sorted(dev['date'].unique())

        # TRAIN part 1: all history strictly before cycle start
        hist_dates = [d for d in all_dates if d < cs]
        if len(hist_dates) >= 2:
            hist_df = build_daily_features(dev[dev['date'].isin(hist_dates)], hist_dates[0])
            if hist_df is not None:
                hist_df['deviceId'] = dev_id
                hist_df['split']    = 'train_history'
                train_frames.append(hist_df)
                log.info("Train-history split built", extra={
                    "device_id": dev_id, "days": len(hist_df),
                    "from": str(hist_dates[0]), "to": str(hist_dates[-1]),
                })
        else:
            log.warning("Insufficient history before cycle start", extra={
                "device_id": dev_id, "available_days": len(hist_dates),
            })

        # TRAIN part 2: Days 1–14 of current billing cycle
        d1_14_raw = dev[(dev['date'] >= cs) & (dev['date'] < d14)]
        if len(d1_14_raw) > 0:
            d1_14_df = build_daily_features(d1_14_raw, cs)
            if d1_14_df is not None:
                d1_14_df['deviceId'] = dev_id
                d1_14_df['split']    = 'train_d1_14'
                train_frames.append(d1_14_df)
                log.info("Train D1-14 split built", extra={
                    "device_id": dev_id, "days": len(d1_14_df),
                })
        else:
            log.warning("No data for Days 1-14 of billing cycle", extra={"device_id": dev_id})

        # TEST: Days 15–30 (held out)
        d15_30_raw = dev[(dev['date'] >= d14) & (dev['date'] < d30)]
        if len(d15_30_raw) > 0:
            d15_30_df = build_daily_features(d15_30_raw, cs)
            if d15_30_df is not None:
                d15_30_df['deviceId'] = dev_id
                d15_30_df['split']    = 'test_d15_30'
                test_frames.append(d15_30_df)
                log.info("Test D15-30 split built", extra={
                    "device_id": dev_id, "days": len(d15_30_df),
                })
        else:
            log.warning("No data for Days 15-30 test window", extra={"device_id": dev_id})

    if not train_frames:
        raise ValueError("No training data could be built for any device")

    all_train_df = pd.concat(train_frames, ignore_index=True)
    all_test_df  = pd.concat(test_frames,  ignore_index=True) if test_frames else pd.DataFrame()

    log.info("Splits complete", extra={
        "train_rows": len(all_train_df),
        "test_rows":  len(all_test_df),
    })
    return all_train_df, all_test_df


# ============================================================
# STEP 6: Candidate features + IQR outlier removal on TRAIN
# ============================================================
CANDIDATE_FEATURES = [
    'Day_of_Billing_Cycle', 'Cumulative_Bill',
    'cycle_progress_pct', 'days_remaining',
    'rolling_mean_3d','rolling_std_3d','rolling_max_3d','rolling_min_3d',
    'rolling_mean_7d','rolling_std_7d','rolling_max_7d','rolling_min_7d',
    'rolling_mean_14d','rolling_std_14d','rolling_max_14d','rolling_min_14d',
    'lag_1d','lag_2d','lag_3d','lag_7d','trend_slope_7d',
    'avg_power','max_power','min_power','std_power','median_power',
    'avg_voltage','std_voltage','avg_current','std_current',
    'peak_kwh','offpeak_kwh','night_kwh','midday_kwh',
    'peak_power','offpeak_power','night_power','midday_power',
    'power_cv','load_factor','power_spike_count','energy_entropy',
    'peak_to_offpeak_ratio','night_fraction','peak_fraction','midday_fraction',
    'power_range','day_of_week','is_weekend','is_monday','is_friday',
    'projected_monthly_kwh',
    'fourier_sin_w1','fourier_cos_w1',
    'fourier_sin_w2','fourier_cos_w2',
    'fourier_sin_w3','fourier_cos_w3',
]
TARGET_COL = 'daily_kwh'


def _remove_outliers(all_train_df: pd.DataFrame) -> pd.DataFrame:
    kwh_train = all_train_df[TARGET_COL]
    Q1, Q3    = kwh_train.quantile(0.25), kwh_train.quantile(0.75)
    IQR       = Q3 - Q1
    iqr_lo    = max(Q1 - 1.5*IQR, MIN_DAILY_KWH)
    iqr_hi    = Q3 + 1.5*IQR
    filtered  = all_train_df[(kwh_train >= iqr_lo) & (kwh_train <= iqr_hi)].copy()
    log.info("IQR outlier removal applied", extra={
        "lo": round(iqr_lo, 3), "hi": round(iqr_hi, 3),
        "rows_kept": len(filtered), "rows_removed": len(all_train_df) - len(filtered),
    })
    return filtered


# ============================================================
# STEP 7: Automated feature selection
# ============================================================
def _select_features(all_train_df: pd.DataFrame):
    candidate_features = [f for f in CANDIDATE_FEATURES if f in all_train_df.columns]
    log.info("Starting feature selection", extra={"candidates": len(candidate_features)})

    feat_bounds = {}
    for f in candidate_features:
        q1 = all_train_df[f].quantile(0.25)
        q3 = all_train_df[f].quantile(0.75)
        iq = q3 - q1
        feat_bounds[f] = (q1 - 1.5*iq, q3 + 1.5*iq)

    def clip_features(df, bounds, feats):
        df2 = df[feats].copy()
        for f in feats:
            lo, hi = bounds[f]
            df2[f] = df2[f].clip(lo, hi)
        return df2.fillna(0)

    scaler   = RobustScaler()
    X_tr_raw = clip_features(all_train_df, feat_bounds, candidate_features)
    X_tr_sc  = scaler.fit_transform(X_tr_raw)
    y_tr     = all_train_df[TARGET_COL].values

    probe = XGBRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.7, random_state=42, verbosity=0,
    )
    probe.fit(X_tr_sc, y_tr, verbose=False)

    importances = pd.Series(probe.feature_importances_, index=candidate_features)
    importances = importances.sort_values(ascending=False)

    top_candidates = importances.head(min(TOP_K_FEATURES * 2, len(candidate_features))).index.tolist()
    corr_mat  = all_train_df[top_candidates].corr().abs()
    upper     = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
    drop_corr = [c for c in upper.columns if any(upper[c] > 0.90)]
    selected  = [f for f in top_candidates if f not in drop_corr][:TOP_K_FEATURES]

    log.info("Feature selection complete", extra={
        "candidates":        len(candidate_features),
        "after_importance":  len(top_candidates),
        "after_corr_prune":  len(selected),
        "top_features":      selected[:5],
    })

    scaler2  = RobustScaler()
    X_train  = scaler2.fit_transform(clip_features(all_train_df, feat_bounds, selected))
    y_train  = all_train_df[TARGET_COL].values

    return selected, feat_bounds, scaler2, X_train, y_train, clip_features


# ============================================================
# STEP 8: Walk-forward CV hyperparameter search
# ============================================================
def _tune_hyperparams(X_train: np.ndarray, y_train: np.ndarray) -> dict:
    best_params = HP_GRID[1]
    best_cv_mae = float('inf')

    if len(X_train) >= CV_N_SPLITS * 4:
        tscv = TimeSeriesSplit(n_splits=CV_N_SPLITS)
        log.info("Walk-forward CV started", extra={"splits": CV_N_SPLITS, "configs": len(HP_GRID)})

        for cfg_i, params in enumerate(HP_GRID, 1):
            fold_maes = []
            for tr_i, va_i in tscv.split(X_train):
                m = XGBRegressor(**params, reg_alpha=0.1, reg_lambda=1.0,
                                 random_state=42, verbosity=0)
                m.fit(X_train[tr_i], y_train[tr_i], verbose=False)
                yp = np.clip(m.predict(X_train[va_i]), 0, None)
                fold_maes.append(mean_absolute_error(y_train[va_i], yp))

            avg_mae = float(np.mean(fold_maes))
            if avg_mae < best_cv_mae:
                best_cv_mae = avg_mae
                best_params = params
                log.info("New best CV config", extra={
                    "config":       cfg_i,
                    "n_estimators": params['n_estimators'],
                    "max_depth":    params['max_depth'],
                    "lr":           params['learning_rate'],
                    "cv_mae":       round(avg_mae, 4),
                })

        log.info("Hyperparameter tuning complete", extra={
            "best_n_estimators": best_params['n_estimators'],
            "best_max_depth":    best_params['max_depth'],
            "best_lr":           best_params['learning_rate'],
            "best_cv_mae":       round(best_cv_mae, 4),
        })
    else:
        log.warning("Insufficient training rows for CV — using default params", extra={
            "rows": len(X_train), "min_required": CV_N_SPLITS * 4,
        })

    return best_params


# ============================================================
# STEP 9: Train final model on ALL training data
# ============================================================
def _train_model(X_train: np.ndarray, y_train: np.ndarray, best_params: dict):
    log.info("Training final XGBoost model", extra={
        "rows":     len(y_train),
        "features": X_train.shape[1],
        **best_params,
    })
    xgb_model = XGBRegressor(**best_params, reg_alpha=0.1, reg_lambda=1.0,
                              random_state=42, verbosity=0)
    xgb_model.fit(X_train, y_train, verbose=False)
    log.info("XGBoost training complete")

    lgb_model = None
    if HAS_LGB:
        lgb_model = lgb.LGBMRegressor(
            n_estimators      = best_params['n_estimators'],
            max_depth         = best_params['max_depth'],
            learning_rate     = best_params['learning_rate'],
            subsample         = best_params['subsample'],
            colsample_bytree  = best_params['colsample_bytree'],
            min_child_samples = max(best_params['min_child_weight'], 5),
            reg_alpha=0.1, reg_lambda=1.0, random_state=42, verbose=-1,
        )
        lgb_model.fit(X_train, y_train)
        log.info("LightGBM training complete")

    return xgb_model, lgb_model


def predict_ensemble(xgb_model, lgb_model, X):
    xgb_p = np.clip(xgb_model.predict(X), 0, None)
    if lgb_model is not None:
        lgb_p = np.clip(lgb_model.predict(X), 0, None)
        return (xgb_p * 0.55 + lgb_p * 0.45)
    return xgb_p


def _save_model_artifacts(xgb_model, scaler, selected: list, device_id: str) -> None:
    artifact_dir = Path(settings.model_artifact_path)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    model_bundle = {
        "xgb_model":     xgb_model,
        "scaler":        scaler,
        "features":      selected,
        "device_id":     device_id,
        "trained_at":    datetime.now(timezone.utc).isoformat(),
        "model_version": "v9",
    }
    fname = artifact_dir / f"bill_model_{device_id}.joblib"
    joblib.dump(model_bundle, fname, compress=3)
    log.info("Model artifact saved", extra={"path": str(fname), "device_id": device_id})


# ============================================================
# EVALUATION HELPERS  (unchanged)
# ============================================================
def compute_metrics(y_true, y_pred, seed_kwh, label):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    n      = len(y_true)

    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    dnom = np.where(y_true > 0, y_true, 1.0)
    mape = float(np.mean(np.abs((y_true - y_pred)/dnom))*100)

    ss_res = float(np.sum((y_true - y_pred)**2))
    ss_tot = float(np.sum((y_true - y_true.mean())**2))
    r2     = 1 - ss_res/ss_tot if ss_tot > 1e-9 else float('nan')
    r2_note= "unreliable (flat signal)" if ss_tot < 1.0 else "reliable"

    abs_pct = np.abs(y_pred - y_true) / np.maximum(y_true, 1e-6)
    w10 = float(np.mean(abs_pct < 0.10)*100)
    w20 = float(np.mean(abs_pct < 0.20)*100)
    w5  = float(np.mean(abs_pct < 0.05)*100)

    monthly_kwh_act  = float(seed_kwh) + float(y_true.sum())
    monthly_kwh_pred = float(seed_kwh) + float(y_pred.sum())
    bill_act  = calculate_bill(monthly_kwh_act)
    bill_pred = calculate_bill(monthly_kwh_pred)
    bill_err  = abs(bill_pred - bill_act)
    bill_err_pct = bill_err / bill_act * 100 if bill_act > 0 else 0.0

    tier_act  = kwh_to_tier(monthly_kwh_act)
    tier_pred = kwh_to_tier(monthly_kwh_pred)
    tier_ok   = tier_act == tier_pred

    actual_slope = pred_slope = float('nan')
    if n >= 4:
        actual_slope = float(np.polyfit(np.arange(n), y_true, 1)[0])
        pred_slope   = float(np.polyfit(np.arange(n), y_pred, 1)[0])

    if   bill_err_pct <= 2:  grade, verdict = 'A', 'EXCELLENT — within 2% — production ready'
    elif bill_err_pct <= 5:  grade, verdict = 'B', 'GOOD — within 5% — acceptable for users'
    elif bill_err_pct <= 10: grade, verdict = 'C', 'FAIR — within 10% — usable with caveats'
    elif bill_err_pct <= 20: grade, verdict = 'D', 'POOR — within 20% — needs more data'
    else:                    grade, verdict = 'F', 'FAILING — over 20% — not reliable'

    return {
        'label': label, 'n': n,
        'mae': mae, 'rmse': rmse, 'mape': mape,
        'r2': r2, 'r2_note': r2_note,
        'w5': w5, 'w10': w10, 'w20': w20,
        'monthly_kwh_act': monthly_kwh_act, 'monthly_kwh_pred': monthly_kwh_pred,
        'bill_act': bill_act, 'bill_pred': bill_pred,
        'bill_err': bill_err, 'bill_err_pct': bill_err_pct,
        'tier_act': tier_act, 'tier_pred': tier_pred, 'tier_ok': tier_ok,
        'actual_slope': actual_slope, 'pred_slope': pred_slope,
        'grade': grade, 'verdict': verdict,
    }


def _log_metrics(m: dict, label: str = "evaluation") -> None:
    log.info("Model evaluation complete", extra={
        "label":          m['label'],
        "grade":          m['grade'],
        "verdict":        m['verdict'],
        "bill_err_lkr":   round(m['bill_err'], 2),
        "bill_err_pct":   round(m['bill_err_pct'], 2),
        "mae_kwh":        round(m['mae'], 4),
        "mape_pct":       round(m['mape'], 2),
        "within_10pct":   round(m['w10'], 1),
        "tier_correct":   m['tier_ok'],
        "tier_actual":    m['tier_act'],
        "tier_predicted": m['tier_pred'],
    })


# ============================================================
# STEP 12: Full prediction function + final monthly bill
# ============================================================
def predict_monthly_bill(device_id, last_billed_date, readings_df,
                         xgb_model, lgb_model, scaler, selected,
                         feat_bounds, clip_features_fn):
    lbd_utc = (pd.Timestamp(last_billed_date).tz_localize('UTC')
               if last_billed_date.tzinfo is None
               else pd.Timestamp(last_billed_date))
    cs  = lbd_utc.tz_convert(LOCAL_TIMEZONE).date()
    d14 = cs + timedelta(days=KNOWN_DAYS)
    d30 = cs + timedelta(days=TOTAL_DAYS)

    log.info("Generating monthly bill forecast", extra={
        "device_id":   device_id,
        "cycle_start": str(cs),
        "cycle_end":   str(d30),
    })

    seed_raw = readings_df[
        (readings_df['deviceId'] == device_id) &
        (readings_df['date'] >= cs) & (readings_df['date'] < d14)
    ].copy()
    if len(seed_raw) == 0:
        return {'error': f'No readings for {device_id} in {cs}→{d14}'}

    seed_daily = build_daily_features(seed_raw, cs)
    if seed_daily is None or len(seed_daily) < 7:
        return {'error': f'Seed data too small: {0 if seed_daily is None else len(seed_daily)} days'}

    actual_kwh  = float(seed_daily['daily_kwh'].sum())
    actual_bill = calculate_bill(actual_kwh)

    sensor_cols = [c for c in [
        'avg_power','max_power','min_power','std_power','median_power',
        'avg_voltage','std_voltage','avg_current','std_current',
        'peak_kwh','offpeak_kwh','night_kwh','midday_kwh',
        'peak_power','offpeak_power','night_power','midday_power',
        'power_cv','load_factor','power_spike_count','energy_entropy',
        'peak_to_offpeak_ratio','night_fraction','peak_fraction',
        'midday_fraction','power_range',
    ] if c in seed_daily.columns]

    dow_profile    = seed_daily.groupby('day_of_week')[sensor_cols].mean().to_dict(orient='index')
    overall_sensor = {c: float(seed_daily[c].mean()) for c in sensor_cols}

    hist       = list(seed_daily['daily_kwh'])
    cumul_kwh  = actual_kwh
    cumul_bill = actual_bill
    forecast   = []

    hist_cv  = np.std(hist)/np.mean(hist) if np.mean(hist) > 0 else 0
    low_var  = hist_cv < 0.02
    DOW_MULT = {0:0.96, 1:0.95, 2:0.96, 3:0.97, 4:1.00, 5:1.07, 6:1.09}
    np.random.seed(42)

    for day in range(KNOWN_DAYS + 1, TOTAL_DAYS + 1):
        h = np.array(hist)
        r3  = float(np.mean(h[-3:]))  if len(h)>=3  else float(np.mean(h))
        r7  = float(np.mean(h[-7:]))  if len(h)>=7  else float(np.mean(h))
        r14 = float(np.mean(h[-14:])) if len(h)>=14 else float(np.mean(h))
        r3s = float(np.std(h[-3:]))   if len(h)>=3  else 0.
        r7s = float(np.std(h[-7:]))   if len(h)>=7  else 0.
        r3x = float(np.max(h[-3:]))   if len(h)>=3  else float(np.max(h))
        r7x = float(np.max(h[-7:]))   if len(h)>=7  else float(np.max(h))
        r3n = float(np.min(h[-3:]))   if len(h)>=3  else float(np.min(h))
        r7n = float(np.min(h[-7:]))   if len(h)>=7  else float(np.min(h))

        def lag(n): return float(h[-n]) if len(h)>=n else float(np.mean(h))
        trend = float(np.polyfit(np.arange(len(h[-7:])), h[-7:], 1)[0]) \
                if len(h)>=3 else 0.

        fd  = cs + timedelta(days=day-1)
        dow = fd.weekday()
        sen = dow_profile.get(dow, overall_sensor)

        four = {f'fourier_sin_w{k}': np.sin(2*np.pi*k*day/7) for k in range(1,4)}
        four.update({f'fourier_cos_w{k}': np.cos(2*np.pi*k*day/7) for k in range(1,4)})

        row_dict = {
            'Day_of_Billing_Cycle': day, 'Cumulative_Bill': cumul_bill,
            'cycle_progress_pct': day/TOTAL_DAYS*100, 'days_remaining': TOTAL_DAYS-day,
            'rolling_mean_3d': r3,  'rolling_std_3d': r3s,
            'rolling_max_3d':  r3x, 'rolling_min_3d': r3n,
            'rolling_mean_7d': r7,  'rolling_std_7d': r7s,
            'rolling_max_7d':  r7x, 'rolling_min_7d': r7n,
            'rolling_mean_14d': r14,
            'rolling_std_14d':  float(np.std(h[-14:])) if len(h)>=14 else 0,
            'rolling_max_14d':  float(np.max(h[-14:])) if len(h)>=14 else float(np.max(h)),
            'rolling_min_14d':  float(np.min(h[-14:])) if len(h)>=14 else float(np.min(h)),
            'lag_1d': lag(1), 'lag_2d': lag(2), 'lag_3d': lag(3), 'lag_7d': lag(7),
            'trend_slope_7d': trend,
            **{c: sen.get(c, overall_sensor.get(c, 0)) for c in sensor_cols},
            'day_of_week': dow, 'is_weekend': int(dow>=5),
            'is_monday': int(dow==0), 'is_friday': int(dow==4),
            'projected_monthly_kwh': (cumul_kwh/day)*TOTAL_DAYS,
            **four,
        }
        feat_row = pd.DataFrame([row_dict])
        for sf in selected:
            if sf not in feat_row.columns: feat_row[sf] = 0.
        X_row    = scaler.transform(clip_features_fn(feat_row, feat_bounds, selected))
        pred_kwh = float(np.clip(predict_ensemble(xgb_model, lgb_model, X_row)[0], 0, None))

        if low_var:
            pred_kwh = max(pred_kwh * DOW_MULT.get(dow,1.) *
                           (1 + np.random.normal(0, 0.03)), 0.5)

        std_h  = max(float(np.std(hist)), float(np.mean(hist))*0.05)
        bs     = np.clip(pred_kwh + np.random.normal(0, std_h*0.2, 500), 0, None)
        lo_kwh = float(np.percentile(bs, 10))
        hi_kwh = float(np.percentile(bs, 90))

        prev        = cumul_bill
        hist.append(pred_kwh)
        cumul_kwh  += pred_kwh
        cumul_bill  = calculate_bill(cumul_kwh)

        forecast.append({
            'day': day, 'date': str(fd),
            'kwh': round(pred_kwh,3),
            'lower_kwh': round(lo_kwh,3), 'upper_kwh': round(hi_kwh,3),
            'daily_bill_LKR': round(cumul_bill - prev, 2),
            'cumulative_kwh': round(cumul_kwh,3),
            'cumulative_bill_LKR': round(cumul_bill,2),
            'is_weekend': bool(dow>=5),
        })

    fore_kwh   = sum(r['kwh'] for r in forecast)
    total_kwh  = actual_kwh + fore_kwh
    total_bill = calculate_bill(total_kwh)
    fore_bill  = total_bill - actual_bill

    lo_tot  = actual_kwh + sum(r['lower_kwh'] for r in forecast)
    hi_tot  = actual_kwh + sum(r['upper_kwh'] for r in forecast)

    tier     = kwh_to_tier(total_kwh)
    t_lo, t_hi = BILL_TIERS[tier]
    dist_lo  = total_bill - t_lo
    dist_hi  = t_hi - total_bill if t_hi != float('inf') else float('inf')

    log.info("Monthly bill forecast complete", extra={
        "device_id":        device_id,
        "actual_kwh_d1_14": round(actual_kwh, 3),
        "forecast_kwh":     round(fore_kwh, 3),
        "total_kwh":        round(total_kwh, 3),
        "total_bill_lkr":   round(total_bill, 2),
        "tier":             tier,
    })

    seed_bd = []
    for _, row in seed_daily.iterrows():
        seed_bd.append({
            'day': int(row['Day_of_Billing_Cycle']), 'date': str(row['date']),
            'kwh': round(float(row['daily_kwh']),3),
            'daily_bill_LKR': round(float(row['daily_bill']),2),
            'cumulative_kwh': round(float(row['cumulative_kwh']),3),
            'cumulative_bill_LKR': round(float(row['Cumulative_Bill']),2),
            'coverage_pct': round(float(row['coverage_pct']),1),
            'low_coverage': bool(row['low_coverage']),
        })

    return {
        'deviceId': device_id,
        'billing_cycle': {
            'start': str(cs), 'end': str(d30), 'timezone': LOCAL_TIMEZONE,
            'lastBilledDate': str(last_billed_date.date() if hasattr(last_billed_date, 'date') else last_billed_date),
            'source': 'staff panel (users collection)',
        },
        'actual_D1_14': {
            'days': len(seed_daily),
            'total_kwh': round(actual_kwh,3),
            'total_bill_LKR': round(actual_bill,2),
            'avg_daily_kwh': round(actual_kwh/len(seed_daily),3),
            'daily_breakdown': seed_bd,
        },
        'forecast_D15_30': {
            'days': len(forecast),
            'total_kwh': round(fore_kwh,3),
            'total_bill_LKR': round(fore_bill,2),
            'daily_breakdown': forecast,
        },
        'final_monthly_bill': {
            'formula': f"{actual_kwh:.3f} (actual D1–14) + {fore_kwh:.3f} (predicted D15–30) = {total_kwh:.3f} kWh",
            'total_kwh': round(total_kwh,3),
            'bill_LKR': round(total_bill,2),
            'bill_lower_LKR': round(calculate_bill(lo_tot),2),
            'bill_upper_LKR': round(calculate_bill(hi_tot),2),
            'tier': tier,
            'tier_margin': (
                f"LKR {dist_lo:,.0f} above lower bound, "
                + (f"LKR {dist_hi:,.0f} below upper bound" if dist_hi != float('inf')
                   else "no upper bound (top tier)")
            ),
        },
    }


# ============================================================
# CONCEPT DRIFT DETECTION
# ============================================================
def _check_concept_drift(
    train_scores: np.ndarray,
    test_scores: np.ndarray,
    device_id: str,
) -> dict:
    mean_diff = float(abs(test_scores.mean() - train_scores.mean()))
    std_diff  = float(abs(test_scores.std()  - train_scores.std()))
    drift_detected = mean_diff > 0.05 or std_diff > 0.02

    result = {
        "drift_detected": drift_detected,
        "mean_diff":  round(mean_diff, 4),
        "std_diff":   round(std_diff, 4),
        "train_mean": round(float(train_scores.mean()), 4),
        "test_mean":  round(float(test_scores.mean()), 4),
    }

    if drift_detected:
        log.warning("Concept drift detected", extra={"device_id": device_id, **result})
    else:
        log.info("No significant concept drift", extra={"device_id": device_id, **result})

    return result


# ============================================================
# STEP 14: Save predictions to MongoDB (upsert)
# ============================================================
def _save_predictions(records: list, predictions_col) -> None:
    saved = 0
    for record in records:
        device_id = record.get("deviceId", "unknown")
        try:
            predictions_col.replace_one(
                {"deviceId": device_id},
                record,
                upsert=True,
            )
            saved += 1
            log.info("Prediction saved", extra={"device_id": device_id})
        except Exception as exc:
            log.error("Failed to save prediction", extra={
                "device_id": device_id, "error": str(exc),
            })

    log.info("All predictions persisted", extra={"saved": saved, "total": len(records)})


# ============================================================
# MAIN PIPELINE
# ============================================================
def run_pipeline(device_id: str) -> dict:
    log.info("Bill prediction pipeline started", extra={
        "device_id": device_id,
        "env": settings.environment,
        "version": "v9",
    })
    # FIX Bug 3: the _set_pipeline_status(device_id, "running") call that
    # previously appeared here has been removed.  main.py now performs the
    # initial "running" write atomically inside trigger_pipeline() BEFORE
    # queuing this subprocess.  A second write here was redundant, widened
    # the race window, and could overwrite a newer status already set by a
    # concurrent request that legitimately received a 409.  This function
    # only writes "done" or "error" — it never writes "running".

    try:
        # Step 1 — Connect
        db, readings_col, users_col, predictions_col = _connect(device_id)

        # Step 2 — Load user / billing cycle from users collection (staff panel)
        users_df = _load_users(device_id, readings_col, users_col)

        # Step 3 — Load + preprocess raw readings (device-filtered)
        readings_df = _load_readings(device_id, readings_col, users_df)

        # Step 5 — Build train / test splits
        all_train_df, all_test_df = _build_splits(device_id, users_df, readings_df)

        # Step 6 — IQR outlier removal on training set
        all_train_df = _remove_outliers(all_train_df)

        # Step 7 — Automated feature selection
        selected, feat_bounds, scaler, X_train, y_train, clip_features_fn = \
            _select_features(all_train_df)

        X_test = y_test = None
        if len(all_test_df) >= 3:
            X_test = scaler.transform(clip_features_fn(all_test_df, feat_bounds, selected))
            y_test = all_test_df[TARGET_COL].values

        # Step 8 — Walk-forward CV hyperparameter search
        best_params = _tune_hyperparams(X_train, y_train)

        # Step 9 — Train final model
        xgb_model, lgb_model = _train_model(X_train, y_train, best_params)

        # Save model artifacts
        _save_model_artifacts(xgb_model, scaler, selected, device_id)

        # Step 10 — Test set evaluation
        xgb_fit     = None
        y_pred_test = None
        seed_kwh_eval = 0.0

        if X_test is not None and len(y_test) >= 3:
            y_pred_test = predict_ensemble(xgb_model, lgb_model, X_test)

            for _, user in users_df.iterrows():
                cs  = user['lastBilledDate'].tz_convert(LOCAL_TIMEZONE).date()
                d14 = cs + timedelta(days=KNOWN_DAYS)
                seed_r = readings_df[
                    (readings_df['deviceId'] == user['deviceId']) &
                    (readings_df['date'] >= cs) & (readings_df['date'] < d14)
                ]
                sd = build_daily_features(seed_r, cs)
                if sd is not None:
                    seed_kwh_eval = float(sd['daily_kwh'].sum())
                break

            xgb_fit = compute_metrics(y_test, y_pred_test, seed_kwh_eval, 'XGBoost v9')
            _log_metrics(xgb_fit, label="test_set_d15_30")

        # Step 11 — Concept drift check
        if X_test is not None and y_pred_test is not None:
            train_residuals = np.abs(y_train - predict_ensemble(xgb_model, lgb_model, X_train))
            test_residuals  = np.abs(y_test  - y_pred_test)
            _check_concept_drift(train_residuals, test_residuals, device_id)

        # Step 12 — Generate full monthly bill prediction
        records = []
        for _, user in users_df.iterrows():
            result = predict_monthly_bill(
                user['deviceId'], user['lastBilledDate'], readings_df,
                xgb_model, lgb_model, scaler, selected, feat_bounds, clip_features_fn,
            )
            if 'error' not in result:
                records.append({
                    **result,
                    'created_at': datetime.now(timezone.utc),
                    'model': 'v9',
                })
            else:
                log.warning("Prediction failed for device", extra={
                    "device_id": user['deviceId'], "error": result['error'],
                })

        # Step 13 — Persist to MongoDB
        if records:
            _save_predictions(records, predictions_col)

        # FIX — Issue 9 (silent "done" with zero records saved):
        #
        # Previously the pipeline always set status "done" here, even when
        # records=[] because predict_monthly_bill returned {'error': ...}
        # (e.g. fewer than 7 seed days available in the billing window).
        # main.py would then also set "done" on subprocess returncode==0.
        #
        # From the frontend's perspective the sequence was:
        #   1. Poll /pipeline-status → "done"
        #   2. Fetch /api/predictions/{device_id} → 404 (nothing saved)
        #   3. 404 silently treated as "no prediction yet" → button reappears
        #   4. User clicks again → same outcome → infinite frustrating loop
        #
        # Fix: when records is empty the pipeline completed without producing
        # a usable prediction.  We set status "error" with a descriptive
        # message so:
        #   • The frontend shows the error banner instead of resetting to ready
        #   • Staff can diagnose the problem (not enough data yet)
        #   • main.py's subprocess handler also sets "error" on returncode != 0
        #     but since we sys.exit(1) below, returncode will be non-zero
        #     and main.py's own _set_pipeline_status("error") will fire too —
        #     both writes use replace_one upsert so the last write wins, and
        #     both carry the same "error" status, so this is harmless.
        if not records:
            error_msg = (
                "Pipeline completed but produced no prediction. "
                "The billing cycle requires at least 7 days of sensor readings "
                f"after lastBilledDate. Check that device '{device_id}' has been "
                "transmitting data since the billing date was set."
            )
            log.error("Pipeline produced zero predictions — setting error status", extra={
                "device_id": device_id,
                "error":     error_msg,
            })
            _set_pipeline_status(device_id, "error", error=error_msg)
            # Exit non-zero so main.py's subprocess handler also sees a failure
            sys.exit(1)

        summary = {
            "device_id":     device_id,
            "status":        "done",
            "records_saved": len(records),
            "grade":         xgb_fit['grade']   if xgb_fit else "N/A",
            "verdict":       xgb_fit['verdict'] if xgb_fit else "N/A",
            "bill_err_pct":  round(xgb_fit['bill_err_pct'], 2) if xgb_fit else None,
            "mae_kwh":       round(xgb_fit['mae'], 4)          if xgb_fit else None,
        }

        _set_pipeline_status(device_id, "done")
        log.info("Bill prediction pipeline complete", extra=summary)
        return summary

    except Exception as exc:
        log.error("Bill prediction pipeline failed", extra={
            "device_id":  device_id,
            "error":      str(exc),
            "error_type": type(exc).__name__,
        }, exc_info=True)
        _set_pipeline_status(device_id, "error", error=str(exc))
        raise


# ============================================================
# CLI ENTRY POINT
# ============================================================
_ALLOWED_DEVICE_ID_CHARS = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
)
_DEVICE_ID_MAX_LEN = 64


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Wattnage electricity bill prediction pipeline — v9",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example:\n"
            "  python BillPrediction.py --device-id 000000000000\n\n"
            "Prerequisites:\n"
            "  The device must be assigned to a customer account AND\n"
            "  a staff member must have set the lastBilledDate via the staff panel.\n"
        ),
    )
    parser.add_argument(
        "--device-id",
        required=True,
        help="Device ID to process (alphanumeric, hyphens, underscores only)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if (
        not args.device_id
        or len(args.device_id) > _DEVICE_ID_MAX_LEN
        or not all(c in _ALLOWED_DEVICE_ID_CHARS for c in args.device_id)
    ):
        log.error(
            "Invalid device_id — use only alphanumeric characters, hyphens, underscores",
            extra={"device_id": args.device_id},
        )
        sys.exit(1)

    try:
        result = run_pipeline(device_id=args.device_id)
        log.info("Summary", extra=result)
        sys.exit(0)
    except Exception as exc:
        log.error("Pipeline failed", extra={"error": str(exc)})
        sys.exit(1)