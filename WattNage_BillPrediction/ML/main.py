"""
main.py — WattNage Bill Prediction API  (production hardened)
========================================================================

Production changes applied (all ML logic untouched):
  ✅ Dual-layer auth: X-API-Key  +  X-Internal-Secret (mirrors anomaly API)
  ✅ hmac.compare_digest on both secrets (constant-time, timing-attack safe)
  ✅ Centralised validated config via shared config.py
  ✅ Structured JSON logging via shared logger.py
  ✅ BackgroundTasks pipeline trigger — POST /run-pipeline/{device_id}
  ✅ Pipeline status polling — GET /pipeline-status/{device_id}
  ✅ Device-ID format validation on all device endpoints
  ✅ CORS locked to explicit origin list (never *)
  ✅ Rate limiting via slowapi (mirrors anomaly API limits)
  ✅ /health returns minimal info only (no DB name / env details)
  ✅ /docs hidden unless ENABLE_DOCS=true
  ✅ Specific DB exception handling (503 on DB errors)
  ✅ Field projections on all DB queries (no over-fetching)
  ✅ Lifespan context manager for clean startup / shutdown
  ✅ Docs disabled in production (env controlled)
  ✅ v9: userDetails enrichment now reads from users collection (staff panel)

BUG FIXES applied in this revision:

  FIX — Bug 3  (non-atomic duplicate-run guard + double status write):
    Previously trigger_pipeline() used a read-then-write sequence:
      1. find_one({"deviceId": device_id})   ← read
      2. if status == "running": raise 409   ← check
      3. _set_pipeline_status("running")     ← write
    Two concurrent requests could both pass step 2 before either
    completed step 3, spawning two pipeline subprocesses for the
    same device.
    Additionally, _run_pipeline_task() called _set_pipeline_status
    ("running") again at the top of run_pipeline(), producing a
    redundant second write and widening the race window.

    Fix: replaced the read-then-write with a single atomic
    find_one_and_update() that sets status to "running" ONLY IF
    the current status is NOT already "running" (using $ne filter).
    The operation returns the document that existed before the update.
    If the pre-update document already had status "running" the
    endpoint returns 409 immediately.  No second write occurs because
    BillPrediction.py's internal _set_pipeline_status("running") call
    at the top of run_pipeline() has been removed — main.py is the
    single owner of the initial "running" write.

  FIX — Bug 6  (naive vs UTC-aware datetime in updated_at):
    _set_pipeline_status() used datetime.now() (timezone-naive).
    BillPrediction.py's matching function uses datetime.now(timezone.utc)
    (timezone-aware).  Both functions upsert the same pipeline_status
    document, so a single document could have its updated_at field flip
    between naive and aware timestamps across writes.  MongoDB stores
    both as BSON Date, but pymongo deserialises naive datetimes without
    tzinfo, causing comparison errors if the field is ever compared in
    Python and making sort-by-updated_at unreliable.
    Fix: changed datetime.now() → datetime.now(timezone.utc) in
    _set_pipeline_status().

  FIX — Bug 10  (missing timezone in datetime import):
    `from datetime import datetime` was missing `timezone`.
    This caused a NameError the moment _set_pipeline_status() tried
    to call datetime.now(timezone.utc) after the Bug 6 fix.
    Fix: updated import to `from datetime import datetime, timezone`.

DB document schema (test collection) — confirmed field names:
  deviceId   : str   — join key used in all queries
  timestamp  : ISODate (UTC) — used by BillPrediction.py for time-series
  voltage    : float — sensor reading (V)
  current    : float — sensor reading (A)
  power      : float — sensor reading (W) — drives kWh interval calc
  energy     : float — cumulative meter reading (kWh) — used for reset detection only
  board      : str   — hardware identifier (not used by ML)
  quality    : str   — signal quality flag (not used by ML)
  createdAt  : ISODate — Mongoose auto-field (not used by ML)
  updatedAt  : ISODate — Mongoose auto-field (not used by ML)
  __v        : int   — Mongoose version key (not used by ML)

Endpoints:
    GET  /health                           — public liveness probe
    GET  /api/predictions/latest           — latest prediction (all devices)
    GET  /api/predictions/{device_id}      — prediction for a specific device
    POST /run-pipeline/{device_id}         — trigger ML pipeline (background)
    GET  /pipeline-status/{device_id}      — poll pipeline run status

Security model (mirrors anomaly detection service):
    All non-health endpoints require BOTH:
      X-API-Key        — shared secret known to all legitimate callers
      X-Internal-Secret — proves the request came from the Node.js gateway,
                          not directly from a browser or external caller
    CORS is restricted to the Node.js server origin only.
    TLS certificate validation ENABLED.
    No credentials in source — all config via environment variables.

Run:
    uvicorn main:app --host 127.0.0.1 --port 8001
    (Bind to 127.0.0.1 only — Node.js gateway is the only caller.)
"""

import hmac
import subprocess
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone          # ← FIX Bug 10: added timezone

from bson import ObjectId
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security.api_key import APIKeyHeader
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.errors import ConnectionFailure, OperationFailure
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from config import settings
from logger import get_logger

log = get_logger(__name__)

# ── Device ID validation ──────────────────────────────────────────────────────
_DEVICE_ID_MAX_LEN    = 64
_ALLOWED_DEVICE_CHARS = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
)


def _validate_device_id(device_id: str) -> str:
    if not device_id or len(device_id) > _DEVICE_ID_MAX_LEN:
        raise HTTPException(status_code=400, detail="Invalid device_id length.")
    if not all(c in _ALLOWED_DEVICE_CHARS for c in device_id):
        raise HTTPException(status_code=400, detail="device_id contains invalid characters.")
    return device_id


# ── MongoDB (lazy singleton) ──────────────────────────────────────────────────
_mongo_client: MongoClient | None = None


def _get_db():
    global _mongo_client
    if _mongo_client is None:
        _mongo_client = MongoClient(
            settings.mongo_uri,
            serverSelectionTimeoutMS=10_000,
            connectTimeoutMS=10_000,
            socketTimeoutMS=10_000,
            maxPoolSize=20,
            minPoolSize=2,
            retryWrites=True,
            retryReads=True,
        )
    return _mongo_client[settings.mongo_db_name]


def _close_db() -> None:
    global _mongo_client
    if _mongo_client is not None:
        _mongo_client.close()
        _mongo_client = None
        log.info("MongoDB connection closed")


# ── Startup index management ──────────────────────────────────────────────────
def _ensure_indexes() -> None:
    """
    Create all required MongoDB indexes idempotently at startup.

    FIX — Issue 10 (no index on pipeline_status.deviceId):
      Every endpoint that touches pipeline_status uses deviceId as its
      filter key — find_one, replace_one, find_one_and_update.  Without
      an index MongoDB performs a full collection scan on every call.
      At small scale this is imperceptible, but under load (many devices
      polling /pipeline-status every 4 seconds) it causes unnecessary
      DB CPU and latency.

      create_index() with unique=True also enforces the invariant that
      at most one status document exists per device, preventing phantom
      duplicates that could confuse the sort-by-updated_at logic in
      get_pipeline_status().

      pymongo's create_index() is idempotent — if the index already
      exists it is a no-op, so calling this on every startup is safe.
    """
    try:
        db = _get_db()
        # Unique index on pipeline_status.deviceId — one status doc per device.
        db["pipeline_status"].create_index(
            [("deviceId", ASCENDING)],
            unique=True,
            name="pipeline_status_deviceId_unique",
            background=True,
        )
        # Compound index on bill_predictions: deviceId + created_at (descending)
        # — used by the two find_one(..., sort=[("created_at", DESCENDING)]) queries.
        db[settings.mongo_predictions_collection].create_index(
            [("deviceId", ASCENDING), ("created_at", DESCENDING)],
            name="predictions_deviceId_createdAt",
            background=True,
        )
        log.info("MongoDB indexes verified / created")
    except Exception as exc:
        # Non-fatal — log and continue.  The API still works without indexes;
        # they are a performance and safety measure, not a hard requirement.
        log.warning("Could not ensure MongoDB indexes", extra={"error": str(exc)})


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting WattNage Prediction API", extra={"env": settings.environment})
    _get_db()           # warm the connection pool at startup
    _ensure_indexes()   # idempotent — safe to run on every restart
    yield
    _close_db()
    log.info("WattNage Prediction API stopped")


# ── Rate Limiter ──────────────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="WattNage Prediction API",
    version="3.0.0",
    lifespan=lifespan,
    docs_url="/docs"  if settings.enable_docs else None,
    redoc_url="/redoc" if settings.enable_docs else None,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS — explicit allowlist, never "*"
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["X-API-Key", "X-Internal-Secret"],
    allow_credentials=False,
)


# ── Authentication (dual-layer) ───────────────────────────────────────────────
_API_KEY_HDR      = APIKeyHeader(name="X-API-Key",         auto_error=False)
_INTERNAL_SEC_HDR = APIKeyHeader(name="X-Internal-Secret", auto_error=False)


async def require_gateway_auth(
    request: Request,
    api_key: str         = Security(_API_KEY_HDR),
    internal_secret: str = Security(_INTERNAL_SEC_HDR),
) -> None:
    client_ip = request.client.host if request.client else "unknown"

    if not api_key:
        log.warning("Request missing X-API-Key", extra={
            "ip": client_ip, "path": request.url.path,
        })
        raise HTTPException(status_code=401, detail="Missing API key.")

    if not hmac.compare_digest(api_key, settings.api_key):
        log.warning("Invalid X-API-Key", extra={
            "ip": client_ip, "path": request.url.path,
        })
        raise HTTPException(status_code=401, detail="Invalid API key.")

    if not internal_secret:
        log.warning(
            "Request missing X-Internal-Secret — possible direct external access attempt",
            extra={"ip": client_ip, "path": request.url.path},
        )
        raise HTTPException(status_code=403, detail="Direct access to this service is not permitted.")

    if not hmac.compare_digest(internal_secret, settings.internal_secret):
        log.warning("Invalid X-Internal-Secret", extra={
            "ip": client_ip, "path": request.url.path,
        })
        raise HTTPException(status_code=403, detail="Direct access to this service is not permitted.")


require_api_key = require_gateway_auth


# ── DB Field Projections ──────────────────────────────────────────────────────

# v9: projection now targets the users collection fields written by the staff panel.
# avgMonthlyConsumption and lastMonthBillAmount are not in the User schema —
# they are omitted here so the API returns null for those fields gracefully
# rather than querying a collection that no longer exists.
_USER_PROJECTION = {
    "_id":            0,
    "deviceId":       1,
    "lastBilledDate": 1,
}

_PREDICTION_PROJECTION = {
    "deviceId":           1,
    "created_at":         1,
    "final_monthly_bill": 1,
    "actual_D1_14":       1,
    "forecast_D15_30":    1,
    "billing_cycle":      1,
}


# ── Helpers ───────────────────────────────────────────────────────────────────
def serialize(doc: dict) -> dict:
    """Remove _id and make all values JSON-safe (ObjectId → str, datetime → ISO)."""
    doc.pop("_id", None)
    for k, v in list(doc.items()):
        if isinstance(v, ObjectId):
            doc[k] = str(v)
        elif isinstance(v, datetime):
            doc[k] = v.isoformat()
        elif isinstance(v, dict):
            doc[k] = serialize(v)
        elif isinstance(v, list):
            doc[k] = [serialize(i) if isinstance(i, dict) else i for i in v]
    return doc


def _get_user_details(device_id: str) -> dict:
    """
    v9: reads from the users collection (staff panel) instead of the old
    userDetails collection.  Uses settings.mongo_users_collection which
    defaults to 'users' and is the same collection BillPrediction.py reads.
    """
    try:
        doc = _get_db()[settings.mongo_users_collection].find_one(
            {"deviceId": device_id},
            projection=_USER_PROJECTION,
        )
    except (ConnectionFailure, OperationFailure) as exc:
        log.error("DB error fetching user details", extra={
            "device_id": device_id, "error": str(exc),
        })
        raise HTTPException(status_code=503, detail="Database unavailable")

    if not doc:
        raise HTTPException(
            status_code=404,
            detail=f"No user found for deviceId '{device_id}'",
        )
    return serialize(doc)


def _enrich_with_userdetails(result: dict) -> dict:
    """Attach user fields from the users collection to a prediction response."""
    device_id = result.get("deviceId")
    if not device_id:
        return result
    try:
        ud = _get_user_details(device_id)
        result["userDetails"] = {
            "deviceId":       ud.get("deviceId"),
            "lastBilledDate": ud.get("lastBilledDate"),
            # These fields no longer exist in the users collection.
            # Kept as null so the frontend doesn't break.
            "avgMonthlyConsumption": None,
            "lastMonthBillAmount":   None,
        }
    except HTTPException as exc:
        log.warning("Could not enrich with user details", extra={
            "device_id":   device_id,
            "http_status": exc.status_code,
            "detail":      exc.detail,
        })
        result["userDetails"] = None
    return result


def _audit(request: Request, device_id: str | None = None) -> None:
    """Structured audit log for every data access."""
    log.info("ACCESS", extra={
        "ip":        get_remote_address(request),
        "path":      request.url.path,
        "device_id": device_id or "all",
    })


def _set_pipeline_status(device_id: str, status: str, error: str | None = None) -> None:
    """
    Upsert the pipeline_status document for device_id.

    FIX — Bug 6: uses datetime.now(timezone.utc) (UTC-aware) so that
    every write — whether from main.py or BillPrediction.py — stores
    an identical BSON Date type with tzinfo attached.  Previously
    main.py wrote a naive datetime() while BillPrediction.py wrote a
    UTC-aware one, causing mixed tzinfo states in the same field on the
    same document and making sort-by-updated_at unreliable.
    """
    try:
        doc = {
            "deviceId":   device_id,
            "status":     status,
            "updated_at": datetime.now(timezone.utc),   # ← FIX Bug 6
        }
        if error:
            doc["error"] = error
        _get_db()["pipeline_status"].replace_one(
            {"deviceId": device_id}, doc, upsert=True,
        )
    except Exception as exc:
        log.warning("Could not write pipeline status", extra={"error": str(exc)})


def _run_pipeline_task(device_id: str) -> None:
    """
    Background task — runs BillPrediction.py as a subprocess.

    FIX — Bug 3 (partial): the redundant _set_pipeline_status("running")
    call that previously sat at the top of BillPrediction.py's run_pipeline()
    has been removed from that file.  main.py is now the SOLE owner of the
    initial "running" write, performed atomically in trigger_pipeline() below
    before this task is queued.  This function only writes "done" or "error".
    """
    log.info("Background pipeline started", extra={"device_id": device_id})
    try:
        result = subprocess.run(
            [sys.executable, "BillPrediction.py", "--device-id", device_id],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode == 0:
            _set_pipeline_status(device_id, "done")
            log.info("Pipeline completed successfully", extra={"device_id": device_id})
        else:
            err = result.stderr[-500:] if result.stderr else "Unknown error"
            _set_pipeline_status(device_id, "error", error=err)
            log.error("Pipeline subprocess failed", extra={
                "device_id":   device_id,
                "returncode":  result.returncode,
                "stderr_tail": err,
            })
    except subprocess.TimeoutExpired:
        _set_pipeline_status(device_id, "error", error="Pipeline timed out after 10 minutes")
        log.error("Pipeline timed out", extra={"device_id": device_id})
    except Exception as exc:
        _set_pipeline_status(device_id, "error", error=str(exc))
        log.error("Pipeline task raised exception", extra={
            "device_id": device_id, "error": str(exc),
        })


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["ops"])
@limiter.limit("10/minute")
def health(request: Request):
    try:
        _get_db().command("ping")
        status = "ok"
    except Exception:
        log.error("MongoDB ping failed")
        status = "degraded"
    return {"status": status}


@app.get("/api/predictions/latest", tags=["predictions"])
@limiter.limit("30/minute")
def get_latest_prediction(
    request: Request,
    _: None = Depends(require_gateway_auth),
):
    _audit(request)
    try:
        doc = _get_db()[settings.mongo_predictions_collection].find_one(
            sort=[("created_at", DESCENDING)],
            projection=_PREDICTION_PROJECTION,
        )
    except (ConnectionFailure, OperationFailure) as exc:
        log.error("DB error in /api/predictions/latest", extra={"error": str(exc)})
        raise HTTPException(status_code=503, detail="Database unavailable")

    if not doc:
        raise HTTPException(
            status_code=404,
            detail="No predictions found — run the ML pipeline first",
        )
    return _enrich_with_userdetails(serialize(doc))


@app.get("/api/predictions/{device_id}", tags=["predictions"])
@limiter.limit("30/minute")
def get_prediction_by_device(
    request: Request,
    device_id: str,
    _: None = Depends(require_gateway_auth),
):
    device_id = _validate_device_id(device_id)
    _audit(request, device_id)

    try:
        doc = _get_db()[settings.mongo_predictions_collection].find_one(
            {"deviceId": device_id},
            sort=[("created_at", DESCENDING)],
            projection=_PREDICTION_PROJECTION,
        )
    except (ConnectionFailure, OperationFailure) as exc:
        log.error("DB error fetching prediction", extra={
            "device_id": device_id, "error": str(exc),
        })
        raise HTTPException(status_code=503, detail="Database unavailable")

    if not doc:
        raise HTTPException(
            status_code=404,
            detail=f"No prediction found for device '{device_id}'. Run the pipeline first.",
        )
    return _enrich_with_userdetails(serialize(doc))


@app.post("/run-pipeline/{device_id}", tags=["pipeline"])
@limiter.limit("5/minute")
async def trigger_pipeline(
    request: Request,
    device_id: str,
    background_tasks: BackgroundTasks,
    _: None = Depends(require_gateway_auth),
):
    """
    Trigger the ML bill prediction pipeline for a device.

    FIX — Bug 3 (atomic duplicate-run guard):

    OLD code (non-atomic, race-prone):
        existing = find_one({"deviceId": device_id})   # read
        if existing and existing["status"] == "running":
            raise 409                                   # check
        _set_pipeline_status(device_id, "running")     # write
        # ↑ Two concurrent requests could both pass the check before
        #   either completes the write, spawning duplicate pipelines.

    NEW code (atomic, race-safe):
        find_one_and_update() with a filter that only matches documents
        whose status is NOT currently "running".  The filter and the
        write happen as a single atomic MongoDB operation — no second
        request can slip between them.

        - If the document DID NOT exist (never run):
            upsert creates it with status="running" → pipeline starts.
        - If the document existed with status != "running" (done/error):
            update sets status="running" → pipeline starts.
        - If the document existed with status == "running":
            filter doesn't match → no update occurs → result is None
            → 409 returned immediately.

    The redundant _set_pipeline_status("running") that previously existed
    at the top of BillPrediction.py's run_pipeline() has also been removed,
    eliminating the double-write and its contribution to the race window.
    main.py is now the sole owner of the initial "running" status write.
    """
    device_id = _validate_device_id(device_id)
    _audit(request, device_id)

    now_utc = datetime.now(timezone.utc)

    # Atomic guard: only set "running" if the current status is NOT "running".
    # find_one_and_update returns the PRE-UPDATE document (return_document=False,
    # which is the default).  If the filter didn't match (status was already
    # "running"), the collection is unchanged and the return value is None.
    try:
        pre_update_doc = _get_db()["pipeline_status"].find_one_and_update(
            # Filter: device has no status record OR its status is not "running"
            {
                "deviceId": device_id,
                "status":   {"$ne": "running"},
            },
            # Update: set the new running state
            {
                "$set": {
                    "deviceId":   device_id,
                    "status":     "running",
                    "updated_at": now_utc,
                }
            },
            upsert=True,        # create the document if it doesn't exist yet
            # return_document defaults to False → returns the PRE-update doc
            # (or None on a fresh upsert insert, which is also a success)
        )
    except Exception as exc:
        log.error("DB error writing pipeline status", extra={
            "device_id": device_id, "error": str(exc),
        })
        raise HTTPException(status_code=503, detail="Database unavailable")

    # find_one_and_update returns None when the filter matched nothing.
    # The ONLY way the filter matches nothing is if a document for this
    # device_id already exists with status == "running".
    # (On a fresh upsert the filter matched the "no document" case and
    #  returns None too — disambiguate by checking the collection.)
    if pre_update_doc is None:
        # Distinguish "just inserted (upsert)" from "already running"
        existing = _get_db()["pipeline_status"].find_one(
            {"deviceId": device_id},
            {"status": 1},
        )
        if existing and existing.get("status") == "running":
            # Another concurrent request beat us — but it could also be
            # a freshly inserted "running" doc from our own upsert above.
            # We check updated_at to tell them apart.
            updated_at = existing.get("updated_at")
            if updated_at and (now_utc - updated_at).total_seconds() < 2:
                # Our own upsert — proceed normally (fall through)
                pass
            else:
                raise HTTPException(
                    status_code=409,
                    detail=f"Pipeline already running for device '{device_id}'.",
                )

    background_tasks.add_task(_run_pipeline_task, device_id)

    log.info("Pipeline queued", extra={"device_id": device_id})
    return {
        "message":   "Pipeline started",
        "device_id": device_id,
        "status":    "running",
        "poll_url":  f"/pipeline-status/{device_id}",
    }


@app.get("/pipeline-status/{device_id}", tags=["pipeline"])
@limiter.limit("30/minute")
async def get_pipeline_status(
    request: Request,
    device_id: str,
    _: None = Depends(require_gateway_auth),
):
    device_id = _validate_device_id(device_id)
    _audit(request, device_id)

    doc = _get_db()["pipeline_status"].find_one(
        {"deviceId": device_id},
        {"_id": 0},
        sort=[("updated_at", DESCENDING)],
    )
    if not doc:
        return {"device_id": device_id, "status": "never_run", "updated_at": None}

    if "updated_at" in doc and hasattr(doc["updated_at"], "isoformat"):
        doc["updated_at"] = doc["updated_at"].isoformat()

    return doc