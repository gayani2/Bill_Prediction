"""
config.py — WattNage Bill Prediction ML Service
Reads all settings from environment variables (loaded from .env by python-dotenv).
Every variable name here matches EXACTLY what is in your ML .env file.
"""

import os
from dotenv import load_dotenv

# Load .env file from the same directory as this file
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))


class Settings:
    # ── MongoDB ──────────────────────────────────────────────────
    # Maps to:  MONGO_URI  in your .env
    mongo_uri: str = os.environ["MONGO_URI"]

    # Maps to:  DB_NAME  in your .env  (default: Test_ML)
    mongo_db_name: str = os.getenv("DB_NAME", "Test_ML")

    # Maps to:  READINGS_COLLECTION  in your .env  (default: test)
    mongo_readings_collection: str = os.getenv("READINGS_COLLECTION", "test")

    # Maps to:  USERS_COLLECTION  in your .env  (default: users)
    mongo_users_collection: str = os.getenv("USERS_COLLECTION", "users")

    # Maps to:  PREDICTIONS_COLLECTION  in your .env  (default: bill_predictions_30day)
    mongo_predictions_collection: str = os.getenv("PREDICTIONS_COLLECTION", "bill_predictions_30day")

    # ── Security ─────────────────────────────────────────────────
    # Maps to:  API_KEY  in your .env
    api_key: str = os.environ["API_KEY"]

    # Maps to:  INTERNAL_SECRET  in your .env
    internal_secret: str = os.environ["INTERNAL_SECRET"]

    # ── CORS ─────────────────────────────────────────────────────
    # Maps to:  ALLOWED_ORIGINS  in your .env
    # Supports comma-separated or JSON array format
    @property
    def allowed_origins(self) -> list:
        raw = os.getenv("ALLOWED_ORIGINS", "http://localhost:5000")
        raw = raw.strip()
        if raw.startswith("["):
            import json
            try:
                return json.loads(raw)
            except Exception:
                pass
        # Comma-separated
        return [o.strip() for o in raw.split(",") if o.strip()]

    # ── Operational ──────────────────────────────────────────────
    # Maps to:  ENVIRONMENT  in your .env
    environment: str = os.getenv("ENVIRONMENT", "production")

    # Maps to:  ENABLE_DOCS  in your .env
    @property
    def enable_docs(self) -> bool:
        return os.getenv("ENABLE_DOCS", "false").lower() == "true"

    # Maps to:  MODEL_ARTIFACT_PATH  in your .env
    model_artifact_path: str = os.getenv("MODEL_ARTIFACT_PATH", "./model_artifacts")

    # Maps to:  LOG_LEVEL  in your .env
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    # Maps to:  STALE_SECONDS  in your .env
    stale_seconds: int = int(os.getenv("STALE_SECONDS", "1800"))


settings = Settings()
