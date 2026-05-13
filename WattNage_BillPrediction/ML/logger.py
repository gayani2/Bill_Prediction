"""
logger.py — WattNage structured JSON logger
Used by both main.py and BillPrediction.py
"""

import logging
import json
import os


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_record = {
            "level":   record.levelname,
            "name":    record.name,
            "message": record.getMessage(),
        }
        # Merge any extra= dict fields passed to log calls
        extra = {
            k: v for k, v in record.__dict__.items()
            if k not in logging.LogRecord.__dict__ and k not in (
                "message", "asctime", "exc_info", "exc_text", "stack_info",
                "levelname", "levelno", "pathname", "filename", "module",
                "funcName", "created", "msecs", "relativeCreated",
                "thread", "threadName", "processName", "process", "name",
                "msg", "args",
            )
        }
        if extra:
            log_record.update(extra)
        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_record)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonFormatter())
        logger.addHandler(handler)
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    logger.setLevel(getattr(logging, level, logging.INFO))
    return logger
