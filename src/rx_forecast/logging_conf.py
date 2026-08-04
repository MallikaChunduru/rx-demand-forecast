"""Structured JSON logging for library code.

Every log line is a single JSON object so downstream log pipelines can parse
records without regex. Use get_logger(__name__) and pass structured context
via the ``ctx`` extra, e.g. log.info("fit_done", extra={"ctx": {"sku": "SKU-01"}}).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time


class JsonFormatter(logging.Formatter):
    """Format log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        ctx = getattr(record, "ctx", None)
        if isinstance(ctx, dict):
            payload.update(ctx)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    """Return a logger writing JSON lines to stderr.

    Log level is controlled by the RX_LOG_LEVEL environment variable
    (default INFO) so library verbosity is never hardcoded.
    """
    global _CONFIGURED
    root = logging.getLogger("rx_forecast")
    if not _CONFIGURED:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)
        root.setLevel(os.environ.get("RX_LOG_LEVEL", "INFO").upper())
        root.propagate = False
        _CONFIGURED = True
    if name.startswith("rx_forecast"):
        return logging.getLogger(name)
    return logging.getLogger(f"rx_forecast.{name}")
