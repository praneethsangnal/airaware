"""Hourly forecast with the live model (models/current.json)."""
from __future__ import annotations

import os

from airaware.common import emit_metric, get_storage, log
from airaware.inference import run_inference


def handler(event, context):
    event = event or {}
    threshold = float(os.environ.get("ALERT_PM25_THRESHOLD", "120"))
    result = run_inference(get_storage(), as_of=event.get("as_of"), threshold=threshold)
    emit_metric("ForecastRows", result.get("rows", 0))
    emit_metric("AlertsSent", len(result.get("alerts", [])))
    log("inference_done", **result)
    return result
