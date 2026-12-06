"""Raw JSON -> validated silver Parquet + quarantine, then trigger inference."""
from __future__ import annotations

from airaware.common import emit_metric, get_storage, invoke_async, log
from airaware.pipeline import run_transform
from airaware.timeutil import floor_hour, utc_now


def handler(event, context):
    now = floor_hour(event.get("now") or utc_now())
    stats = run_transform(get_storage(), event["openaq_key"], event["weather_key"], now=now)
    emit_metric("QuarantineRate", round(stats["quarantine_rate"] * 100, 2), "Percent")
    emit_metric("CleanRows", stats["clean_rows"])
    log("transform_done", **stats)
    invoke_async("INFERENCE_FUNCTION", {"as_of": str(now)})
    return stats
