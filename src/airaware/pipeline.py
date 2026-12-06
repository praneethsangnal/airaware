"""Transform stage: raw JSON -> validated silver Parquet (+ quarantine)."""
from __future__ import annotations

import pandas as pd

from . import silver
from .cleaning import clean_readings
from .openaq import flatten_raw
from .openmeteo import clean_weather, flatten_weather
from .storage import Storage
from .timeutil import floor_hour, utc_now


def run_transform(storage: Storage, openaq_key: str, weather_key: str, now=None) -> dict:
    now = pd.Timestamp(now) if now is not None else utc_now()
    raw = storage.get_json(openaq_key)
    long_df = flatten_raw(raw)
    clean, quarantine = clean_readings(long_df, now=now)
    rows_written = silver.merge_write(storage, "readings", clean)

    if len(quarantine):
        hour = floor_hour(now)
        storage.put_parquet(
            f"quarantine/dt={hour:%Y-%m-%d}/hour={hour:%H}/{hour:%Y%m%dT%H}.parquet", quarantine)

    weather_raw = storage.get_json(weather_key)["cities"]
    weather = flatten_weather(weather_raw, max_ts=floor_hour(now))
    weather, nulled = clean_weather(weather)
    silver.merge_write(storage, "weather", weather)

    failed_sensors = sum(1 for s in raw.get("sensors", []) if s.get("error"))
    total = len(long_df)
    return {
        "input_rows": total,
        "clean_rows": len(clean),
        "quarantined_rows": len(quarantine),
        "quarantine_rate": (len(quarantine) / total) if total else 0.0,
        "quarantine_reasons": quarantine["reason"].value_counts().to_dict() if len(quarantine) else {},
        "weather_rows": len(weather),
        "weather_values_nulled": nulled,
        "failed_sensors": failed_sensors,
        "silver_rows_written": rows_written,
    }
