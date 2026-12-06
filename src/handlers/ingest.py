"""Hourly: pull recent OpenAQ readings + Open-Meteo weather, save RAW JSON untouched,
then hand off to the transform Lambda."""
from __future__ import annotations

import pandas as pd

from airaware import openmeteo
from airaware.common import (emit_metric, get_openaq_key, get_storage, invoke_async, log)
from airaware.config import CITIES, LOOKBACK_HOURS, PARAMETERS
from airaware.openaq import OpenAQClient
from airaware.timeutil import floor_hour, utc_now


def handler(event, context):
    event = event or {}
    storage = get_storage()
    now = floor_hour(event.get("now") or utc_now())
    stations = storage.get_json("config/stations.json")["stations"]
    client = OpenAQClient(get_openaq_key())

    start = now - pd.Timedelta(hours=LOOKBACK_HOURS)
    sensors, failures, total = [], 0, 0
    for st in stations:
        for param, sensor_id in st["sensors"].items():
            if param not in PARAMETERS:
                continue
            total += 1
            entry = {"sensor_id": sensor_id, "station_id": st["station_id"],
                     "city": st["city"], "parameter": param, "results": [], "error": None}
            try:
                entry["results"] = client.sensor_hours(sensor_id, start, now)
            except Exception as exc:  # noqa: BLE001 - one bad sensor must not stop the run
                entry["error"] = str(exc)[:300]
                failures += 1
            sensors.append(entry)

    weather = openmeteo.fetch_recent(CITIES, past_days=1)

    stem = f"raw/{{kind}}/dt={now:%Y-%m-%d}/hour={now:%H}/{now:%Y%m%dT%H}.json"
    openaq_key = stem.format(kind="openaq")
    weather_key = stem.format(kind="weather")
    storage.put_json(openaq_key, {"fetched_at": str(now), "sensors": sensors})
    storage.put_json(weather_key, {"fetched_at": str(now), "cities": weather})

    emit_metric("SensorFetchFailures", failures)
    log("ingest_done", sensors=total, failures=failures, openaq_key=openaq_key)
    if total and failures / total > 0.5:
        raise RuntimeError(f"{failures}/{total} sensor fetches failed")

    invoke_async("TRANSFORM_FUNCTION",
                 {"openaq_key": openaq_key, "weather_key": weather_key, "now": str(now)})
    return {"openaq_key": openaq_key, "weather_key": weather_key, "failures": failures}
