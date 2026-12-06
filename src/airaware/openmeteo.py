"""Open-Meteo weather client.

Verified in the docs: the forecast endpoint accepts comma-separated coordinates (response
becomes a list, one entry per location, same order), past_days is 0-92, and the hourly
variables below exist. The archive endpoint (used only for >92 days of backfill) follows
Open-Meteo's historical API but was NOT verified against live docs here.
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from .config import CITIES, MAX_FFILL_HOURS, WEATHER_LIMITS, WEATHER_VARS
from .timeutil import to_naive_utc

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def _request(url: str, params: dict, session=None, retries: int = 4, sleep=time.sleep):
    session = session or requests.Session()
    for attempt in range(retries):
        resp = session.get(url, params=params, timeout=60)
        if resp.status_code == 429 or resp.status_code >= 500:
            sleep(2 ** (attempt + 1))
            continue
        resp.raise_for_status()
        body = resp.json()
        return body if isinstance(body, list) else [body]
    raise RuntimeError(f"Open-Meteo request failed after {retries} attempts: {url}")


def _coords(cities):
    return {
        "latitude": ",".join(str(c["lat"]) for c in cities),
        "longitude": ",".join(str(c["lon"]) for c in cities),
        "hourly": ",".join(WEATHER_VARS),
        "timezone": "GMT",
    }


def fetch_recent(cities=CITIES, past_days: int = 1, session=None) -> list[dict]:
    params = {**_coords(cities), "past_days": min(past_days, 92), "forecast_days": 1}
    body = _request(FORECAST_URL, params, session)
    return [{"city": c["name"], "response": r} for c, r in zip(cities, body)]


def fetch_archive(start_date: str, end_date: str, cities=CITIES, session=None) -> list[dict]:
    params = {**_coords(cities), "start_date": start_date, "end_date": end_date}
    body = _request(ARCHIVE_URL, params, session)
    return [{"city": c["name"], "response": r} for c, r in zip(cities, body)]


def flatten_weather(raw_cities: list[dict], max_ts=None) -> pd.DataFrame:
    """Raw per-city responses -> long frame (city, ts, vars). Drops hours after max_ts
    (the forecast endpoint also returns the rest of today, which is not observed data)."""
    frames = []
    for entry in raw_cities:
        hourly = (entry.get("response") or {}).get("hourly")
        if not hourly:
            continue
        df = pd.DataFrame({"ts": pd.to_datetime(hourly["time"])})
        for v in WEATHER_VARS:
            df[v] = pd.to_numeric(pd.Series(hourly.get(v, [None] * len(df))), errors="coerce")
        df.insert(0, "city", entry["city"])
        frames.append(df)
    if not frames:
        return empty_weather()
    out = pd.concat(frames, ignore_index=True)
    out["ts"] = out["ts"].astype("datetime64[ns]")
    if max_ts is not None:
        out = out[out["ts"] <= to_naive_utc(max_ts)]
    return out.reset_index(drop=True)


def empty_weather() -> pd.DataFrame:
    df = pd.DataFrame({"city": pd.Series(dtype="str"), "ts": pd.Series(dtype="datetime64[ns]")})
    for v in WEATHER_VARS:
        df[v] = pd.Series(dtype="float64")
    return df


def clean_weather(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Out-of-range values become NaN (the row is kept). Returns (clean, n_values_nulled)."""
    out = df.drop_duplicates(["city", "ts"], keep="last").copy()
    nulled = 0
    for var, (lo, hi) in WEATHER_LIMITS.items():
        bad = out[var].notna() & ((out[var] < lo) | (out[var] > hi))
        nulled += int(bad.sum())
        out.loc[bad, var] = float("nan")
    return out.sort_values(["city", "ts"]).reset_index(drop=True), nulled
