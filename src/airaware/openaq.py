"""Minimal OpenAQ v3 client.

Facts taken from the OpenAQ docs: base URL https://api.openaq.org/v3, key in the
`X-API-Key` header, free tier = 60 requests/min and 2,000/hour, HTTP 429 when exceeded.
Hourly data: GET /sensors/{id}/hours?datetime_from&datetime_to&limit&page.
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from .timeutil import iso, to_naive_utc

BASE_URL = "https://api.openaq.org/v3"
PAGE_LIMIT = 1000  # the docs give no maximum; lower this if the API rejects it
LONG_COLUMNS = ["station_id", "city", "parameter", "ts", "value", "completeness_pct"]


class OpenAQError(RuntimeError):
    pass


class OpenAQClient:
    def __init__(self, api_key: str, session: requests.Session | None = None,
                 min_interval: float = 1.05, max_retries: int = 5, sleep=time.sleep):
        self.api_key = api_key
        self.session = session or requests.Session()
        self.min_interval = min_interval  # 1.05s keeps us under 60 requests/minute
        self.max_retries = max_retries
        self._sleep = sleep
        self._last_call = 0.0

    def _get(self, path: str, params: dict) -> dict:
        url = f"{BASE_URL}{path}"
        for attempt in range(self.max_retries):
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                self._sleep(wait)
            self._last_call = time.monotonic()
            resp = self.session.get(url, headers={"X-API-Key": self.api_key},
                                    params=params, timeout=30)
            if resp.status_code == 429:
                # x-ratelimit-reset = seconds until the window resets
                reset = resp.headers.get("x-ratelimit-reset", "")
                self._sleep(int(reset) + 1 if reset.isdigit() else 5 * (attempt + 1))
                continue
            if resp.status_code >= 500:
                self._sleep(2 ** attempt)
                continue
            if resp.status_code >= 400:
                raise OpenAQError(f"{resp.status_code} for {url}: {resp.text[:200]}")
            return resp.json()
        raise OpenAQError(f"gave up on {url} after {self.max_retries} attempts")

    def _paginate(self, path: str, params: dict, limit: int, max_pages: int = 200) -> list[dict]:
        out: list[dict] = []
        for page in range(1, max_pages + 1):
            body = self._get(path, {**params, "limit": limit, "page": page})
            results = body.get("results", [])
            out.extend(results)
            if len(results) < limit:
                break
        return out

    def locations_near(self, lat: float, lon: float, radius_m: int = 25000) -> list[dict]:
        """Locations within radius (the API caps the radius at 25 km)."""
        return self._paginate(
            "/locations",
            {"coordinates": f"{lat:.4f},{lon:.4f}", "radius": radius_m},
            limit=100,
        )

    def sensor_hours(self, sensor_id: int, dt_from, dt_to) -> list[dict]:
        return self._paginate(
            f"/sensors/{sensor_id}/hours",
            {"datetime_from": iso(dt_from), "datetime_to": iso(dt_to)},
            limit=PAGE_LIMIT,
        )


def flatten_hours(station_id: str, city: str, parameter: str, results: list[dict]) -> list[dict]:
    """API 'hours' results -> tidy rows. Hour start (period.datetimeFrom.utc) is the timestamp."""
    rows = []
    for r in results:
        start = ((r.get("period") or {}).get("datetimeFrom") or {}).get("utc")
        if start is None:
            continue
        coverage = r.get("coverage") or {}
        rows.append({
            "station_id": station_id,
            "city": city,
            "parameter": parameter,
            "ts": to_naive_utc(start).floor("h"),
            "value": r.get("value"),
            "completeness_pct": coverage.get("percentComplete"),
        })
    return rows


def flatten_raw(raw: dict) -> pd.DataFrame:
    """Raw ingest file -> long DataFrame (one row per sensor-hour)."""
    rows: list[dict] = []
    for s in raw.get("sensors", []):
        if s.get("error"):
            continue
        rows.extend(flatten_hours(s["station_id"], s["city"], s["parameter"], s.get("results", [])))
    df = pd.DataFrame(rows, columns=LONG_COLUMNS)
    df["ts"] = pd.to_datetime(df["ts"]).astype("datetime64[ns]")
    return df
