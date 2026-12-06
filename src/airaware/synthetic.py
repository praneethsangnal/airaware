"""Synthetic-but-realistic data for tests and the offline demo (no network needed).

PM2.5 = regional AR(1) pollution + twin daily peaks - wind washout + humidity effect, so a
model can genuinely beat "same as now" at longer horizons. A few percent of faults
(negative values, absurd spikes, gaps, low coverage) exercise the cleaning rules."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CITIES, IST_OFFSET_HOURS, WEATHER_VARS
from .timeutil import iso


def make_synthetic(n_days: int = 45, end="2026-11-30", n_cities: int = 4, per_city: int = 3,
                   seed: int = 7, faults: bool = True):
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(end)
    idx = pd.date_range(end - pd.Timedelta(days=n_days), end, freq="h", inclusive="left")
    n = len(idx)
    hour = (idx.hour + IST_OFFSET_HOURS) % 24
    stations, long_rows, wx_frames = [], [], []

    for ci, city in enumerate(CITIES[:n_cities]):
        wind = np.zeros(n)
        wind[0] = 3.0
        z = np.zeros(n)
        for t in range(1, n):
            wind[t] = max(0.2, 0.93 * wind[t - 1] + 0.25 + rng.normal(0, 0.6))
            z[t] = 0.97 * z[t - 1] + rng.normal(0, 0.08)
        phase = np.sin((hour - 9) / 24 * 2 * np.pi)
        rh = np.clip(60 - 15 * phase + rng.normal(0, 4, n), 15, 100)
        wx = pd.DataFrame({
            "city": city["name"], "ts": idx,
            "temperature_2m": 24 + 7 * phase + rng.normal(0, 0.7, n),
            "relative_humidity_2m": rh,
            "wind_speed_10m": wind,
            "wind_direction_10m": (200 + np.cumsum(rng.normal(0, 8, n))) % 360,
            "precipitation": np.where(rng.random(n) < 0.03, rng.exponential(2, n), 0.0),
            "surface_pressure": np.clip(1008 + np.cumsum(rng.normal(0, 0.15, n)), 990, 1030),
        })
        wx_frames.append(wx)

        diurnal = 0.35 * np.cos((hour - 8) / 24 * 2 * np.pi) + 0.25 * np.cos((hour - 20) / 24 * 2 * np.pi)
        log_pm = np.log(50 + 12 * ci) + z + diurnal - 0.08 * wind + 0.004 * (rh - 50)

        for s in range(per_city):
            loc_id = 1000 * (ci + 1) + s
            sid = f"oaq-{loc_id}"
            stations.append({
                "station_id": sid, "location_id": loc_id, "name": f"{city['name']} station {s}",
                "city": city["name"], "lat": city["lat"] + 0.02 * s, "lon": city["lon"] + 0.02 * s,
                "timezone": "Asia/Kolkata", "sensors": {"pm25": loc_id * 10 + 1, "pm10": loc_id * 10 + 2},
            })
            pm25 = np.exp(log_pm + rng.normal(0, 0.05) + rng.normal(0, 0.07, n))
            pm10 = pm25 * 1.6 + rng.normal(0, 5, n)
            for param, vals in (("pm25", pm25), ("pm10", pm10)):
                df = pd.DataFrame({"station_id": sid, "city": city["name"], "parameter": param,
                                   "ts": idx, "value": vals, "completeness_pct": 100.0})
                if faults:
                    keep = rng.random(n) > 0.02  # ~2% missing hours
                    df = df[keep].copy()
                    m = len(df)
                    df.loc[df.index[rng.random(m) < 0.003], "value"] = -5.0
                    df.loc[df.index[rng.random(m) < 0.002], "value"] = 5000.0
                    df.loc[df.index[rng.random(m) < 0.01], "completeness_pct"] = 20.0
                long_rows.append(df)

    long_df = pd.concat(long_rows, ignore_index=True)
    weather = pd.concat(wx_frames, ignore_index=True)
    return long_df, weather, stations


def to_raw_openaq(long_df: pd.DataFrame, stations: list[dict], start, end) -> dict:
    """Shape rows like the real OpenAQ /sensors/{id}/hours responses (per the v3 docs)."""
    sensor_of = {(s["station_id"], p): sid for s in stations for p, sid in s["sensors"].items()}
    window = long_df[(long_df["ts"] >= pd.Timestamp(start)) & (long_df["ts"] < pd.Timestamp(end))]
    sensors = []
    for (sid, param), g in window.groupby(["station_id", "parameter"]):
        results = []
        for r in g.itertuples(index=False):
            t0, t1 = pd.Timestamp(r.ts), pd.Timestamp(r.ts) + pd.Timedelta(hours=1)
            results.append({
                "value": None if pd.isna(r.value) else float(r.value),
                "flagInfo": {"hasFlags": False},
                "parameter": {"id": 2, "name": param, "units": "µg/m³", "displayName": None},
                "period": {"label": "1hour", "interval": "01:00:00",
                           "datetimeFrom": {"utc": iso(t0), "local": iso(t0)},
                           "datetimeTo": {"utc": iso(t1), "local": iso(t1)}},
                "coverage": {"expectedCount": 1, "expectedInterval": "01:00:00", "observedCount": 1,
                             "observedInterval": "01:00:00", "percentComplete": float(r.completeness_pct),
                             "percentCoverage": float(r.completeness_pct)},
                "summary": None,
            })
        station = next(s for s in stations if s["station_id"] == sid)
        sensors.append({"sensor_id": sensor_of[(sid, param)], "station_id": sid, "city": station["city"],
                        "parameter": param, "results": results, "error": None})
    return {"fetched_at": iso(end), "sensors": sensors}


def to_raw_weather(weather: pd.DataFrame, start, end) -> dict:
    """Shape rows like Open-Meteo multi-location responses (hourly.time + one array per variable)."""
    window = weather[(weather["ts"] >= pd.Timestamp(start)) & (weather["ts"] < pd.Timestamp(end))]
    cities = []
    for city, g in window.groupby("city"):
        hourly = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in g["ts"]]}
        for v in WEATHER_VARS:
            hourly[v] = [None if pd.isna(x) else float(x) for x in g[v]]
        cities.append({"city": city, "response": {"hourly": hourly}})
    return {"fetched_at": iso(end), "cities": cities}
