"""Project-wide constants. Anything environment-specific comes from env vars."""
from __future__ import annotations

import os

# --- forecasting setup -------------------------------------------------------
HORIZONS = (1, 6, 12, 24)  # hours ahead
PARAMETERS = ("pm25", "pm10")
WEATHER_VARS = (
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "surface_pressure",
)
IST_OFFSET_HOURS = 5.5
MAX_FFILL_HOURS = 3  # longest gap we forward-fill when building features
LOOKBACK_HOURS = 6  # each ingest run re-fetches this many hours so late data self-heals

# Built-in SageMaker XGBoost (CSV input) has no documented missing-value handling,
# so we never send NaN: every missing feature is replaced by this value in BOTH
# training and inference (see features.to_matrix).
MISSING_SENTINEL = -999.0

# --- data-quality limits (ug/m3) ---------------------------------------------
LIMITS = {"pm25": (0.0, 1000.0), "pm10": (0.0, 2000.0)}
MIN_COMPLETENESS_PCT = 50.0
WEATHER_LIMITS = {
    "temperature_2m": (-20.0, 55.0),
    "relative_humidity_2m": (0.0, 100.0),
    "wind_speed_10m": (0.0, 200.0),
    "wind_direction_10m": (0.0, 360.0),
    "precipitation": (0.0, 500.0),
    "surface_pressure": (800.0, 1100.0),
}

# --- cities ------------------------------------------------------------------
CITIES = [
    {"name": "Delhi", "lat": 28.6139, "lon": 77.2090},
    {"name": "Mumbai", "lat": 19.0760, "lon": 72.8777},
    {"name": "Kolkata", "lat": 22.5726, "lon": 88.3639},
    {"name": "Chennai", "lat": 13.0827, "lon": 80.2707},
    {"name": "Bengaluru", "lat": 12.9716, "lon": 77.5946},
    {"name": "Hyderabad", "lat": 17.3850, "lon": 78.4867},
    {"name": "Pune", "lat": 18.5204, "lon": 73.8567},
    {"name": "Ahmedabad", "lat": 23.0225, "lon": 72.5714},
    {"name": "Lucknow", "lat": 26.8467, "lon": 80.9462},
    {"name": "Patna", "lat": 25.5941, "lon": 85.1376},
]
for _i, _c in enumerate(CITIES):
    _c["idx"] = _i
CITY_INDEX = {c["name"]: c["idx"] for c in CITIES}

# Diwali dates (extend this list as years pass; outside it the flag is just 0).
DIWALI_DATES = ["2022-10-24", "2023-11-12", "2024-11-01", "2025-10-20", "2026-11-08"]

# --- model defaults ----------------------------------------------------------
DEFAULT_HYPERPARAMS = {
    "objective": "reg:squarederror",
    "num_round": 800,
    "early_stopping_rounds": 30,
    "eta": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "eval_metric": "rmse",
    "seed": 42,
}
VAL_DAYS = 5
HOLDOUT_DAYS = 7
MIN_TRAIN_ROWS = 5000
MIN_IMPROVEMENT = 0.01  # candidate must beat the live model's MAE by 1%


def storage_uri() -> str:
    uri = os.environ.get("AIRAWARE_STORAGE_URI")
    if uri:
        return uri
    bucket = os.environ.get("AIRAWARE_BUCKET")
    if bucket:
        return f"s3://{bucket}"
    raise RuntimeError("Set AIRAWARE_STORAGE_URI (s3://bucket or a local path) or AIRAWARE_BUCKET")
