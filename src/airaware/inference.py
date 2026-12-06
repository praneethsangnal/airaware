"""Hourly inference: latest data -> +1/+6/+12/+24h forecasts -> S3 (+ alerts)."""
from __future__ import annotations

from datetime import timedelta

import pandas as pd

from . import silver
from .common import log, notify
from .config import HORIZONS
from .features import build_feature_table, make_supervised, to_matrix
from .model_io import load_bundle, predict_pm25
from .storage import NotFound, Storage
from .timeutil import floor_hour, utc_now
from .training import load_stations

ALERT_COOLDOWN_HOURS = 6
HISTORY_DAYS = 5  # needs 72h rolling windows + 48h lags


def run_inference(storage: Storage, as_of=None, threshold: float = 120.0, notify_fn=notify) -> dict:
    as_of = floor_hour(as_of if as_of is not None else utc_now())
    bundle = load_bundle(storage)
    if bundle is None:
        log("no_model_yet")
        return {"status": "no_model"}

    issue_ts = as_of - pd.Timedelta(hours=1)  # last complete hour
    start = as_of - timedelta(days=HISTORY_DAYS)
    readings = silver.read_range(storage, "readings", start, issue_ts)
    weather = silver.read_range(storage, "weather", start, issue_ts)
    table = build_feature_table(readings, weather, load_stations(storage), end_ts=issue_ts)
    if table.empty:
        return {"status": "no_data"}

    sup = make_supervised(table[table["ts"] == issue_ts], HORIZONS, with_target=False)
    if sup.empty:
        return {"status": "no_fresh_readings"}

    sup["yhat"] = predict_pm25(bundle.booster, bundle.manifest,
                               to_matrix(sup, bundle.manifest["feature_columns"]))
    preds = sup[["station_id", "city", "ts", "horizon", "target_ts", "yhat"]].rename(
        columns={"ts": "issued_at"})
    preds["horizon"] = preds["horizon"].astype(int)
    preds["as_of"] = as_of
    preds["model_version"] = bundle.version
    storage.put_parquet(f"predictions/dt={as_of:%Y-%m-%d}/hour={as_of:%H}.parquet", preds)
    storage.put_parquet("predictions/latest.parquet", preds)

    alerts = _check_alerts(storage, preds, as_of, threshold, notify_fn)
    return {"status": "ok", "model_version": bundle.version, "stations": int(preds["station_id"].nunique()),
            "rows": len(preds), "alerts": alerts}


def _check_alerts(storage, preds, as_of, threshold, notify_fn) -> list[dict]:
    city_h = preds.groupby(["city", "horizon"])["yhat"].mean().reset_index()
    hot = city_h[city_h["yhat"] >= threshold]
    if hot.empty:
        return []
    try:
        state = storage.get_json("state/alerts.json")
    except NotFound:
        state = {}
    sent = []
    for city, g in hot.groupby("city"):
        last = state.get(city)
        if last and as_of - pd.Timestamp(last) < pd.Timedelta(hours=ALERT_COOLDOWN_HOURS):
            continue
        worst = g.loc[g["yhat"].idxmax()]
        sent.append({"city": city, "horizon": int(worst["horizon"]), "pm25": round(float(worst["yhat"]), 1)})
        state[city] = as_of.isoformat()
    if sent:
        lines = [f"{a['city']}: forecast PM2.5 ~{a['pm25']} ug/m3 within {a['horizon']}h" for a in sent]
        notify_fn("AirAware: high PM2.5 forecast",
                  f"Forecast at or above {threshold:g} ug/m3 (city average across stations):\n"
                  + "\n".join(lines))
        storage.put_json("state/alerts.json", state)
    return sent
