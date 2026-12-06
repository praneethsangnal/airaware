"""One full hourly cycle on your own machine, no AWS: fetch -> clean -> forecast.

    set OPENAQ_API_KEY first, then:
    python scripts/run_hourly_local.py --storage ./data

Run it once an hour (Windows Task Scheduler / cron) to keep collecting data and forecasting.
Needs config/stations.json (discover_stations.py) and, for forecasts, a trained model
(train_local.py).
"""
import argparse
import os

import pandas as pd
from _common import add_storage_arg, require_env

from airaware.timeutil import floor_hour, utc_now


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_storage_arg(ap)
    ap.add_argument("--alert-threshold", type=float, default=120.0)
    args = ap.parse_args()

    require_env("OPENAQ_API_KEY")
    os.environ["AIRAWARE_STORAGE_URI"] = args.storage
    os.environ["ALERT_PM25_THRESHOLD"] = str(args.alert_threshold)
    for name in ("TRANSFORM_FUNCTION", "INFERENCE_FUNCTION", "SNS_TOPIC_ARN"):
        os.environ.pop(name, None)  # no cloud hand-offs: we call each stage ourselves

    from handlers import ingest, inference, transform  # after env is set

    now = floor_hour(utc_now())
    print(f"[{now}] fetching ...")
    raw = ingest.handler({"now": str(now)}, None)
    print(f"  sensor fetch failures: {raw['failures']}")

    stats = transform.handler({"openaq_key": raw["openaq_key"], "weather_key": raw["weather_key"],
                               "now": str(now)}, None)
    print(f"  clean rows: {stats['clean_rows']}, quarantined: {stats['quarantined_rows']} "
          f"{stats['quarantine_reasons'] or ''}")

    result = inference.handler({"as_of": str(now)}, None)
    if result["status"] == "no_model":
        print("  no trained model yet -> run: python scripts/train_local.py")
        return
    if result["status"] != "ok":
        print(f"  no forecast this hour: {result['status']}")
        return
    preds = pd.read_parquet(os.path.join(args.storage, "predictions", "latest.parquet"))
    city = (preds.groupby(["city", "horizon"])["yhat"].mean().unstack().round(1))
    city.columns = [f"+{c}h" for c in city.columns]
    print("\nForecast PM2.5 (ug/m3), city average:")
    print(city.to_string())
    for a in result["alerts"]:
        print(f"ALERT: {a['city']} ~{a['pm25']} ug/m3 within {a['horizon']}h")


if __name__ == "__main__":
    main()
