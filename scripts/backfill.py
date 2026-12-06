"""Step 2 (run once, then the hourly Lambda keeps it current): load history into the silver
layer so the first model has something to learn from.

    python scripts/backfill.py --storage s3://YOUR-BUCKET --days 90

OpenAQ is rate limited (60/min), so this takes a few minutes. Weather up to 92 days uses the
forecast endpoint's past_days; longer uses the archive endpoint (not verified live).
"""
import argparse

import pandas as pd
from _common import add_storage_arg, get_storage, require_env

from airaware import openmeteo, silver
from airaware.cleaning import clean_readings
from airaware.config import CITIES, PARAMETERS
from airaware.openaq import OpenAQClient, flatten_hours, LONG_COLUMNS
from airaware.timeutil import floor_hour, utc_now


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_storage_arg(ap)
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--chunk-days", type=int, default=30)
    args = ap.parse_args()

    storage = get_storage(args)
    stations = storage.get_json("config/stations.json")["stations"]
    client = OpenAQClient(require_env("OPENAQ_API_KEY"))
    end = floor_hour(utc_now())
    start = end - pd.Timedelta(days=args.days)

    rows = []
    for st in stations:
        for param, sensor_id in st["sensors"].items():
            if param not in PARAMETERS:
                continue
            t0 = start
            while t0 < end:
                t1 = min(t0 + pd.Timedelta(days=args.chunk_days), end)
                try:
                    results = client.sensor_hours(sensor_id, t0, t1)
                    rows.extend(flatten_hours(st["station_id"], st["city"], param, results))
                except Exception as exc:  # noqa: BLE001
                    print(f"  skip sensor {sensor_id} {t0:%Y-%m-%d}: {exc}")
                t0 = t1
        print(f"{st['station_id']} ({st['city']}) done, {len(rows)} rows so far")

    clean, quarantine = clean_readings(pd.DataFrame(rows, columns=LONG_COLUMNS), now=end)
    print(f"readings: {len(clean)} clean, {len(quarantine)} quarantined "
          f"{quarantine['reason'].value_counts().to_dict() if len(quarantine) else ''}")
    silver.merge_write(storage, "readings", clean)

    if args.days <= 92:
        raw = openmeteo.fetch_recent(CITIES, past_days=args.days)
    else:
        raw = openmeteo.fetch_archive(f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}", CITIES)
    weather, nulled = openmeteo.clean_weather(openmeteo.flatten_weather(raw, max_ts=end))
    silver.merge_write(storage, "weather", weather)
    print(f"weather: {len(weather)} rows ({nulled} out-of-range values nulled)")


if __name__ == "__main__":
    main()
