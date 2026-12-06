"""Step 1 (run once): find PM2.5 stations near each city via OpenAQ and write
config/stations.json, which every Lambda reads.

    export OPENAQ_API_KEY=...
    python scripts/discover_stations.py --storage s3://YOUR-BUCKET --per-city 4
"""
import argparse

from _common import add_storage_arg, get_storage, require_env

from airaware.config import CITIES
from airaware.openaq import OpenAQClient
from airaware.timeutil import to_naive_utc, utc_now


def pick_stations(client: OpenAQClient, city: dict, per_city: int, max_stale_days: int) -> list[dict]:
    now = utc_now()
    candidates = []
    for loc in client.locations_near(city["lat"], city["lon"]):
        sensors = {}
        for s in loc.get("sensors", []):
            name = (s.get("parameter") or {}).get("name")
            if name in ("pm25", "pm10"):
                sensors[name] = s["id"]
        if "pm25" not in sensors:
            continue
        last = ((loc.get("datetimeLast") or {}).get("utc"))
        first = ((loc.get("datetimeFirst") or {}).get("utc"))
        if not last or (now - to_naive_utc(last)).days > max_stale_days:
            continue  # sensor looks dead
        coords = loc.get("coordinates") or {}
        candidates.append({
            "station_id": f"oaq-{loc['id']}",
            "location_id": loc["id"],
            "name": loc.get("name"),
            "city": city["name"],
            "lat": coords.get("latitude", city["lat"]),
            "lon": coords.get("longitude", city["lon"]),
            "timezone": loc.get("timezone"),
            "sensors": sensors,
            "_first": first or "9999",
        })
    # prefer stations that also report PM10 and have the longest history
    candidates.sort(key=lambda c: (-len(c["sensors"]), c["_first"]))
    for c in candidates:
        c.pop("_first")
    return candidates[:per_city]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_storage_arg(ap)
    ap.add_argument("--per-city", type=int, default=4)
    ap.add_argument("--max-stale-days", type=int, default=7)
    args = ap.parse_args()

    client = OpenAQClient(require_env("OPENAQ_API_KEY"))
    stations = []
    for city in CITIES:
        found = pick_stations(client, city, args.per_city, args.max_stale_days)
        print(f"{city['name']:<10} {len(found)} stations")
        stations.extend(found)

    storage = get_storage(args)
    storage.put_json("config/stations.json", {"generated_at": str(utc_now()), "stations": stations})
    n_sensors = sum(len(s["sensors"]) for s in stations)
    print(f"\nwrote config/stations.json: {len(stations)} stations, {n_sensors} sensors "
          f"(~{n_sensors} OpenAQ calls per hourly run; the free limit is 2,000/hour)")


if __name__ == "__main__":
    main()
