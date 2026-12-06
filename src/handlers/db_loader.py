"""Daily: copy yesterday's ACTUAL readings from S3 into RDS, then stop the database.
Re-loads the last loaded day too (upsert), so late-arriving data is picked up."""
from __future__ import annotations

import os

import pandas as pd

from airaware import db, silver
from airaware.common import get_storage, log
from airaware.storage import NotFound
from airaware.timeutil import utc_now

STATE_KEY = "state/rds_loaded_through.json"


def handler(event, context):
    event = event or {}
    stop_after = event.get("stop_after", True)
    storage = get_storage()
    conn = None
    try:
        conn = db.connect_with_retry()
        db.ensure_schema(conn)
        db.upsert_stations(conn, storage.get_json("config/stations.json")["stations"])

        yesterday = utc_now().normalize() - pd.Timedelta(days=1)
        try:
            last = pd.Timestamp(storage.get_json(STATE_KEY)["date"])
        except NotFound:
            last = yesterday - pd.Timedelta(days=30)
        start = min(last, yesterday)
        end = yesterday + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

        readings = silver.read_range(storage, "readings", start, end)
        n = db.upsert_readings(conn, readings)
        storage.put_json(STATE_KEY, {"date": f"{yesterday:%Y-%m-%d}"})
        log("db_load_done", rows=n, start=str(start), end=str(end))
        return {"rows": n}
    finally:
        if conn is not None:
            conn.close()
        if stop_after and os.environ.get("DB_INSTANCE_ID"):
            import boto3

            try:
                boto3.client("rds").stop_db_instance(DBInstanceIdentifier=os.environ["DB_INSTANCE_ID"])
                log("db_stop_requested")
            except Exception as exc:  # noqa: BLE001
                log("db_stop_failed", error=str(exc))
