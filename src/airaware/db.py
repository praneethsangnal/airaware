"""RDS PostgreSQL access (actual readings only). The DB is public + SSL-only (no VPC), is
started once a day, loaded, and stopped again to save money."""
from __future__ import annotations

import json
import os
import time
from datetime import timezone
from pathlib import Path

import pandas as pd

READING_UPSERT = (
    "INSERT INTO readings (station_id, ts, pm25, pm10) VALUES (%s, %s, %s, %s) "
    "ON CONFLICT (station_id, ts) DO UPDATE SET pm25 = EXCLUDED.pm25, pm10 = EXCLUDED.pm10, "
    "loaded_at = now()"
)
STATION_UPSERT = (
    "INSERT INTO stations (station_id, name, city, lat, lon, timezone) VALUES (%s, %s, %s, %s, %s, %s) "
    "ON CONFLICT (station_id) DO UPDATE SET name = EXCLUDED.name, city = EXCLUDED.city, "
    "lat = EXCLUDED.lat, lon = EXCLUDED.lon, timezone = EXCLUDED.timezone"
)


def _none_if_nan(v):
    return None if v is None or pd.isna(v) else float(v)


def reading_rows(df: pd.DataFrame) -> list[tuple]:
    return [
        (r.station_id, r.ts.to_pydatetime().replace(tzinfo=timezone.utc),
         _none_if_nan(r.pm25), _none_if_nan(r.pm10))
        for r in df.itertuples(index=False)
    ]


def upsert_readings(conn, df: pd.DataFrame) -> int:
    rows = reading_rows(df)
    with conn.cursor() as cur:
        cur.executemany(READING_UPSERT, rows)
    conn.commit()
    return len(rows)


def upsert_stations(conn, stations: list[dict]) -> None:
    rows = [(s["station_id"], s.get("name"), s["city"], s.get("lat"), s.get("lon"), s.get("timezone"))
            for s in stations]
    with conn.cursor() as cur:
        cur.executemany(STATION_UPSERT, rows)
    conn.commit()


def _schema_sql() -> str:
    here = Path(__file__).resolve()
    for root in (here.parents[1], here.parents[2]):  # Lambda image layout, repo layout
        path = root / "sql" / "schema.sql"
        if path.is_file():
            return path.read_text()
    raise FileNotFoundError("sql/schema.sql not found")


def ensure_schema(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(_schema_sql())
    conn.commit()


def get_credentials() -> dict:
    """RDS manages the master password in Secrets Manager; read it at runtime."""
    import boto3

    secret = boto3.client("secretsmanager").get_secret_value(SecretId=os.environ["DB_SECRET_ARN"])
    return json.loads(secret["SecretString"])


def connect_with_retry(attempts: int = 12, delay: float = 15.0):
    import psycopg

    creds = get_credentials()
    last = None
    for _ in range(attempts):  # the instance can take a moment to accept connections after start
        try:
            return psycopg.connect(
                host=os.environ["DB_HOST"], dbname=os.environ.get("DB_NAME", "airaware"),
                user=creds["username"], password=creds["password"],
                sslmode="require", connect_timeout=10)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(delay)
    raise RuntimeError(f"could not connect to the database: {last}")
