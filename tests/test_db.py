import numpy as np
import pandas as pd

from airaware import db


class FakeCursor:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def executemany(self, sql, rows):
        self.log.append((sql, rows))

    def execute(self, sql):
        self.log.append((sql, None))


class FakeConn:
    def __init__(self):
        self.log, self.commits = [], 0

    def cursor(self):
        return FakeCursor(self.log)

    def commit(self):
        self.commits += 1


def test_upsert_converts_nan_to_null_and_ts_to_utc():
    df = pd.DataFrame({"station_id": ["a"], "city": ["Delhi"],
                       "ts": pd.to_datetime(["2026-11-01 10:00"]), "pm25": [55.5], "pm10": [np.nan]})
    conn = FakeConn()
    assert db.upsert_readings(conn, df) == 1
    sql, rows = conn.log[0]
    assert "ON CONFLICT (station_id, ts) DO UPDATE" in sql
    station, ts, pm25, pm10 = rows[0]
    assert (station, pm25, pm10) == ("a", 55.5, None)
    assert ts.utcoffset().total_seconds() == 0 and conn.commits == 1


def test_schema_file_is_found_and_idempotent():
    conn = FakeConn()
    db.ensure_schema(conn)
    sql = conn.log[0][0]
    assert "CREATE TABLE IF NOT EXISTS readings" in sql and "CREATE OR REPLACE VIEW" in sql
