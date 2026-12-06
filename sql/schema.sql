-- AirAware RDS schema. Holds ACTUAL readings only (forecasts live in S3).
-- Safe to run repeatedly: the daily loader runs it every time.

CREATE TABLE IF NOT EXISTS stations (
    station_id TEXT PRIMARY KEY,
    name       TEXT,
    city       TEXT NOT NULL,
    lat        DOUBLE PRECISION,
    lon        DOUBLE PRECISION,
    timezone   TEXT
);

CREATE TABLE IF NOT EXISTS readings (
    station_id TEXT NOT NULL REFERENCES stations (station_id),
    ts         TIMESTAMPTZ NOT NULL,
    pm25       REAL,
    pm10       REAL,
    loaded_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (station_id, ts)
);

CREATE INDEX IF NOT EXISTS readings_ts_idx ON readings (ts);

-- Daily city summary in Indian time (handy for dashboards and interview demos).
CREATE OR REPLACE VIEW daily_city_pm25 AS
SELECT s.city,
       (r.ts AT TIME ZONE 'Asia/Kolkata')::date AS day_ist,
       round(avg(r.pm25)::numeric, 1)           AS avg_pm25,
       round(max(r.pm25)::numeric, 1)           AS max_pm25,
       count(*) FILTER (WHERE r.pm25 > 60)      AS hours_above_60,
       count(*)                                 AS readings
FROM readings r
JOIN stations s USING (station_id)
GROUP BY s.city, day_ist;
