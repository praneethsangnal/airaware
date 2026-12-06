-- Example analytics on the actual readings loaded into RDS.

-- 1. Worst 10 city-days
SELECT * FROM daily_city_pm25 ORDER BY avg_pm25 DESC LIMIT 10;

-- 2. Monthly average per city
SELECT city, date_trunc('month', day_ist) AS month, round(avg(avg_pm25), 1) AS avg_pm25
FROM daily_city_pm25
GROUP BY city, month
ORDER BY month, avg_pm25 DESC;

-- 3. Typical daily rhythm: average PM2.5 by hour of day (IST)
SELECT s.city, extract(hour FROM r.ts AT TIME ZONE 'Asia/Kolkata') AS hour_ist,
       round(avg(r.pm25)::numeric, 1) AS avg_pm25
FROM readings r JOIN stations s USING (station_id)
GROUP BY s.city, hour_ist
ORDER BY s.city, hour_ist;

-- 4. Rank cities within each month with a window function
SELECT month, city, avg_pm25, rank() OVER (PARTITION BY month ORDER BY avg_pm25 DESC) AS pollution_rank
FROM (
    SELECT date_trunc('month', day_ist) AS month, city, round(avg(avg_pm25), 1) AS avg_pm25
    FROM daily_city_pm25 GROUP BY 1, 2
) m;

-- 5. Station data completeness (spot dead sensors)
SELECT s.station_id, s.city, count(*) AS hours_reported,
       round(100.0 * count(*) / nullif(extract(epoch FROM (max(r.ts) - min(r.ts))) / 3600 + 1, 0), 1)
         AS pct_complete
FROM readings r JOIN stations s USING (station_id)
GROUP BY s.station_id, s.city
ORDER BY pct_complete;
