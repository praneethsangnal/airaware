import pandas as pd

from airaware import openaq
from airaware.openaq import OpenAQClient, flatten_raw
from airaware.openmeteo import clean_weather, flatten_weather
from airaware.synthetic import make_synthetic, to_raw_openaq, to_raw_weather


class FakeResp:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers, self.text = status, body or {}, headers or {}, "x"

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "params": params})
        return self.responses.pop(0)


def test_client_sends_key_retries_on_429_and_paginates(monkeypatch):
    monkeypatch.setattr(openaq, "PAGE_LIMIT", 2)
    sleeps = []
    session = FakeSession([
        FakeResp(429, headers={"x-ratelimit-reset": "7"}),
        FakeResp(200, {"results": [{"value": 1}, {"value": 2}]}),
        FakeResp(200, {"results": [{"value": 3}]}),
    ])
    client = OpenAQClient("KEY", session=session, min_interval=0, sleep=sleeps.append)
    out = client.sensor_hours(42, pd.Timestamp("2026-11-01 00:00"), pd.Timestamp("2026-11-01 03:00"))
    assert [r["value"] for r in out] == [1, 2, 3]
    assert session.calls[0]["headers"] == {"X-API-Key": "KEY"}
    assert session.calls[0]["url"].endswith("/sensors/42/hours")
    assert session.calls[0]["params"]["datetime_from"] == "2026-11-01T00:00:00Z"
    assert [c["params"]["page"] for c in session.calls] == [1, 1, 2]
    assert 8 in sleeps  # waited reset + 1 seconds after the 429


def test_raw_openaq_roundtrip_matches_documented_shape():
    long_df, _, stations = make_synthetic(n_days=3, end="2026-11-05", n_cities=1, per_city=1, faults=False)
    raw = to_raw_openaq(long_df, stations, "2026-11-04", "2026-11-05")
    first = raw["sensors"][0]["results"][0]
    assert {"value", "flagInfo", "parameter", "period", "coverage"} <= set(first)
    assert {"utc", "local"} <= set(first["period"]["datetimeFrom"])
    flat = flatten_raw(raw)
    assert len(flat) == 48  # 24 hours x (pm25 + pm10)
    assert flat["ts"].min() == pd.Timestamp("2026-11-04 00:00")


def test_weather_flatten_drops_future_hours_and_nulls_bad_values():
    _, weather, _ = make_synthetic(n_days=3, end="2026-11-05", n_cities=1, per_city=1)
    weather = weather.copy()
    weather.loc[weather.index[5], "relative_humidity_2m"] = 400.0
    raw = to_raw_weather(weather, "2026-11-02", "2026-11-05")
    flat = flatten_weather(raw["cities"], max_ts="2026-11-03 12:00")
    assert flat["ts"].max() == pd.Timestamp("2026-11-03 12:00")
    clean, nulled = clean_weather(flat)
    assert nulled >= 0 and clean["relative_humidity_2m"].max() <= 100
