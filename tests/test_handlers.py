"""Handler glue with the network faked out: ingest -> transform -> (model) -> inference."""
import pandas as pd

from airaware.synthetic import make_synthetic, to_raw_openaq, to_raw_weather

NOW = pd.Timestamp("2026-11-30 12:00")


def test_ingest_then_transform_handlers(tmp_path, monkeypatch):
    long_df, weather, stations = make_synthetic(n_days=3, end="2026-11-30 12:00", n_cities=2,
                                                per_city=2, faults=False)
    monkeypatch.setenv("AIRAWARE_STORAGE_URI", str(tmp_path / "b"))
    monkeypatch.setenv("OPENAQ_API_KEY", "test-key")
    monkeypatch.delenv("TRANSFORM_FUNCTION", raising=False)
    monkeypatch.delenv("INFERENCE_FUNCTION", raising=False)

    from airaware.common import get_storage
    get_storage().put_json("config/stations.json", {"stations": stations})

    from handlers import ingest, transform
    by_sensor = {s["sensor_id"]: s for s in
                 to_raw_openaq(long_df, stations, NOW - pd.Timedelta(hours=6), NOW)["sensors"]}

    class FakeClient:
        def __init__(self, key):
            assert key == "test-key"

        def sensor_hours(self, sensor_id, dt_from, dt_to):
            return by_sensor[sensor_id]["results"]

    monkeypatch.setattr(ingest, "OpenAQClient", FakeClient)
    monkeypatch.setattr(ingest.openmeteo, "fetch_recent",
                        lambda cities, past_days=1: to_raw_weather(weather, NOW - pd.Timedelta(days=1), NOW)["cities"])

    out = ingest.handler({"now": str(NOW)}, None)
    assert out["failures"] == 0
    assert out["openaq_key"] == "raw/openaq/dt=2026-11-30/hour=12/20261130T12.json"

    stats = transform.handler({"openaq_key": out["openaq_key"], "weather_key": out["weather_key"],
                               "now": str(NOW)}, None)
    assert stats["clean_rows"] == 4 * 6 and stats["quarantined_rows"] == 0
    assert stats["weather_rows"] > 0


def test_ingest_fails_loudly_when_most_sensors_fail(tmp_path, monkeypatch):
    _, _, stations = make_synthetic(n_days=1, end="2026-11-30", n_cities=1, per_city=2, faults=False)
    monkeypatch.setenv("AIRAWARE_STORAGE_URI", str(tmp_path / "b"))
    monkeypatch.setenv("OPENAQ_API_KEY", "k")
    from airaware.common import get_storage
    get_storage().put_json("config/stations.json", {"stations": stations})
    from handlers import ingest

    class Broken:
        def __init__(self, key): pass
        def sensor_hours(self, *a): raise RuntimeError("boom")

    monkeypatch.setattr(ingest, "OpenAQClient", Broken)
    monkeypatch.setattr(ingest.openmeteo, "fetch_recent", lambda cities, past_days=1: [])
    try:
        ingest.handler({"now": str(NOW)}, None)
        raised = False
    except RuntimeError:
        raised = True
    assert raised
