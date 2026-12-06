import pandas as pd
import pytest

from airaware import model_io
from airaware.storage import Storage
from airaware.synthetic import make_synthetic

END = pd.Timestamp("2026-11-30")


@pytest.fixture(autouse=True)
def _clear_model_cache():
    model_io._CACHE.clear()
    yield
    model_io._CACHE.clear()


@pytest.fixture(scope="session")
def synthetic():
    return make_synthetic(n_days=45, end=END)


@pytest.fixture
def storage(tmp_path):
    return Storage(str(tmp_path / "bucket"))
