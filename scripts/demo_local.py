"""Run the WHOLE pipeline offline on synthetic data, no AWS or network needed:
raw -> transform -> train -> evaluate/promote -> inference -> alert.

    python scripts/demo_local.py

The data is synthetic, so the numbers only prove the plumbing works.
"""
import argparse
import tempfile

import pandas as pd
from _common import add_storage_arg, get_storage  # noqa: F401

from airaware.config import DEFAULT_HYPERPARAMS
from airaware.evaluation import evaluate_and_promote, summarize
from airaware.inference import run_inference
from airaware.pipeline import run_transform
from airaware.storage import Storage
from airaware.synthetic import make_synthetic, to_raw_openaq, to_raw_weather
from airaware.training import build_dataset, train_local, write_training_artifacts

END = pd.Timestamp("2026-11-30")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keep", help="folder to keep the generated 'bucket' in (default: temp)")
    args = ap.parse_args()

    storage = Storage(args.keep or tempfile.mkdtemp(prefix="airaware-demo-"))
    long_df, weather, stations = make_synthetic(n_days=60, end=END)
    storage.put_json("config/stations.json", {"stations": stations})

    print("1) transform: raw JSON -> validated silver + quarantine")
    quarantined = 0
    for day0 in pd.date_range(long_df["ts"].min().normalize(), END, freq="5D"):
        day1 = min(day0 + pd.Timedelta(days=5), END)
        storage.put_json("raw/o.json", to_raw_openaq(long_df, stations, day0, day1))
        storage.put_json("raw/w.json", to_raw_weather(weather, day0, day1))
        quarantined += run_transform(storage, "raw/o.json", "raw/w.json", now=END)["quarantined_rows"]
    print(f"   quarantined {quarantined} faulty sensor rows\n")

    print("2) build training set + train (open-source XGBoost stands in for SageMaker)")
    ds = build_dataset(storage)
    hp = {**DEFAULT_HYPERPARAMS, "num_round": 300, "eta": 0.1}
    write_training_artifacts(storage, "demo1", ds, hp)
    tar_key = train_local(storage, "demo1", ds, hp)
    print(f"   train/val/holdout rows: {len(ds.train)}/{len(ds.val)}/{len(ds.holdout)}\n")

    print("3) evaluate + promote")
    result = evaluate_and_promote(storage, "demo1", storage.get_bytes(tar_key))
    print("   " + summarize(result).replace("\n", "\n   "))
    print("   MAE by horizon (model vs persistence):")
    for h, mae in result["candidate"]["mae_by_horizon"].items():
        base = result["persistence_baseline"]["mae_by_horizon"][h]
        print(f"     +{h:>2}h  {mae:6.2f} vs {base:6.2f}")

    print("\n4) inference + alert")
    out = run_inference(storage, as_of=END, threshold=80.0,
                        notify_fn=lambda s, m: print(f"   [SNS] {s}\n   " + m.replace("\n", "\n   ")))
    print(f"   {out['rows']} forecasts from {out['stations']} stations, model {out['model_version']}")
    print(storage.get_parquet("predictions/latest.parquet").head(8).to_string(index=False))


if __name__ == "__main__":
    main()
