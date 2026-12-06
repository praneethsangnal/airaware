"""Train on your REAL data without AWS (reads/writes a local folder), then apply the same
promotion gate the cloud pipeline uses.

    python scripts/train_local.py --storage ./data

Run discover_stations.py and backfill.py (with the same --storage) first.
"""
import argparse

from _common import add_storage_arg, get_storage

from airaware.config import MIN_TRAIN_ROWS
from airaware.evaluation import evaluate_and_promote, summarize
from airaware.timeutil import utc_now
from airaware.training import (build_dataset, get_hyperparams, train_local,
                               write_training_artifacts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_storage_arg(ap)
    args = ap.parse_args()
    storage = get_storage(args)

    ds = build_dataset(storage)
    print(f"rows -> train: {len(ds.train)}, validation: {len(ds.val)}, holdout: {len(ds.holdout)}")
    if len(ds.train) < MIN_TRAIN_ROWS or ds.val.empty or ds.holdout.empty:
        raise SystemExit(
            f"Not enough data yet (need at least {MIN_TRAIN_ROWS} training rows plus validation "
            "and holdout weeks). Backfill more history or let the hourly job collect more.")

    run_id = utc_now().strftime("%Y%m%dT%H%M%S")
    params = get_hyperparams(storage)
    write_training_artifacts(storage, run_id, ds, params)
    tar_key = train_local(storage, run_id, ds, params)
    result = evaluate_and_promote(storage, run_id, storage.get_bytes(tar_key))

    print("\n" + summarize(result))
    print("\nMAE by horizon (model vs 'same as now'), ug/m3:")
    for h, mae in result["candidate"]["mae_by_horizon"].items():
        base = result["persistence_baseline"]["mae_by_horizon"][h]
        print(f"  +{h:>2}h  {mae:7.2f} vs {base:7.2f}")
    if result["promoted"]:
        print("\nThe model is live: models/current.json now points at it.")


if __name__ == "__main__":
    main()
