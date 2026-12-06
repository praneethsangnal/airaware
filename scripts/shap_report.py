"""Explain the live model with SHAP (for the README and interviews).

    python scripts/shap_report.py --storage s3://YOUR-BUCKET
Writes reports/shap_summary.png and reports/feature_importance.csv.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from _common import add_storage_arg, get_storage  # noqa: E402

from airaware.features import to_matrix  # noqa: E402
from airaware.model_io import load_bundle  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_storage_arg(ap)
    ap.add_argument("--samples", type=int, default=2000)
    args = ap.parse_args()

    storage = get_storage(args)
    bundle = load_bundle(storage)
    if bundle is None:
        raise SystemExit("No live model yet (models/current.json missing).")
    holdout = storage.get_parquet(f"training/{bundle.version}/holdout.parquet")
    cols = bundle.manifest["feature_columns"]
    x = to_matrix(holdout, cols).sample(min(args.samples, len(holdout)), random_state=0)

    values = shap.TreeExplainer(bundle.booster).shap_values(x.to_numpy())
    out = Path("reports")
    out.mkdir(exist_ok=True)
    shap.summary_plot(values, x.to_numpy(), feature_names=cols, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(out / "shap_summary.png", dpi=150)
    imp = pd.Series(np.abs(values).mean(axis=0), index=cols).sort_values(ascending=False)
    imp.to_csv(out / "feature_importance.csv", header=["mean_abs_shap_log_pm25"])
    print(imp.head(10).round(4).to_string())
    print(f"\nsaved {out/'shap_summary.png'}")


if __name__ == "__main__":
    main()
