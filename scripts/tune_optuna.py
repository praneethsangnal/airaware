"""Optional, run locally once: tune XGBoost hyperparameters with Optuna and save them to
config/hyperparams.json. The retraining Lambda then uses them for every automatic retrain.

    python scripts/tune_optuna.py --storage s3://YOUR-BUCKET --trials 40
"""
import argparse

import numpy as np
import optuna
import xgboost as xgb
from _common import add_storage_arg, get_storage

from airaware.config import DEFAULT_HYPERPARAMS
from airaware.features import to_matrix
from airaware.training import build_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_storage_arg(ap)
    ap.add_argument("--trials", type=int, default=40)
    args = ap.parse_args()

    storage = get_storage(args)
    ds = build_dataset(storage)
    dtrain = xgb.DMatrix(to_matrix(ds.train).to_numpy(), label=ds.train["y"].to_numpy())
    dval = xgb.DMatrix(to_matrix(ds.val).to_numpy(), label=ds.val["y"].to_numpy())

    def objective(trial):
        params = {
            "objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist", "seed": 42,
            "eta": trial.suggest_float("eta", 0.02, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        }
        booster = xgb.train(params, dtrain, 1000, evals=[(dval, "v")], early_stopping_rounds=30,
                            verbose_eval=False)
        trial.set_user_attr("rounds", booster.best_iteration + 1)
        delta = booster.predict(dval, iteration_range=(0, booster.best_iteration + 1))
        pred = np.clip(np.expm1(delta + np.log1p(ds.val["pm25_lag_0"].to_numpy())), 0, None)
        return float(np.abs(pred - ds.val["y_raw"].to_numpy()).mean())  # MAE in ug/m3

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=args.trials)
    best = {**DEFAULT_HYPERPARAMS, **study.best_params,
            "num_round": int(study.best_trial.user_attrs["rounds"] * 1.1) + 1}
    storage.put_json("config/hyperparams.json", best)
    print(f"best validation MAE {study.best_value:.2f} ug/m3\n{best}")


if __name__ == "__main__":
    main()
