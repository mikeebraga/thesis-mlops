"""Sweep runner: reads configs/experiments.yaml, runs each scenario `repeats`
times in parallel (joblib, replacing the original Dask cluster), and logs
params + averaged metrics to a local MLflow tracking store (./mlruns).
"""
from __future__ import annotations

import argparse
import time

import mlflow
import numpy as np
import yaml
from joblib import Parallel, delayed

from robust_rf.data import Dataset, apply_contamination, load_qtlmas, load_synthetic
from robust_rf.metrics import evaluate
from robust_rf.model import build_random_forest, rlm_weights


def single_run(seed: int, data: Dataset, scenario: dict, mtry: int) -> dict:
    rng = np.random.default_rng(seed)
    y_c = apply_contamination(data.y, scenario["contamination"], rng)

    if scenario["weighting"] == "rlm":
        weights = rlm_weights(y_c)
        y_fit = weights * y_c
    else:
        y_fit = y_c

    model = build_random_forest(
        criterion=scenario["criterion"],
        aggregation_method=scenario["aggregation_method"],
        max_features=mtry,
    )
    model.fit(data.X, y_fit)
    pred = model.predict(data.X_val)
    return evaluate(pred, data.y_val)


def run_scenario(data: Dataset, scenario: dict, repeats: int, mtry: int) -> dict:
    start = time.time()
    results = Parallel(n_jobs=-1)(
        delayed(single_run)(seed=1000 + b, data=data, scenario=scenario, mtry=mtry) for b in range(repeats)
    )
    elapsed = time.time() - start

    keys = results[0].keys()
    means = {k: float(np.nanmean([r[k] for r in results])) for k in keys}
    means["total_time_seconds"] = elapsed
    return means


def load_data(cfg: dict) -> Dataset:
    d = cfg["data"]
    if d["source"] == "synthetic":
        return load_synthetic(
            n_samples=d["n_samples"],
            n_features=d["n_features"],
            noise=d["noise"],
            val_fraction=d["val_fraction"],
            random_state=d["random_state"],
        )
    if d["source"] == "qtlmas":
        return load_qtlmas(path=d["path"], val_fraction=d["val_fraction"], random_state=d["random_state"])
    raise ValueError(f"Unknown data source: {d['source']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data = load_data(cfg)
    mtry = max(1, int(data.n_features * cfg["mtry_fraction"]))

    mlflow.set_experiment(cfg["experiment_name"])

    for scenario in cfg["scenarios"]:
        with mlflow.start_run(run_name=scenario["name"]):
            mlflow.log_params(
                {
                    "criterion": scenario["criterion"],
                    "aggregation_method": scenario["aggregation_method"],
                    "weighting": scenario["weighting"],
                    "contamination_type": scenario["contamination"].get("type"),
                    "contamination_pct": scenario["contamination"].get("pct"),
                    "contamination_shift": scenario["contamination"].get("shift"),
                    "contamination_variance_factor": scenario["contamination"].get("variance_factor"),
                    "mtry": mtry,
                    "repeats": cfg["repeats"],
                }
            )
            try:
                metrics = run_scenario(data, scenario, cfg["repeats"], mtry)
            except Exception as exc:
                mlflow.set_tag("status", "failed")
                mlflow.set_tag("error", str(exc))
                print(f"[{scenario['name']}] FAILED: {exc}")
                continue
            mlflow.log_metrics(metrics)
            print(f"[{scenario['name']}] {metrics}")


if __name__ == "__main__":
    main()
