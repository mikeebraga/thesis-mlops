# robust-rf-mlops

Refactor of an archived thesis experiment script ([`RLM_Best_Perf.py`](../../Desktop/Dissertação/Code/RLM_Best_Perf.py)) that compared robust Random Forest regression strategies (RLM-weighted fitting, Huber-loss split criterion, mean vs. median leaf aggregation) under simulated outlier contamination.

The original script was a sequence of copy-pasted experiment blocks with results pasted back in as comments. This version:

- Consolidates every variant into one parameterized `run_experiment()` call
- Drives the sweep from [`configs/experiments.yaml`](configs/experiments.yaml) instead of duplicated code blocks
- Logs params/metrics to **MLflow (local, file-based)** instead of print statements
- Swaps the original Dask cluster for `joblib.Parallel` — the repeated-runs parallelism doesn't need a distributed cluster for local experimentation

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The `criterion: huber` and `aggregation_method` options require the custom scikit-learn fork built for the thesis (not on PyPI). Without it, install standard scikit-learn and stick to `criterion: squared_error` / `absolute_error` in the config — `model.py` degrades gracefully (drops `aggregation_method` with a warning) if it detects the vanilla package.

## Data

By default `data.py` generates synthetic regression data (`sklearn.datasets.make_regression`), so the repo runs standalone without the original QTL-MAS genomic dataset (which wasn't committed here — it's not this repo's data to publish). To use the real thesis dataset, set `data.source: qtlmas` and `data.path` in the config to point at your local copy of `QTLMAS_training_2012.txt` / `QTLMAS_prediction_2012.txt`.

## Run

```bash
python -m robust_rf.run --config configs/experiments.yaml
mlflow ui   # inspect runs at http://127.0.0.1:5000
```

## Layout

```
configs/experiments.yaml   sweep definition (contamination, criterion, aggregation, weighting)
src/robust_rf/data.py      synthetic/real data loading + contamination simulation
src/robust_rf/model.py     RF construction (RLM weighting, criterion, aggregation)
src/robust_rf/metrics.py   PA / RMSPE / MAPE / trimmed variants (same formulas as the thesis script)
src/robust_rf/run.py       sweep runner + MLflow logging
```

## Known gaps vs. the original script

The original also had a "Robust Bootstrap" variant (`rWemRFboot`, `rHWeRFboot`) whose implementation wasn't in the reviewed excerpt — not reproduced here. Add it to `model.py` if needed.
