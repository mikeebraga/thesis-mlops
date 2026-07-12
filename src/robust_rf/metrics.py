"""Evaluation metrics, same formulas/naming as the thesis script.

Note the thesis's naming is kept as-is even where it's not textbook-standard:
`mape` here is mean *absolute* error (not percentage error), and `rmspe` is
the root mean squared error -- carried over from Code/RLM_Best_Perf.py.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr


def evaluate(pred: np.ndarray, y_val: np.ndarray, trim_fraction: float = 0.1) -> dict:
    n_val = len(y_val)

    if np.all(pred == pred[0]) or np.all(y_val == y_val[0]):
        pa = np.nan
    else:
        pa = pearsonr(pred, y_val)[0]

    rmspe = np.sqrt(np.mean((pred - y_val) ** 2))
    mape = np.mean(np.abs(pred - y_val))

    keep = n_val - int(n_val * trim_fraction)
    sorted_sq_errors = np.sort((pred - y_val) ** 2)
    trim_rmspe = np.sqrt(np.mean(sorted_sq_errors[:keep]))
    sorted_abs_errors = np.sort(np.abs(pred - y_val))
    trim_mape = np.mean(sorted_abs_errors[:keep])

    return {
        "pa": pa,
        "rmspe": rmspe,
        "mape": mape,
        "trim_rmspe": trim_rmspe,
        "trim_mape": trim_mape,
    }
