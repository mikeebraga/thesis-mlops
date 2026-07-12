"""Data loading and outlier-contamination simulation.

Contamination formulas are ported as-is from the thesis script
(Code/RLM_Best_Perf.py) so the two contamination modes ("shift" and
"variance") reproduce the same behaviour, just seeded through an explicit
np.random.Generator instead of global np.random.seed calls.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray

    @property
    def n_features(self) -> int:
        return self.X.shape[1]


def load_synthetic(n_samples: int, n_features: int, noise: float, val_fraction: float, random_state: int) -> Dataset:
    X, y = make_regression(n_samples=n_samples, n_features=n_features, noise=noise, random_state=random_state)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=val_fraction, random_state=random_state)
    return Dataset(X_train, y_train, X_val, y_val)


def load_qtlmas(path: str, val_fraction: float, random_state: int) -> Dataset:
    """Loader for the original QTL-MAS 2012 genomic dataset used in the thesis.

    Only the SNP-filtering step from RF_Implementation.ipynb is reproduced
    here (columns matching '^m'); the notebook's target-column selection
    wasn't captured when this was ported, so wire it up before use.
    """
    import pandas as pd

    train_df = pd.read_csv(f"{path}/QTLMAS_training_2012.txt", sep="\t")
    snips = train_df.filter(regex=r"^m")
    X = snips.iloc[:-1, :].to_numpy()
    raise NotImplementedError(
        "QTL-MAS target column extraction wasn't ported from RF_Implementation.ipynb "
        "-- fill in `y` selection here before using data.source: qtlmas."
    )


def contaminate_shift(y: np.ndarray, pct: float, shift: float, rng: np.random.Generator) -> np.ndarray:
    """Replace a random subset of y with values drawn from a shifted normal."""
    n_cont = int(len(y) * pct)
    cont_obs = rng.normal(np.mean(y) + shift * np.std(y), np.std(y), n_cont)
    positions = rng.choice(len(y), n_cont, replace=False)
    y_contaminated = np.array(y)
    y_contaminated[positions] = cont_obs
    return y_contaminated


def contaminate_variance(y: np.ndarray, pct: float, variance_factor: float, rng: np.random.Generator) -> np.ndarray:
    """Replace a random subset of y with values drawn from a variance-inflated normal."""
    n_cont = int(len(y) * pct)
    cont_obs = rng.normal(np.mean(y), np.std(y) * variance_factor, n_cont)
    positions = rng.choice(len(y), n_cont, replace=False)
    y_contaminated = np.array(y)
    y_contaminated[positions] = cont_obs
    return y_contaminated


def apply_contamination(y: np.ndarray, contamination: dict, rng: np.random.Generator) -> np.ndarray:
    kind = contamination.get("type", "none")
    if kind == "none":
        return np.array(y)
    if kind == "shift":
        return contaminate_shift(y, contamination["pct"], contamination["shift"], rng)
    if kind == "variance":
        return contaminate_variance(y, contamination["pct"], contamination["variance_factor"], rng)
    raise ValueError(f"Unknown contamination type: {kind}")
