"""Model construction: RLM weighting + the (possibly forked) RandomForestRegressor.

`aggregation_method` and `criterion="huber"` only exist on the thesis's
custom scikit-learn fork (see Desktop/Dissertação/scikit-learn, version
'1.5+myfork1'). On vanilla scikit-learn, `aggregation_method` is dropped
with a warning so the rest of the sweep still runs.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from statsmodels.robust.robust_linear_model import RLM


def rlm_weights(y: np.ndarray) -> np.ndarray:
    model = RLM(y, np.ones_like(y))
    return model.fit().weights


def build_random_forest(
    criterion: str,
    aggregation_method: str,
    max_features,
    n_estimators: int = 1000,
    random_state: int = 99661,
) -> RandomForestRegressor:
    kwargs = dict(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_leaf=1,
        random_state=random_state,
        n_jobs=1,
        criterion=criterion,
        aggregation_method=aggregation_method,
    )
    try:
        return RandomForestRegressor(**kwargs)
    except TypeError:
        warnings.warn(
            "This scikit-learn install doesn't support aggregation_method "
            "(the thesis fork isn't installed) -- dropping it and falling back "
            "to the stock RandomForestRegressor.",
            stacklevel=2,
        )
        kwargs.pop("aggregation_method")
        return RandomForestRegressor(**kwargs)
