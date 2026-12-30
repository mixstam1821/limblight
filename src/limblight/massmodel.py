"""Planet mass from radius, starlight and host star, with intervals that mean what they say.

Two thirds of transiting planets have no measured mass, yet mass sets gravity and so the
size of every atmospheric signal. Quantile gradient boosting gives the median and a rough
interval; a conformal step then widens or narrows it until 68% really covers 68%.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

FEATURES = ("log_radius", "log_insolation", "log_star_mass", "log_period")
QUANTILES = (0.16, 0.5, 0.84)


def features(radius_rearth, insolation, star_mass, period) -> np.ndarray:
    return np.log10(np.column_stack([radius_rearth, insolation, star_mass, period]).astype(float))


def _fit(x, y, q):
    # A bigger planet of the same kind is heavier; among giants radius says little, so
    # the constraint simply lets the curve go flat there.
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=q, max_iter=160, learning_rate=0.05, max_leaf_nodes=10, min_samples_leaf=20,
        l2_regularization=1.0, monotonic_cst=[1, 0, 0, 0], random_state=0,
    ).fit(x, y)


@dataclass
class MassModel:
    models: list
    widen: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        """log10 mass in Earth masses at the 16th, 50th and 84th percentile."""
        lo, mid, hi = np.sort(np.column_stack([m.predict(x) for m in self.models]), axis=1).T
        return np.column_stack([np.minimum(lo - self.widen, mid), mid, np.maximum(hi + self.widen, mid)])


def fit(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> MassModel:
    """Conformalised quantile regression (Romano et al. 2019), calibrated on whole systems
    the quantile models have not seen."""
    miss = np.empty(y.size)
    for train, held in GroupKFold(5, shuffle=True, random_state=0).split(x, y, groups):
        lo, hi = (_fit(x[train], y[train], q).predict(x[held]) for q in (QUANTILES[0], QUANTILES[2]))
        miss[held] = np.maximum(lo - y[held], y[held] - hi)
    n = y.size
    return MassModel([_fit(x, y, q) for q in QUANTILES], float(np.quantile(miss, min(1, 0.68 * (n + 1) / n))))


def power_law(radius_rearth: np.ndarray) -> np.ndarray:
    """Baseline: Chen & Kipping (2017) mean relation, inverted. Its giant branch is flat, so
    planets past the turnover get 0.4 Jupiter masses times nothing better."""
    r = np.asarray(radius_rearth, float)
    m = (r / 1.008) ** (1 / 0.279)
    c = 1.008 * 2.04 ** (0.279 - 0.589)
    m = np.where(r > 1.008 * 2.04**0.279, (r / c) ** (1 / 0.589), m)
    return np.log10(np.minimum(m, 131.6))


def cross_validate(x, y, groups, folds: int = 10) -> dict:
    pred = np.empty((y.size, 3))
    for train, held in GroupKFold(folds, shuffle=True, random_state=1).split(x, y, groups):
        pred[held] = fit(x[train], y[train], groups[train]).predict(x[held])
    base = power_law(10 ** x[:, 0])
    small = x[:, 0] < np.log10(4)

    def rms(e):
        return float(np.sqrt(np.mean(e**2)))

    inside = (y >= pred[:, 0]) & (y <= pred[:, 2])
    return {
        "planets": int(y.size),
        "rms_dex": rms(pred[:, 1] - y), "rms_dex_power_law": rms(base - y),
        "rms_dex_small": rms((pred[:, 1] - y)[small]), "rms_dex_small_power_law": rms((base - y)[small]),
        "coverage_68": float(inside.mean()), "coverage_68_small": float(inside[small].mean()),
        "median_width_dex": float(np.median(pred[:, 2] - pred[:, 0])),
    }
