"""Is the retrieval telling the truth? Three independent checks.

1. Calibration: over many unseen planets, does the 68% interval hold the truth 68% of the time?
2. Exact physics: importance sampling against the full radiative transfer model.
3. Real light: the published JWST NIRISS spectrum of WASP-39 b.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .retrieval import Observation, RetrievalNet, network_inputs, observe
from .simulate import HIGH, LOW, NAMES, Planet

WASP39_URL = (
    "https://raw.githubusercontent.com/afeinstein20/wasp39b_niriss_paper/main/data/ts/"
    "CMADF-WASP_39b_NIRISS_transmission_spectrum_R100.csv"
)
# Teq, gravity, radius, stellar radius (Faedi et al. 2011; Mancini et al. 2018)
WASP39 = Planet(t_eq=1120.0, gravity=4.26, radius=1.27 * 7.1492e7, r_star=0.9 * 6.957e8)


def read_wasp39(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wavelength (micron), depth and error (fractions)."""
    lines = [ln for ln in Path(path).read_text().splitlines() if ln and not ln.startswith("#")][1:]
    d = np.array([[float(v) for v in ln.split(",")[:4]] for ln in lines])
    d = d[np.argsort(d[:, 0])]
    return d[:, 0], d[:, 2] * 1e-6, d[:, 3] * 1e-6


def ranks(net: RetrievalNet, sims: Path, draws=512, seed=7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the true value falls among posterior samples, for unseen planets (0 to 1)."""
    with np.load(sims) as f:
        theta, z, ctx = f["theta"], torch.as_tensor(f["z"]), torch.as_tensor(f["ctx"])
    z = z - z.mean(-1, keepdim=True)
    inputs = network_inputs(*observe(z, torch.Generator().manual_seed(seed)), ctx)
    torch.manual_seed(seed)
    out, sd, med = np.empty(theta.shape), np.empty(theta.shape), np.empty(theta.shape)
    for i in range(len(theta)):
        s = LOW + net.sample(inputs[i], draws)[0].numpy() * (HIGH - LOW)
        out[i], sd[i], med[i] = (s < theta[i]).mean(0), s.std(0), np.median(s, 0)
    return out, sd / ((HIGH - LOW) / np.sqrt(12)), np.abs(med - theta)


def calibration(rank: np.ndarray, shrink: np.ndarray, error: np.ndarray) -> dict:
    """Coverage of central intervals; `informative` keeps cases where the data taught us something."""
    dist = np.abs(rank - 0.5) * 2
    out = {}
    for i, name in enumerate(NAMES):
        told = shrink[:, i] < 0.35
        out[name] = {
            "coverage_68": float((dist[:, i] < 0.68).mean()),
            "coverage_95": float((dist[:, i] < 0.95).mean()),
            "constrained_fraction": float(told.mean()),
            "coverage_68_constrained": float((dist[told, i] < 0.68).mean()) if told.sum() > 50 else None,
            "median_error_constrained": float(np.median(error[told, i])) if told.any() else None,
        }
    return out


def synthetic(net, op, planet: Planet, theta: np.ndarray, err_depth: np.ndarray, seen: np.ndarray, seed=0) -> Observation:
    from .simulate import spectrum

    z = spectrum(op, planet, theta)
    _, err = planet.depth_to_heights(planet.heights_to_depth(z), err_depth)
    z = z + err * np.random.default_rng(seed).standard_normal(z.size)
    s = seen > 0
    return Observation(planet, np.where(s, z - np.average(z[s], weights=err[s] ** -2), 0), np.where(s, err, 1), seen.astype(float))
