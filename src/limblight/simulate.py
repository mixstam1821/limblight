"""Training data for the retrieval network: random planets, exact physics.

Spectra are stored as apparent radius in units of a reference scale height computed from
things an observer knows (equilibrium temperature, gravity, and a hydrogen atmosphere).
That puts a hot Jupiter and a sub-Neptune on the same footing for the network.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import physics as ph
from .opacity import WL_MAX, WL_MIN, Opacities, load

RESOLUTION = 80
EDGES = ph.bin_edges(WL_MIN + 0.005, WL_MAX - 0.02, RESOLUTION)
WL = np.sqrt(EDGES[1:] * EDGES[:-1])
MU_REF = 2.3
GASES = ("H2O", "CO2", "CO", "CH4", "NH3", "SO2", "K")
NA_OVER_K = 1.2  # dex, solar ratio; both alkalis move together
LOG_X_MIN, LOG_X_MAX = -12.0, -1.0

# name, low, high: the prior is flat in these
PARAMS = (
    ("t_ratio", 0.5, 1.2),  # temperature / equilibrium temperature
    *((f"log_{g}", LOG_X_MIN, LOG_X_MAX) for g in GASES),
    ("log_cloud", 0.0, 6.0),  # log10 Pa
    ("log_haze", -1.0, 4.0),
)
NAMES = tuple(p[0] for p in PARAMS)
LOW = np.array([p[1] for p in PARAMS])
HIGH = np.array([p[2] for p in PARAMS])


@dataclass(frozen=True)
class Planet:
    """What is known before looking at the spectrum."""

    t_eq: float  # K
    gravity: float  # m/s^2
    radius: float  # m
    r_star: float = np.nan  # m

    @property
    def h_ref(self) -> float:
        return ph.scale_height(self.t_eq, MU_REF, self.gravity)

    def context(self) -> np.ndarray:
        """Standardised inputs for the network."""
        return np.array([
            np.log(self.t_eq / 900.0) / 0.6, np.log(self.gravity / 11.0) / 0.9, np.log(self.radius / self.h_ref / 100.0) / 0.9
        ])

    def depth_to_heights(self, depth, depth_err):
        """Transit depth (fraction) to apparent radius in reference scale heights."""
        k = np.sqrt(depth)
        s = self.r_star / self.h_ref
        return k * s, depth_err / (2 * k) * s

    def heights_to_depth(self, z):
        return (np.asarray(z) * self.h_ref / self.r_star) ** 2


def to_atmosphere(theta: np.ndarray, t_eq: float) -> ph.Atmosphere:
    v = dict(zip(NAMES, theta))
    logx = {g: float(v[f"log_{g}"]) for g in GASES}
    logx["Na"] = min(logx["K"] + NA_OVER_K, -1.0)
    return ph.Atmosphere(float(v["t_ratio"]) * t_eq, logx, 10 ** float(v["log_cloud"]), max(float(v["log_haze"]), 0.0))


def spectrum(op: Opacities, planet: Planet, theta: np.ndarray, exclude: str | None = None) -> np.ndarray:
    """Binned apparent radius in reference scale heights."""
    atm = to_atmosphere(theta, planet.t_eq)
    r = ph.effective_radius(op, atm, planet.radius, planet.gravity, exclude=exclude)
    return ph.rebin(op.wl, r, EDGES) / planet.h_ref


def draw_planet(rng: np.random.Generator) -> Planet:
    while True:
        p = Planet(
            float(np.exp(rng.uniform(np.log(280), np.log(2600)))),
            float(np.exp(rng.uniform(np.log(1.8), np.log(70)))),
            float(np.exp(rng.uniform(np.log(0.13), np.log(2.1)))) * ph.R_JUP,
        )
        # Skip puffballs whose atmosphere would not stay bound
        if p.radius / p.h_ref > 25:
            return p


def _chunk(args):
    opac_dir, cache, n, seed = args
    op = load(Path(opac_dir), Path(cache))
    rng = np.random.default_rng(seed)
    theta, ctx, z = np.empty((n, len(PARAMS)), np.float32), np.empty((n, 3), np.float32), np.empty((n, WL.size), np.float32)
    i = 0
    while i < n:
        p, th = draw_planet(rng), rng.uniform(LOW, HIGH)
        try:
            z[i] = spectrum(op, p, th)
        except ValueError:  # unbound, or mixing ratios above one
            continue
        theta[i], ctx[i] = th, p.context()
        i += 1
    return theta, ctx, z


def generate(opac_dir: Path, cache: Path, out: Path, n: int, seed: int = 1, workers: int | None = None) -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    load(opac_dir, cache)  # build the cache once, before forking
    size = 1000
    jobs = [(str(opac_dir), str(cache), size, [seed, k]) for k in range((n + size - 1) // size)]
    with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
        parts = list(pool.map(_chunk, jobs))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, theta=np.concatenate([p[0] for p in parts]), ctx=np.concatenate([p[1] for p in parts]),
             z=np.concatenate([p[2] for p in parts]), wl=WL)
