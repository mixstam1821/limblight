"""Transmission spectra: starlight crossing the limb of a planet.

A one-dimensional, hydrostatic, isothermal-or-layered atmosphere. For every impact
parameter the slant optical depth is the sum over shells of n * sigma * path length;
the transit depth then follows from integrating the opaque area. SI units inside.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .opacity import MASS, SPECIES, Opacities

K_B = 1.380649e-23
AMU = 1.66053907e-27
G = 6.6743e-11
R_JUP, M_JUP = 7.1492e7, 1.89813e27
R_EARTH, M_EARTH = 6.3781e6, 5.9722e24
R_SUN = 6.957e8
HE_TO_H2 = 0.17 / 0.83  # solar, by number


@dataclass
class Atmosphere:
    """Composition is by volume mixing ratio; whatever is left over is H2 + He
    (or `filler`, for planets that have lost their hydrogen)."""

    temperature: float
    log_x: dict[str, float] = field(default_factory=dict)
    cloud_top: float = 1e7  # Pa; opaque below this pressure
    log_haze: float = 0.0  # log10 multiple of H2 Rayleigh scattering at 0.35 micron
    haze_slope: float = -4.0
    filler: str = "H2He"

    def mixing(self) -> tuple[np.ndarray, dict[str, float], float]:
        x = np.array([10.0 ** self.log_x.get(s, -30.0) for s in SPECIES])
        if x.sum() > 1:
            raise ValueError(f"mixing ratios add up to {x.sum():.3g}")
        rest = 1.0 - x.sum()
        if self.filler == "H2He":
            bulk = {"H2": rest / (1 + HE_TO_H2), "He": rest * HE_TO_H2 / (1 + HE_TO_H2)}
        else:
            bulk = {self.filler: rest}
        mu = sum(v * MASS[k] for k, v in bulk.items()) + sum(v * MASS[s] for v, s in zip(x, SPECIES))
        return x, bulk, mu


def scale_height(temperature: float, mu: float, gravity: float) -> float:
    return K_B * temperature / (mu * AMU * gravity)


def rayleigh(wl_um: np.ndarray, bulk: dict[str, float], x_co2: float) -> np.ndarray:
    """m^2 per molecule of gas. H2: Dalgarno & Williams (1962); others scaled from
    their polarisability relative to H2."""
    a = wl_um * 1e4  # angstrom
    h2 = (8.14e-13 / a**4 + 1.28e-6 / a**6 + 1.61 / a**8) * 1e-4
    rel = {"H2": 1.0, "He": 0.066, "N2": 4.7}
    return h2 * (sum(rel[k] * v for k, v in bulk.items()) + 10.6 * x_co2)


def interp_t(op: Opacities, t: float) -> tuple[int, float]:
    x = np.interp(t, op.temperature, np.arange(op.temperature.size))
    lo = min(int(x), op.temperature.size - 2)
    return lo, float(x - lo)


def radii(op: Opacities, t: float, mu: float, radius: float, gravity: float, p_ref: float) -> np.ndarray:
    """Altitude of every layer, with gravity falling off as 1/r^2. Closed form for an
    isothermal ideal gas: 1/r = 1/R - (H/R^2) ln(p_ref/p)."""
    h = scale_height(t, mu, gravity)
    inv = 1.0 / radius - h / radius**2 * np.log(p_ref / op.pressure)
    if inv.min() <= 0.1 / radius:
        raise ValueError("atmosphere is not bound: scale height too large for this planet")
    return 1.0 / inv


def chord_lengths(r: np.ndarray) -> np.ndarray:
    """dl[j, k]: path through shell k (between r[k-1] and r[k]) for a ray grazing r[j].
    Radii run from the top down; shell 0 is empty."""
    half = np.sqrt(np.maximum(r[None, :] ** 2 - r[:, None] ** 2, 0.0))
    dl = np.zeros((r.size, r.size))
    dl[:, 1:] = 2 * (half[:, :-1] - half[:, 1:])
    return dl


def extinction(
    op: Opacities, t: float, x: np.ndarray, bulk: dict, scatter: np.ndarray, exclude: str | None = None
) -> np.ndarray:
    """Extinction coefficient (1/m) per layer and wavelength. `x` holds one mixing ratio
    per species, or one per species and layer."""
    x = np.asarray(x, float).reshape(len(SPECIES), -1)
    n = op.pressure / (K_B * t)
    lo, w = interp_t(op, t)
    sigma = np.zeros((op.pressure.size, op.wl.size), np.float32)
    for i, name in enumerate(SPECIES):
        if x[i].max() < 1e-14 or name == exclude:
            continue
        ls = op.log_sigma[i]
        sigma += x[i, :, None].astype(np.float32) * np.exp(ls[lo] * np.float32(1 - w) + ls[lo + 1] * np.float32(w))

    def at_t(table):
        return table[lo] * (1 - w) + table[lo + 1] * w

    h2, he = bulk.get("H2", 0.0), bulk.get("He", 0.0)
    cia = h2**2 * at_t(op.cia_h2h2) + h2 * he * at_t(op.cia_h2he)
    if exclude != "CO2":
        cia = cia + x[SPECIES.index("CO2")].mean() ** 2 * at_t(op.cia_co2co2)
    return n[:, None] * (sigma + scatter) + (n**2)[:, None] * cia


def limb_radius(alpha: np.ndarray, r: np.ndarray, opaque: np.ndarray) -> np.ndarray:
    """Radius of the opaque disc that blocks as much light as this atmosphere does."""
    mid = np.empty_like(alpha)  # extinction inside a shell: mean of its two edges
    mid[0] = 0
    mid[1:] = 0.5 * (alpha[1:] + alpha[:-1])
    trans = np.exp(-(chord_lengths(r) @ mid))
    trans[opaque] = 0.0
    blocked = 2 * r[:, None] * (1 - trans)
    rings = 0.5 * (blocked[1:] + blocked[:-1]) * (r[:-1] - r[1:])[:, None]
    return np.sqrt(r[-1] ** 2 + rings.sum(0))


def effective_radius(
    op: Opacities, atm: Atmosphere, radius: float, gravity: float, p_ref: float = 1e3, exclude: str | None = None
) -> np.ndarray:
    """Apparent planet radius (m) at every wavelength of the opacity grid.

    `radius` and `gravity` are defined at `p_ref`. `exclude` switches off one
    molecule's absorption while leaving the structure untouched.
    """
    x, bulk, mu = atm.mixing()
    r = radii(op, atm.temperature, mu, radius, gravity, p_ref)
    scatter = rayleigh(op.wl, bulk, x[SPECIES.index("CO2")])
    if atm.log_haze > 0:
        h2_035 = rayleigh(np.array([0.35]), {"H2": 1.0}, 0.0)[0]
        scatter = scatter + 10**atm.log_haze * h2_035 * (op.wl / 0.35) ** atm.haze_slope
    alpha = extinction(op, atm.temperature, x, bulk, scatter, exclude)
    return limb_radius(alpha, r, op.pressure >= atm.cloud_top)


def bin_edges(wl_min: float, wl_max: float, resolution: float) -> np.ndarray:
    n = int(np.floor(np.log(wl_max / wl_min) * resolution))
    return wl_min * np.exp(np.arange(n + 1) / resolution)


def rebin(wl: np.ndarray, y: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean of the native points in every bin (last axis is wavelength)."""
    idx = np.searchsorted(wl, edges)
    count = np.diff(idx)
    if (count == 0).any():
        raise ValueError("a wavelength bin holds no model points")
    c = np.concatenate([np.zeros((*y.shape[:-1], 1)), np.cumsum(y, -1, dtype=float)], -1)
    return (c[..., idx[1:]] - c[..., idx[:-1]]) / count
