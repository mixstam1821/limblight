"""Molecular cross sections: read the Exo-Transmit tables once, cache them on our grid.

The tables (Freedman et al. 2008, 2014; Lupu et al. 2014) are distributed with
Exo-Transmit under GPL-3, so they are downloaded at run time and never redistributed here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPECIES = ("H2O", "CO2", "CO", "CH4", "NH3", "SO2", "H2S", "HCN", "Na", "K")
MASS = {
    "H2": 2.016, "He": 4.0026, "H2O": 18.015, "CO2": 44.010, "CO": 28.010, "CH4": 16.043,
    "NH3": 17.031, "SO2": 64.064, "H2S": 34.081, "HCN": 27.025, "Na": 22.990, "K": 39.098, "N2": 28.013,
}
WL_MIN, WL_MAX = 0.6, 5.35  # micron
N_LAYERS = 70
P_TOP, P_BOTTOM = 1e-2, 1e6  # Pa
FLOOR = 1e-50  # m^2, keeps logs finite where a molecule does not absorb


@dataclass(frozen=True)
class Opacities:
    wl: np.ndarray  # micron, resolving power 1000
    temperature: np.ndarray  # K
    pressure: np.ndarray  # Pa, the layer grid, top to bottom
    log_sigma: np.ndarray  # (species, T, layer, wl), ln m^2 per molecule
    cia_h2h2: np.ndarray  # (T, wl), m^5
    cia_h2he: np.ndarray
    cia_co2co2: np.ndarray

    def __post_init__(self):
        assert self.log_sigma.shape == (len(SPECIES), self.temperature.size, self.pressure.size, self.wl.size)


def read_table(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One Exo-Transmit file as (T, P, wavelength in m, sigma[wl, P, T])."""
    with open(path) as f:
        t = np.array(f.readline().split(), float)
        p = np.array(f.readline().split(), float)
        flat = np.array(f.read().split(), float)
    block = 1 + p.size * (1 + t.size)
    if flat.size % block:
        raise ValueError(f"{path}: unexpected length {flat.size}, not a multiple of {block}")
    flat = flat.reshape(-1, block)
    body = flat[:, 1:].reshape(-1, p.size, 1 + t.size)
    # The leading column repeats log10(P); some files have rounding in it.
    if not np.allclose(body[0, :, 0], np.log10(p), atol=0.01):
        raise ValueError(f"{path}: pressure column does not match the header")
    return t, p, flat[:, 0], body[:, :, 1:]


def read_cia(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(path) as f:
        t = np.array(f.readline().split(), float)
        flat = np.array(f.read().split(), float)
    n = flat.size // t.size
    blocks = flat.reshape(t.size, n)
    if not np.allclose(blocks[:, 0], t):
        raise ValueError(f"{path}: temperature headers out of order")
    rows = blocks[:, 1:].reshape(t.size, -1, 15)
    return t, rows[0, :, 0], rows[:, :, 1:]


def layer_pressures(n: int = N_LAYERS) -> np.ndarray:
    return np.geomspace(P_TOP, P_BOTTOM, n)


def build(opac_dir: Path, wl_range=(WL_MIN, WL_MAX), n_layers: int = N_LAYERS) -> Opacities:
    layers = layer_pressures(n_layers)
    out = []
    for name in SPECIES:
        t, p, wl_m, sigma = read_table(opac_dir / f"opac{name}.dat")
        wl = wl_m * 1e6
        keep = (wl >= wl_range[0]) & (wl <= wl_range[1])
        logs = np.log(np.maximum(sigma[keep], FLOOR))  # (wl, P, T)
        # Linear in log P onto the fixed layer grid
        x = np.interp(np.log(layers), np.log(p), np.arange(p.size))
        lo = np.minimum(x.astype(int), p.size - 2)
        w = (x - lo)[None, :, None]
        on_layers = logs[:, lo] * (1 - w) + logs[:, lo + 1] * w
        out.append(on_layers.transpose(2, 1, 0).astype(np.float32))
    t_cia, wl_cia, cia = read_cia(opac_dir / "opacCIA.dat")
    if not (np.allclose(t_cia, t) and np.allclose(wl_cia, wl_m, rtol=1e-4)):
        raise ValueError("CIA grid differs from the molecular grid")
    cia = np.where(cia > 1e-90, cia, 0.0)[:, keep]
    return Opacities(wl[keep], t, layers, np.stack(out), cia[..., 0], cia[..., 1], cia[..., 6])


def load(opac_dir: Path, cache: Path) -> Opacities:
    if not cache.exists():
        op = build(opac_dir)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp.npz")
        np.savez(tmp, **op.__dict__)
        tmp.rename(cache)
    with np.load(cache) as z:
        return Opacities(**{k: z[k] for k in z.files})
