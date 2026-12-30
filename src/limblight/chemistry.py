"""Equilibrium abundances from the gas-phase tables shipped with Exo-Transmit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .opacity import SPECIES

METALLICITIES = (1, 5, 10, 30, 50, 100, 1000)  # times solar


@dataclass(frozen=True)
class ChemTable:
    temperature: np.ndarray  # ascending
    pressure: np.ndarray  # ascending, Pa
    species: tuple[str, ...]
    x: np.ndarray  # (P, T, species)

    def at(self, t: float, p) -> dict[str, np.ndarray]:
        """Mixing ratios at temperature `t`, interpolated in log pressure and log abundance."""
        logx = np.log(np.maximum(self.x, 1e-40))
        i = np.interp(t, self.temperature, np.arange(self.temperature.size))
        lo = min(int(i), self.temperature.size - 2)
        col = logx[:, lo] * (1 - (i - lo)) + logx[:, lo + 1] * (i - lo)
        lp = np.log(np.atleast_1d(p))
        return {s: np.exp(np.interp(lp, np.log(self.pressure), col[:, k])) for k, s in enumerate(self.species)}


def read(path: Path) -> ChemTable:
    lines = path.read_text().split("\n")
    names = tuple(lines[0].split()[2:])
    rows = [r for r in (ln.split() for ln in lines[1:]) if len(r) == len(names) + 2]
    a = np.array(rows, float)
    t, p = np.unique(a[:, 0]), np.unique(a[:, 1])
    if a.shape[0] != t.size * p.size:
        raise ValueError(f"{path}: {a.shape[0]} rows for a {t.size} x {p.size} grid")
    a = a[np.lexsort((a[:, 0], a[:, 1]))]
    return ChemTable(t, p, names, a[:, 2:].reshape(p.size, t.size, -1))


def tables(eos_dir: Path) -> dict[int, ChemTable]:
    return {m: read(eos_dir / f"eos_{m}Xsolar_cond.dat") for m in METALLICITIES}


def equilibrium(tabs: dict[int, ChemTable], t: float, metallicity: float, p: float = 1e3) -> dict[str, float]:
    """log10 mixing ratios of our species at one pressure level (default 10 mbar)."""
    m = min(tabs, key=lambda k: abs(np.log(k / metallicity)))
    x = tabs[m].at(float(np.clip(t, 100, 3000)), p)
    out = {s: float(np.log10(max(x[s][0], 1e-20))) for s in SPECIES if s in x}
    return {s: v for s, v in out.items() if v > -12}
