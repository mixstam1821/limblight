"""How many JWST transits does each planet need before we can tell a molecule is there?

For every planet we simulate the spectrum with and without a molecule, then project out
anything that temperature, clouds, haze, the other gases or a radius offset could mimic.
Only the leftover counts as evidence. That makes the numbers more cautious than a plain
with/without comparison.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa

from . import chemistry, noise
from . import physics as ph
from .opacity import Opacities, load
from .simulate import EDGES, WL

TARGET_SNR = 5.0
CLOUD_TOP = 1e3  # Pa (10 mbar): neither clear nor hopeless
MOLECULES = ("H2O", "CO2", "CO", "CH4", "NH3", "SO2")
MAX_TRANSITS = 1000


def metallicity_guess(mass_mearth: float) -> float:
    """Solar-system-like trend: Jupiter about 4, Saturn 12, Neptune 60 to 100 times solar."""
    return float(np.clip(10 ** (0.6 - 0.95 * np.log10(mass_mearth / 317.8)), 1, 100))


def scenario(chem, t_eq: float, mass_mearth: float, radius_rearth: float) -> tuple[str, float, ph.Atmosphere]:
    if radius_rearth < 1.6:
        # Rocky: no hydrogen left; a Venus- or Mars-like CO2 atmosphere with 1 bar at the surface
        logx = {"CO2": np.log10(0.95), "H2O": -4.0, "SO2": -4.0}
        return "CO2-rich, 1 bar", np.nan, ph.Atmosphere(t_eq, logx, cloud_top=1e5, filler="N2")
    met = metallicity_guess(mass_mearth)
    logx = chemistry.equilibrium(chem, t_eq, met)
    return "hydrogen-rich, equilibrium", met, ph.Atmosphere(t_eq, logx, cloud_top=CLOUD_TOP)


def detectability(signal, nuisance, wl, width, planet, mode) -> tuple[float, float]:
    """Signal-to-noise of one pass, and the (fractional) passes needed for TARGET_SNR."""

    def snr(n):
        rows, sig, nui = [], [], []
        for lo, hi, thr in mode.segments:
            m = (wl >= lo) & (wl <= hi)
            err = noise.depth_error(wl[m], width[m], planet["teff"], planet["mag_j"], planet["duration"], thr, n)
            offset = np.zeros((m.sum(), len(mode.segments)))
            offset[:, len(rows)] = 1  # every instrument gets its own depth offset
            rows.append(m)
            sig.append(signal[m] / err)
            nui.append(np.hstack([nuisance[:, m].T, offset]) / err[:, None])
        s, a = np.concatenate(sig), np.vstack(nui)
        norm = np.linalg.norm(a, axis=0)
        q, r = np.linalg.qr(a[:, norm > 0] / norm[norm > 0])
        q = q[:, np.abs(np.diag(r)) > 1e-7]
        return np.linalg.norm(s - q @ (q.T @ s))

    one = float(snr(1.0))
    if snr(MAX_TRANSITS) < TARGET_SNR:
        return one, np.nan
    lo, hi = 1e-3, float(MAX_TRANSITS)
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if snr(mid) >= TARGET_SNR else (mid, hi)
    return one, hi


def one_planet(op: Opacities, chem, planet: dict) -> tuple[list[dict], np.ndarray]:
    name, met, atm = scenario(chem, planet["t_eq"], planet["mass"], planet["radius"])
    r_p, g, r_s = planet["radius"] * ph.R_EARTH, planet["gravity"], planet["r_star"] * ph.R_SUN

    def depth(a, exclude=None):
        return ph.rebin(op.wl, (ph.effective_radius(op, a, r_p, g, exclude=exclude) / r_s) ** 2, EDGES)

    def changed(**kw):
        return ph.Atmosphere(**(atm.__dict__ | kw))

    base = depth(atm)
    present = [m for m in atm.log_x if atm.log_x[m] > -9]
    steps = {
        "t": depth(changed(temperature=atm.temperature * 1.03)) - base,
        "cloud": depth(changed(cloud_top=atm.cloud_top * 0.7)) - base,
        "haze": depth(changed(log_haze=1.0)) - base,
    }
    gas = {m: depth(changed(log_x=atm.log_x | {m: atm.log_x[m] - 0.1})) - base for m in present}
    mode = noise.pick_mode(planet["mag_j"])
    width = np.diff(EDGES)
    out = []
    for m in MOLECULES:
        row = {"planet_name": planet["name"], "scenario": name, "metallicity": met, "molecule": m,
               "mode": mode.name if mode else None, "log_x": atm.log_x.get(m), "signal_ppm": None,
               "snr_one_pass": None, "transits_5sigma": None}
        if m in present:
            signal = base - depth(atm, exclude=m)
            row["signal_ppm"] = float(np.ptp(signal) * 1e6)
            if mode:
                nuisance = np.stack([*steps.values(), *(v for k, v in gas.items() if k != m)])
                row["snr_one_pass"], n = detectability(signal, nuisance, WL, width, planet, mode)
                # A mode with two instruments needs that many visits per pass
                row["transits_5sigma"] = float(max(n, 1.0) * mode.visits) if np.isfinite(n) else None
        out.append(row)
    return out, base.astype(np.float32)


def _work(args):
    opac, cache, eos, planets = args
    op, chem = load(Path(opac), Path(cache)), chemistry.tables(Path(eos))
    rows, spectra, names = [], [], []
    for p in planets:
        try:
            r, s = one_planet(op, chem, p)
        except ValueError:  # atmosphere not bound with this mass; nothing sensible to report
            continue
        rows += r
        spectra.append(s)
        names.append(p["name"])
    return rows, names, spectra


SCHEMA = pa.schema([
    ("planet_name", pa.string()), ("scenario", pa.string()), ("metallicity", pa.float64()), ("molecule", pa.string()),
    ("mode", pa.string()), ("log_x", pa.float64()), ("signal_ppm", pa.float64()), ("snr_one_pass", pa.float64()),
    ("transits_5sigma", pa.float64()),
])


def build(planets: list[dict], exo_transmit: Path, cache: Path, workers: int | None = None):
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    load(exo_transmit / "Opac", cache)
    jobs = [(str(exo_transmit / "Opac"), str(cache), str(exo_transmit / "EOS"), planets[i : i + 100]) for i in range(0, len(planets), 100)]
    with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
        parts = list(pool.map(_work, jobs))
    rows = [r for p in parts for r in p[0]]
    names = [n for p in parts for n in p[1]]
    return pa.Table.from_pylist(rows, schema=SCHEMA), names, np.array([s for p in parts for s in p[2]], np.float32)
