"""JWST error bars from first principles, checked against a real observation.

Photon noise from a blackbody star normalised to its J magnitude, plus a floor that does
not average down. For planning only; use PandExo before writing a proposal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

H, C, KB = 6.62607015e-34, 2.99792458e8, 1.380649e-23
AREA = 25.4  # m^2
F_J = 3.129e-9  # W m^-2 um^-1 at J = 0 (2MASS)
WL_J = 1.235
FLOOR = 15e-6  # transit depth per bin
# Effective SOSS efficiency, including everything our photon budget ignores. Read off the
# published WASP-39 b errors (Feinstein et al. 2023); tests/test_real_data.py checks it.
# NIRSpec values below are round numbers, not calibrated.
SOSS = ((0.86, 0.23), (0.99, 0.39), (1.15, 0.67), (1.38, 0.57), (1.54, 0.40), (1.72, 0.28), (1.91, 0.19),
        (2.14, 0.12), (2.40, 0.074), (2.80, 0.045))


@dataclass(frozen=True)
class Mode:
    name: str
    segments: tuple[tuple, ...]  # wavelength range in micron, efficiency (number or table)
    visits: int  # transits needed to cover all segments once
    j_limit: float


PRISM = Mode("NIRSpec PRISM", ((0.62, 5.25, 0.45),), 1, 10.5)
COMBO = Mode("NIRISS SOSS + NIRSpec G395H", ((0.86, 2.80, SOSS), (2.88, 5.14, 0.40)), 2, 6.8)
G395H = Mode("NIRSpec G395H", ((2.88, 5.14, 0.40),), 1, 5.0)
MODES = (PRISM, COMBO, G395H)


def pick_mode(mag_j: float) -> Mode | None:
    """Widest coverage that does not saturate. None for stars too bright for all three."""
    return next((m for m in MODES if mag_j >= m.j_limit), None)


def photon_rate(wl_um: np.ndarray, teff: float, mag_j: float) -> np.ndarray:
    """Stellar photons per second, m^2 and micron at Earth."""

    def planck(w):
        return 1 / (w**5 * np.expm1(H * C / (w * 1e-6 * KB * teff)))

    flux = F_J * 10 ** (-0.4 * mag_j) * planck(wl_um) / planck(WL_J)
    return flux * wl_um * 1e-6 / (H * C)


def depth_error(wl, width, teff, mag_j, duration_hours, throughput, transits=1) -> np.ndarray:
    """One-sigma transit depth error per bin, equal time in and out of transit."""
    if not np.isscalar(throughput):
        throughput = np.interp(wl, *np.transpose(throughput))
    n = photon_rate(np.asarray(wl), teff, mag_j) * AREA * throughput * width * duration_hours * 3600 * transits
    return np.hypot(np.sqrt(2 / n), FLOOR)
