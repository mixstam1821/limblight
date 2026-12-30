import numpy as np
import pytest

from limblight import physics as ph
from limblight.opacity import SPECIES
from limblight.simulate import EDGES, WL, Planet


def test_matches_the_analytic_isothermal_limb(grey):
    """Lecavelier des Etangs et al. (2008): R_eff = R0 + H (gamma + ln tau0)."""
    t, mu, r0, g, x = 1000.0, 2.3, 7e7, 25.0, 1e-3
    h = ph.scale_height(t, mu, g)
    p0 = 1e5
    r = r0 + h * np.log(p0 / grey.pressure)  # constant gravity, as in the formula
    mix = np.zeros(len(SPECIES))
    mix[SPECIES.index("H2O")] = x
    alpha = ph.extinction(grey, t, mix, {}, np.zeros(grey.wl.size))
    got = ph.limb_radius(alpha, r, np.zeros(r.size, bool))
    # Slant depth at r0, where the grid is still optically thick
    tau0 = p0 / (ph.K_B * t) * x * 1e-25 * np.sqrt(2 * np.pi * r0 * h)
    want = r0 + h * (0.5772 + np.log(tau0))
    assert np.allclose(got, want, atol=0.05 * h)


def test_chords_add_up_to_the_full_path():
    r = np.linspace(12, 10, 50)
    dl = ph.chord_lengths(r)
    assert np.allclose(dl.sum(1), 2 * np.sqrt(r[0] ** 2 - r**2))
    assert (dl >= 0).all()


def test_high_cloud_hides_everything(grey):
    atm = ph.Atmosphere(1000, {"H2O": -3}, cloud_top=1.0)
    z = ph.effective_radius(grey, atm, 7e7, 10)
    clear = ph.effective_radius(grey, ph.Atmosphere(1000, {"H2O": -12}, cloud_top=1.0), 7e7, 10)
    assert np.allclose(z, clear, rtol=1e-3)


def test_heavier_gas_means_a_thinner_atmosphere():
    light, heavy = ph.Atmosphere(500), ph.Atmosphere(500, {"H2O": np.log10(0.5)})
    assert heavy.mixing()[2] > 4 * light.mixing()[2] * 0.9
    assert ph.scale_height(500, 2.3, 10) > ph.scale_height(500, 10, 10)


def test_rejects_impossible_atmospheres(grey):
    with pytest.raises(ValueError, match="add up"):
        ph.Atmosphere(500, {"H2O": -0.1, "CO2": -0.1}).mixing()
    with pytest.raises(ValueError, match="not bound"):
        ph.effective_radius(grey, ph.Atmosphere(2500), 1e7, 1.0)


def test_rebin_is_a_plain_mean():
    wl = np.linspace(1, 2, 1001)
    assert np.allclose(ph.rebin(wl, 3 * np.ones(1001), np.array([1.0, 1.3, 1.9])), 3)


def test_depth_and_heights_are_inverse():
    p = Planet(1100, 4.3, 9e7, 6.3e8)
    d = np.linspace(0.02, 0.022, WL.size)
    z, e = p.depth_to_heights(d, np.full(d.size, 1e-4))
    assert np.allclose(p.heights_to_depth(z), d)
    dz = p.depth_to_heights(d + 1e-4, d)[0] - z
    assert np.allclose(dz, e, rtol=0.01)
    assert EDGES.size == WL.size + 1
