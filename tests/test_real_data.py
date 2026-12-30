"""Checks against published results. Run `limblight refresh` and `limblight train` first."""

import numpy as np
import pytest

from limblight import catalogue, chemistry, noise, opacity, retrieval, validate
from limblight import physics as ph
from limblight.config import Paths
from limblight.opacity import MASS, SPECIES

pytestmark = pytest.mark.data
P = Paths.default()


@pytest.fixture(scope="module")
def op():
    if not (P.exo_transmit / "Opac").exists():
        pytest.skip("opacity tables not downloaded")
    return opacity.load(P.exo_transmit / "Opac", P.opacity_cache)


@pytest.fixture(scope="module")
def wasp39():
    f = P.raw / "wasp39b_niriss.csv"
    return validate.read_wasp39(f if f.exists() else catalogue.download(validate.WASP39_URL, f))


def test_reproduces_exo_transmit(op, monkeypatch):
    """Their shipped example (800 K, solar), copying their linear-in-pressure interpolation."""
    root = P.exo_transmit
    ref = np.loadtxt(root / "Spectra" / "default.dat", skiprows=2)
    wl = ref[:, 0] * 1e6
    keep = (wl >= opacity.WL_MIN) & (wl <= opacity.WL_MAX)
    r_star, r0, p0, t = 7e8, 6.4e6, 1.0137835e5, 800
    want = np.sqrt(ref[keep, 1] / 100) * r_star

    nodes = np.geomspace(1e-4, 1e8, 13)
    monkeypatch.setattr(opacity, "layer_pressures", lambda n=13: nodes)
    coarse = opacity.build(root / "Opac", n_layers=13)
    chem = chemistry.read(root / "EOS" / "eos_1Xsolar_cond.dat")
    x, mid = chem.at(t, nodes), chem.at(t, 1e3)
    bulk = {"H2": mid["H2"][0], "He": mid["He"][0]}
    h = ph.scale_height(t, sum(mid[s][0] * MASS[s] for s in (*SPECIES, "H2", "He", "N2")), 9.8)
    alpha = ph.extinction(coarse, t, np.array([x[s] for s in SPECIES]), bulk, ph.rayleigh(coarse.wl, bulk, 0))
    p = np.geomspace(0.1, p0, 334)
    lo = np.searchsorted(nodes, p, side="right") - 1
    w = ((p - nodes[lo]) / (nodes[lo + 1] - nodes[lo]))[:, None]
    surface = np.arange(p.size) == p.size - 1
    got = ph.limb_radius(alpha[lo] * (1 - w) + alpha[lo + 1] * w, r0 + h * np.log(p0 / p), surface)
    diff = np.abs(got - want) / h
    assert np.median(diff) < 0.06 and np.quantile(diff, 0.99) < 0.2
    assert np.ptp(want) / h > 10  # over a range of more than ten scale heights


def test_noise_model_matches_real_jwst_errors():
    f = P.raw / "wasp39b_niriss.csv"
    if not f.exists():
        pytest.skip("run `limblight validate` first")
    lines = [ln for ln in f.read_text().splitlines() if ln and ln[0] != "#"][1:]
    d = np.array([[float(v) for v in ln.split(",")] for ln in lines])
    d = d[d[:, 4] == 1]
    ours = noise.depth_error(d[:, 0], 2 * d[:, 1], 5400, 10.663, 2.81, noise.SOSS) * 1e6
    ratio = d[:, 3] / ours
    assert 0.85 < np.median(ratio) < 1.15 and np.quantile(np.abs(np.log(ratio)), 0.9) < 0.35


@pytest.mark.skipif(not P.model.exists(), reason="no trained model")
def test_finds_water_on_wasp39b(op, wasp39):
    net = retrieval.load_net(P.model)
    obs = retrieval.with_model_error(net, op, retrieval.to_grid(validate.WASP39, *wasp39))
    q = retrieval.retrieve(net, obs)[0].quantiles((0.01, 0.5))
    assert q["log_H2O"][0] > -4  # present at 99%
    assert q["log_CH4"][1] < -6  # and methane is not


@pytest.mark.skipif(not (P.sims / "test.npz").exists() or not P.model.exists(), reason="no trained model")
def test_retrieval_is_calibrated():
    c = validate.calibration(*validate.ranks(retrieval.load_net(P.model), P.sims / "test.npz", draws=256))
    for name, v in c.items():
        assert 0.63 < v["coverage_68"] < 0.73, name
        assert 0.92 < v["coverage_95"] < 0.975, name
