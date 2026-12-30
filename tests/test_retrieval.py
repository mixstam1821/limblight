import numpy as np
import pytest
import torch

from limblight import retrieval as r
from limblight.simulate import EDGES, WL, Planet

PLANET = Planet(1100, 4.3, 9e7, 6.3e8)


def test_spline_inverts_and_has_the_right_jacobian():
    torch.manual_seed(0)
    x = 0.01 + 0.98 * torch.rand(200, 4, dtype=torch.float64)
    raw = 2 * torch.randn(200, 4, 3 * r.KNOTS + 1, dtype=torch.float64)
    y, ld = r.rq_spline(x, raw)
    back, ld_inv = r.rq_spline(y, raw, inverse=True)
    assert torch.allclose(back, x, atol=1e-8) and torch.allclose(ld, -ld_inv, atol=1e-6)
    h = 1e-6
    slope = (r.rq_spline(x + h, raw)[0] - r.rq_spline(x - h, raw)[0]) / (2 * h)
    assert torch.allclose(slope.log(), ld, atol=1e-2)


def test_untrained_network_returns_the_prior():
    net = r.RetrievalNet().eval()
    u, logq = net.sample(torch.zeros(3 * r.N_BINS + 3), 4000)
    assert torch.allclose(logq, torch.zeros(4000), atol=2e-2)
    assert torch.allclose(u.mean(0), torch.full((r.DIM,), 0.5), atol=0.04)


def test_sample_and_density_agree():
    torch.manual_seed(1)
    net = r.RetrievalNet(width=32, blocks=1, summary=8, layers=4, hidden=16)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.15 * torch.randn_like(p))
    x = torch.randn(3 * r.N_BINS + 3)
    u, logq = net.sample(x, 300)
    with torch.no_grad():
        assert torch.allclose(net.log_prob(u, x.expand(300, -1)), logq, atol=2e-2)


def test_gridding_uses_inverse_variance_weights():
    wl = np.repeat(WL, 2)
    depth = np.tile([0.0200, 0.0210], WL.size)
    err = np.tile([1e-5, 1e-3], WL.size)
    o = r.to_grid(PLANET, wl, depth, err)
    assert o.seen.all() and np.abs(o.z).max() < 0.05  # every bin follows its precise point
    assert np.isclose(np.average(o.z, weights=o.err**-2), 0, atol=1e-9)


def test_gridding_ignores_bad_points_and_needs_enough_good_ones():
    d = np.full(WL.size, 0.02)
    d[:20] = np.nan
    assert r.to_grid(PLANET, WL, d, np.full(WL.size, 1e-4)).seen[:20].sum() == 0
    with pytest.raises(ValueError, match="fewer than 8"):
        r.to_grid(PLANET, EDGES[:5], np.full(5, 0.02), np.full(5, 1e-4))


def test_offset_does_not_change_the_answer():
    d = 0.02 + 1e-4 * np.sin(WL * 5)
    a, b = (r.to_grid(PLANET, WL, x, np.full(WL.size, 1e-4)) for x in (d, d + 1e-5))
    assert np.allclose(a.z, b.z, atol=5e-3)
