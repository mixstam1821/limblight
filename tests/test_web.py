"""The browser runs its own copy of the network and noise model. They must agree with Python."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from limblight import export_web, noise, retrieval

WEB = Path(__file__).parents[1] / "web"


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_javascript_matches_python(tmp_path, monkeypatch):
    torch.manual_seed(3)
    net = retrieval.RetrievalNet(width=24, blocks=2, summary=8, layers=4, hidden=16).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.2 * torch.randn_like(p)).copy_(p.half().float())
    monkeypatch.setattr(retrieval, "load_net", lambda _: net)
    rng = np.random.default_rng(0)
    n = retrieval.N_BINS
    z, err, seen, ctx = rng.normal(size=n), rng.uniform(0.1, 1, n), (rng.random(n) > 0.3) * 1.0, rng.normal(size=3)
    base = torch.rand(6, retrieval.DIM)

    x = retrieval.network_inputs(*(torch.as_tensor(a, dtype=torch.float32) for a in (z, err, seen, ctx)))
    monkeypatch.setattr(torch, "rand", lambda *a: base)
    want = retrieval.LOW + net.sample(x, 6)[0].numpy() * (retrieval.HIGH - retrieval.LOW)
    wl = [0.9, 1.3, 2.2, 2.7]
    want_err = [float(noise.depth_error(w, 0.02, 4800, 9.5, 2.5, noise.SOSS, 3)) for w in wl]

    from limblight.config import Paths

    case = {"net": export_web.network(Paths(tmp_path)), "z": z.tolist(), "err": err.tolist(), "seen": seen.tolist(),
            "ctx": ctx.tolist(), "base": base.tolist(), "wl": wl, "soss": noise.SOSS}
    (tmp_path / "case.json").write_text(json.dumps(case))
    script = f"""
        const L = require({json.dumps(str(WEB / "net.js"))}), c = JSON.parse(require('fs').readFileSync({json.dumps(str(tmp_path / "case.json"))}));
        const s = L.sample(L.load(c.net), L.inputs(c.z, c.err, c.seen, c.ctx), 6, c.base);
        const e = c.wl.map(w => L.depthError(w, 0.02, {{teff: 4800, j: 9.5, hours: 2.5}}, c.soss, 3));
        console.log(JSON.stringify([s, e]));
    """
    got, got_err = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    assert np.allclose(got, want, atol=2e-3)
    assert np.allclose(got_err, want_err, rtol=1e-3)
