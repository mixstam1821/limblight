"""Neural posterior estimation: from a spectrum to temperature, composition and clouds.

A conditional normalising flow learns p(parameters | spectrum) from simulated planets.
Everything lives in the unit cube, where the prior is uniform: an untrained-looking,
flat answer is exactly what the network should say when the data hold no information.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .simulate import EDGES, HIGH, LOW, NAMES, WL, Planet

DIM = len(NAMES)
N_BINS = WL.size
KNOTS = 10
MIN_WIDTH, MIN_SLOPE = 1e-3, 1e-3
# Wavelength coverage seen in training, micron: whole instruments and arbitrary windows
COVERAGE = ((0.6, 5.35), (0.6, 2.82), (0.85, 2.82), (2.87, 5.17), (1.1, 1.7), (2.4, 4.05), (0.85, 5.17))


def rq_spline(x, raw, inverse=False):
    """Monotonic rational-quadratic spline on [0, 1] (Durkan et al. 2019).
    x: (..., d); raw: (..., d, 3 * KNOTS + 1). Returns y and log|dy/dx|."""
    w, h, s = raw.split([KNOTS, KNOTS, KNOTS + 1], -1)
    w = MIN_WIDTH + (1 - MIN_WIDTH * KNOTS) * w.softmax(-1)
    h = MIN_WIDTH + (1 - MIN_WIDTH * KNOTS) * h.softmax(-1)
    s = MIN_SLOPE + F.softplus(s + 0.5413)  # slope 1 at zero input: identity start
    cw, ch = (F.pad(v.cumsum(-1), (1, 0)).clamp(max=1.0) for v in (w, h))
    x = x.clamp(1e-6, 1 - 1e-6)
    k = (torch.searchsorted((ch if inverse else cw).contiguous(), x[..., None], right=True) - 1).clamp(0, KNOTS - 1)

    def at(v, i=k):
        return v.gather(-1, i)[..., 0]

    x0, y0, wk, hk, d0, d1 = at(cw), at(ch), at(w), at(h), at(s), at(s, k + 1)
    delta = hk / wk
    mix = d0 + d1 - 2 * delta
    if inverse:
        dy = x - y0
        a = hk * (delta - d0) + dy * mix
        b = hk * d0 - dy * mix
        c = -delta * dy
        t = (2 * c / (-b - (b * b - 4 * a * c).clamp(min=0).sqrt())).clamp(0, 1)
        out = x0 + t * wk
    else:
        t = ((x - x0) / wk).clamp(0, 1)
        out = y0 + hk * (delta * t * t + d0 * t * (1 - t)) / (delta + mix * t * (1 - t))
    num = delta**2 * (d1 * t * t + 2 * delta * t * (1 - t) + d0 * (1 - t) ** 2)
    logdet = num.log() - 2 * (delta + mix * t * (1 - t)).log()
    return out, -logdet if inverse else logdet


class Block(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(n), nn.Linear(n, n), nn.SiLU(), nn.Linear(n, n))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x + self.net(x)


class RetrievalNet(nn.Module):
    def __init__(self, width=320, blocks=3, summary=96, layers=8, hidden=128, seed=0):
        super().__init__()
        self.config = dict(width=width, blocks=blocks, summary=summary, layers=layers, hidden=hidden, seed=seed)
        self.embed = nn.Sequential(
            nn.Linear(3 * N_BINS + 3, width), *(Block(width) for _ in range(blocks)), nn.LayerNorm(width), nn.Linear(width, summary), nn.SiLU()
        )
        g = torch.Generator().manual_seed(seed)
        masks = []
        for i in range(layers):
            if i % 2 == 0:
                perm = torch.randperm(DIM, generator=g)
            m = torch.zeros(DIM, dtype=torch.bool)
            m[perm[: DIM // 2]] = True
            masks.append(m if i % 2 == 0 else ~m)
        self.register_buffer("masks", torch.stack(masks))
        self.couplings = nn.ModuleList(
            nn.Sequential(nn.Linear(DIM + summary, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                          nn.Linear(hidden, DIM * (3 * KNOTS + 1)))
            for _ in range(layers)
        )
        for c in self.couplings:
            nn.init.zeros_(c[-1].weight)
            nn.init.zeros_(c[-1].bias)

    def _layer(self, i, x, s, inverse):
        fixed = self.masks[i]
        raw = self.couplings[i](torch.cat([torch.where(fixed, x * 2 - 1, 0.0), s], -1))
        y, ld = rq_spline(x, raw.unflatten(-1, (DIM, 3 * KNOTS + 1)), inverse)
        return torch.where(fixed, x, y), torch.where(fixed, 0.0, ld).sum(-1)

    def log_prob(self, u, inputs):
        """log density of unit-cube parameters given network inputs."""
        s, total = self.embed(inputs), 0.0
        for i in range(len(self.couplings)):
            u, ld = self._layer(i, u, s, inverse=False)
            total = total + ld
        return total

    @torch.no_grad()
    def sample(self, inputs, n):
        """n samples and their log density for one spectrum."""
        s = self.embed(inputs[None]).expand(n, -1)
        u, logq = torch.rand(n, DIM), torch.zeros(n)
        for i in reversed(range(len(self.couplings))):
            u, ld = self._layer(i, u, s, inverse=True)
            logq = logq - ld
        return u, logq


def network_inputs(z, err, seen, ctx):
    """Spectrum with its weighted mean removed (the reference radius is unknown), error bars
    and a coverage mask. Works on batches of tensors."""
    w = seen / err**2
    mean = (w * z).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)
    flat = (z - mean) * seen
    # Saturate both very high and very low signal-to-noise gently
    return torch.cat([torch.asinh(flat), torch.where(seen > 0, err.log() / 2, 0.0), seen, ctx], -1)


def observe(z, rng: torch.Generator):
    """Turn perfect spectra into plausible observations: random instrument, precision and noise."""
    b = z.shape[0]
    wl = torch.as_tensor(WL, dtype=z.dtype)
    lo, hi = torch.as_tensor(COVERAGE, dtype=z.dtype)[torch.randint(len(COVERAGE), (b,), generator=rng)].unbind(-1)
    a = 0.6 + 3.5 * torch.rand(b, generator=rng)
    width = 0.5 + 4 * torch.rand(b, generator=rng)
    window = torch.rand(b, generator=rng) < 0.3
    lo, hi = torch.where(window, a, lo), torch.where(window, a + width, hi)
    seen = ((wl >= lo[:, None]) & (wl <= hi[:, None])).to(z.dtype)
    seen = seen * (torch.rand(z.shape, generator=rng) > 0.02)
    level = torch.exp(torch.log(torch.tensor(0.03)) + torch.rand(b, 1, generator=rng) * np.log(3 / 0.03))
    tilt = 0.6 * torch.randn(b, 1, generator=rng) * torch.log(wl / 1.8)
    ripple = 0.15 * torch.randn(z.shape, generator=rng)
    err = level * torch.exp(tilt + ripple)
    return z + err * torch.randn(z.shape, generator=rng), err, seen


def train(sims: Path, out: Path, epochs=40, batch=512, lr=1e-3, seed=0, log=print) -> dict:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    with np.load(sims) as f:
        u = torch.as_tensor((f["theta"] - LOW) / (HIGH - LOW), dtype=torch.float32)
        z, ctx = torch.as_tensor(f["z"]), torch.as_tensor(f["ctx"])
    # Keep numbers small in float32; the network removes the mean anyway
    z = z - z.mean(-1, keepdim=True)
    n_val = max(1000, len(z) // 25)
    val, tr = slice(0, n_val), slice(n_val, None)
    fixed = network_inputs(*observe(z[val], torch.Generator().manual_seed(123)), ctx[val])
    net = RetrievalNet()
    steps = epochs * ((len(z) - n_val) // batch)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.08)
    history, best = [], np.inf
    uz, zz, cz = u[tr], z[tr], ctx[tr]
    for epoch in range(epochs):
        net.train()
        order, total, k = torch.randperm(len(zz), generator=rng), 0.0, 0
        for i in range(0, len(zz) - batch + 1, batch):
            idx = order[i : i + batch]
            loss = -net.log_prob(uz[idx], network_inputs(*observe(zz[idx], rng), cz[idx])).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            total, k = total + loss.item(), k + 1
        net.eval()
        with torch.no_grad():
            v = -net.log_prob(u[val], fixed).mean().item()
        history.append({"epoch": epoch + 1, "train": total / k, "validation": v})
        log(f"epoch {epoch + 1:3d}  train {total / k:.3f}  validation {v:.3f}")
        if v < best:
            best = v
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": net.config, "state": net.state_dict(), "names": NAMES, "validation": v, "history": history}, out)
    return {"validation_nll": best, "epochs": epochs, "parameters": sum(p.numel() for p in net.parameters())}


def load_net(path: Path) -> RetrievalNet:
    d = torch.load(path, weights_only=True)
    if tuple(d["names"]) != NAMES:
        raise ValueError("this model was trained with different parameters")
    net = RetrievalNet(**d["config"])
    net.load_state_dict(d["state"])
    return net.eval()


# ---------- using it on a real spectrum ----------


@dataclass
class Observation:
    """A spectrum on the model's wavelength grid, in reference scale heights."""

    planet: Planet
    z: np.ndarray
    err: np.ndarray
    seen: np.ndarray

    def inputs(self) -> torch.Tensor:
        def t(a):
            return torch.as_tensor(np.asarray(a), dtype=torch.float32)

        return network_inputs(t(self.z), t(self.err), t(self.seen), t(self.planet.context()))


def to_grid(planet: Planet, wl_um, depth, depth_err) -> Observation:
    """Bin a published spectrum (transit depths as fractions) with inverse-variance weights."""
    wl_um, depth, depth_err = (np.asarray(a, float) for a in (wl_um, depth, depth_err))
    ok = np.isfinite(depth) & np.isfinite(depth_err) & (depth_err > 0) & (depth > 0)
    z, e = planet.depth_to_heights(depth[ok], depth_err[ok])
    k = np.digitize(wl_um[ok], EDGES) - 1
    inside = (k >= 0) & (k < N_BINS)
    k, w = k[inside], 1 / e[inside] ** 2
    weight = np.bincount(k, w, N_BINS)
    seen = weight > 0
    if seen.sum() < 8:
        raise ValueError("fewer than 8 usable points between 0.6 and 5.3 micron")
    total = np.bincount(k, w * z[inside], N_BINS)
    out, err = np.zeros(N_BINS), np.ones(N_BINS)
    out[seen], err[seen] = total[seen] / weight[seen], weight[seen] ** -0.5
    out[seen] -= np.average(out[seen], weights=weight[seen])
    return Observation(planet, out, err, seen.astype(float))


def table_error(op, planet: Planet, theta: np.ndarray, weight: np.ndarray, n=48) -> np.ndarray:
    """Error our opacity tables make in every bin, in reference scale heights.

    The tables hold cross sections at single wavelengths (R = 1000), so a bin averages a
    dozen samples of a forest of lines. Splitting them into odd and even halves shows how
    much that matters: often several times more than JWST's own error bar.
    """
    from . import physics as ph
    from .simulate import to_atmosphere

    pick = np.random.default_rng(0).choice(len(theta), n, p=weight)
    total, used = np.zeros(N_BINS), 0
    for t in theta[pick]:
        try:
            z = ph.effective_radius(op, to_atmosphere(t, planet.t_eq), planet.radius, planet.gravity) / planet.h_ref
        except ValueError:
            continue
        halves = [ph.rebin(op.wl[k::2], z[k::2], EDGES) for k in (0, 1)]
        total += ((halves[0] - halves[1]) / 2) ** 2
        used += 1
    rms = np.sqrt(total / max(used, 1))
    # One bin's two halves are a noisy estimate of its error; neighbours steady it
    kernel = np.ones(9) / 9
    return np.sqrt(np.convolve(np.pad(rms**2, 4, mode="edge"), kernel, mode="valid"))


def with_model_error(net, op, obs: Observation, passes=2) -> Observation:
    """Widen the error bars by what the physics model itself cannot resolve."""
    err = np.hypot(obs.err, 0.3)
    for i in range(passes):
        post, _ = retrieve(net, Observation(obs.planet, obs.z, err, obs.seen), 500, seed=i)
        err = np.hypot(obs.err, table_error(op, obs.planet, post.theta, post.weight))
    return Observation(obs.planet, obs.z, np.where(obs.seen > 0, err, 1.0), obs.seen)


@dataclass
class Posterior:
    theta: np.ndarray  # (n, DIM) in physical units
    weight: np.ndarray  # sums to one
    efficiency: float | None = None  # effective sample fraction after refinement
    best_chi2: float | None = None
    n_data: int = 0

    def quantiles(self, q=(0.16, 0.5, 0.84)) -> dict[str, list[float]]:
        out = {}
        for i, name in enumerate(NAMES):
            o = np.argsort(self.theta[:, i])
            c = np.cumsum(self.weight[o]) - 0.5 * self.weight[o]
            out[name] = [float(v) for v in np.interp(q, c, self.theta[o, i])]
        return out


def retrieve(net: RetrievalNet, obs: Observation, n=4000, seed=0) -> tuple[Posterior, np.ndarray]:
    """Instant answer from the network alone. Also returns log q for refinement."""
    torch.manual_seed(seed)
    u, logq = net.sample(obs.inputs(), n)
    return Posterior(LOW + u.double().numpy() * (HIGH - LOW), np.full(n, 1 / n), n_data=int(obs.seen.sum())), logq.numpy()


def chi2(op, obs: Observation, theta: np.ndarray, offset_sd: float = 50.0) -> float:
    """Exact model against data with the reference radius marginalised out."""
    from .simulate import spectrum

    try:
        model = spectrum(op, obs.planet, theta)
    except ValueError:
        return np.inf
    s = obs.seen > 0
    r, w = obs.z[s] - model[s], 1 / obs.err[s] ** 2
    r = r - np.average(r, weights=w)
    return float((w * r * r).sum())


def refine(net, op, obs: Observation, n=2000, seed=0) -> Posterior:
    """Correct the network with exact physics by importance sampling: every sample is run
    through the radiative transfer model and reweighted by its true likelihood. The
    efficiency says how good the network's answer was to begin with."""
    post, logq = retrieve(net, obs, n, seed)
    c = np.array([chi2(op, obs, t) for t in post.theta])
    logw = -0.5 * c - logq
    ok = np.isfinite(logw)
    w = np.zeros(n)
    w[ok] = np.exp(logw[ok] - logw[ok].max())
    w /= w.sum()
    return Posterior(post.theta, w, float(1 / (w**2).sum() / n), float(c.min()), int(obs.seen.sum()))
