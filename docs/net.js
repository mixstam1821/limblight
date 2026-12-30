// The retrieval network and the JWST noise model, in plain JavaScript.
// Mirrors src/limblight/retrieval.py and noise.py; tests/test_web.py compares the two.
const Limb = (() => {
  const f16 = (b64) => {
    const s = atob(b64), n = s.length / 2, out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const h = s.charCodeAt(2 * i) | (s.charCodeAt(2 * i + 1) << 8);
      const e = (h >> 10) & 31, m = h & 1023, sg = h & 32768 ? -1 : 1;
      out[i] = sg * (e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -24 * m);
    }
    return out;
  };
  const load = (json) => ({ ...json, t: Object.fromEntries(Object.entries(json.tensors).map(([k, v]) => [k, f16(v)])) });

  const linear = (net, name, x) => {
    const w = net.t[name + ".weight"], b = net.t[name + ".bias"], n = b.length, d = x.length, y = new Float32Array(n);
    for (let i = 0, k = 0; i < n; i++) {
      let s = b[i];
      for (let j = 0; j < d; j++) s += w[k++] * x[j];
      y[i] = s;
    }
    return y;
  };
  const silu = (x) => { for (let i = 0; i < x.length; i++) x[i] = x[i] / (1 + Math.exp(-x[i])); return x; };
  const norm = (net, name, x) => {
    const w = net.t[name + ".weight"], b = net.t[name + ".bias"], n = x.length;
    let m = 0, v = 0;
    for (const a of x) m += a / n;
    for (const a of x) v += (a - m) ** 2 / n;
    return x.map((a, i) => ((a - m) / Math.sqrt(v + 1e-5)) * w[i] + b[i]);
  };

  const inputs = (z, err, seen, ctx) => {
    let sw = 0, sz = 0;
    for (let i = 0; i < z.length; i++) if (seen[i]) { const w = 1 / err[i] ** 2; sw += w; sz += w * z[i]; }
    const mean = sz / sw;
    return Float32Array.from([
      ...Array.from(z, (v, i) => (seen[i] ? Math.asinh(v - mean) : 0)),
      ...Array.from(err, (e, i) => (seen[i] ? Math.log(e) / 2 : 0)), ...seen, ...ctx]);
  };

  const summary = (net, x) => {
    const { blocks } = net.config;
    let h = linear(net, "embed.0", x);
    for (let b = 1; b <= blocks; b++) {
      const r = linear(net, `embed.${b}.net.3`, silu(linear(net, `embed.${b}.net.1`, norm(net, `embed.${b}.net.0`, h))));
      h = h.map((v, i) => v + r[i]);
    }
    return silu(linear(net, `embed.${blocks + 2}`, norm(net, `embed.${blocks + 1}`, h)));
  };

  // Inverse rational-quadratic spline for one value; p points at its 3K+1 raw numbers
  const splineInv = (y, raw, p, K) => {
    const soft = (o) => {
      let m = -Infinity, s = 0;
      for (let i = 0; i < K; i++) m = Math.max(m, raw[p + o + i]);
      const e = new Float64Array(K);
      for (let i = 0; i < K; i++) s += e[i] = Math.exp(raw[p + o + i] - m);
      return e.map((v) => 1e-3 + (1 - 1e-3 * K) * (v / s));
    };
    const w = soft(0), h = soft(K), slope = (i) => 1e-3 + Math.log1p(Math.exp(raw[p + 2 * K + i] + 0.5413));
    y = Math.min(1 - 1e-6, Math.max(1e-6, y));
    let k = 0, x0 = 0, y0 = 0;
    while (k < K - 1 && y0 + h[k] <= y) { x0 += w[k]; y0 += h[k]; k++; }
    const d0 = slope(k), d1 = slope(k + 1), dl = h[k] / w[k], mix = d0 + d1 - 2 * dl, dy = y - y0;
    const a = h[k] * (dl - d0) + dy * mix, b = h[k] * d0 - dy * mix, c = -dl * dy;
    const t = (2 * c) / (-b - Math.sqrt(Math.max(0, b * b - 4 * a * c)));
    return x0 + Math.min(1, Math.max(0, t)) * w[k];
  };

  // base: optional n x DIM uniform numbers, for reproducible tests
  const sample = (net, x, n, base) => {
    const s = summary(net, x), D = net.names.length, K = net.knots, out = [];
    for (let q = 0; q < n; q++) {
      let u = Float64Array.from({ length: D }, (_, i) => (base ? base[q][i] : Math.random()));
      for (let l = net.config.layers - 1; l >= 0; l--) {
        const fixed = net.masks[l], inp = new Float32Array(D + s.length);
        for (let i = 0; i < D; i++) inp[i] = fixed[i] ? u[i] * 2 - 1 : 0;
        inp.set(s, D);
        const raw = linear(net, `couplings.${l}.4`, silu(linear(net, `couplings.${l}.2`, silu(linear(net, `couplings.${l}.0`, inp)))));
        u = u.map((v, i) => (fixed[i] ? v : splineInv(v, raw, i * (3 * K + 1), K)));
      }
      out.push(Array.from(u, (v, i) => net.low[i] + v * (net.high[i] - net.low[i])));
    }
    return out;
  };

  const quantiles = (samples, i, qs) => {
    const v = samples.map((s) => s[i]).sort((a, b) => a - b);
    return qs.map((q) => { const p = q * (v.length - 1), k = Math.floor(p); return v[k] + (p - k) * ((v[k + 1] ?? v[k]) - v[k]); });
  };

  const depthError = (wl, width, star, eff, transits) => {
    const planck = (w) => 1 / (w ** 5 * Math.expm1(14387.77 / (w * star.teff)));
    const flux = 3.129e-9 * 10 ** (-0.4 * star.j) * (planck(wl) / planck(1.235));
    const rate = (flux * wl * 1e-6) / (6.62607015e-34 * 2.99792458e8);
    if (Array.isArray(eff)) {
      let k = 0;
      while (k < eff.length - 2 && eff[k + 1][0] < wl) k++;
      const f = Math.min(1, Math.max(0, (wl - eff[k][0]) / (eff[k + 1][0] - eff[k][0])));
      eff = eff[k][1] + f * (eff[k + 1][1] - eff[k][1]);
    }
    const n = rate * 25.4 * eff * width * star.hours * 3600 * transits;
    return Math.hypot(Math.sqrt(2 / n), 15e-6);
  };
  return { load, inputs, sample, quantiles, depthError };
})();
if (typeof module !== "undefined") module.exports = Limb;
