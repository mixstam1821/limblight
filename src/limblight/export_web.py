"""Data files for the browser explorer in web/. The page itself is static."""

from __future__ import annotations

import base64
import json
import shutil
from pathlib import Path

import numpy as np

from . import noise, pipeline, retrieval, validate
from .config import Paths
from .opacity import load
from .simulate import EDGES, HIGH, LOW, NAMES, WL

WEB = Path(__file__).resolve().parents[2] / "web"


def b64(a: np.ndarray) -> str:
    return base64.b64encode(a.tobytes()).decode()


def network(p: Paths) -> dict:
    net = retrieval.load_net(p.model)
    tensors = {k: b64(v.numpy().astype("<f2")) for k, v in net.state_dict().items() if k != "masks"}
    return {"config": net.config, "knots": retrieval.KNOTS, "names": NAMES, "low": LOW.tolist(), "high": HIGH.tolist(),
            "masks": net.masks.int().tolist(), "tensors": tensors}


def planets(p: Paths) -> list[dict]:
    with np.load(p.gold / "spectra.npz") as f:
        depth = dict(zip(f["name"].tolist(), f["depth"]))
    d = pipeline.query(p, """
        select p.planet_name as name, array_to_string(p.aliases[1:4], ', ') as aka, p.planet_class as class,
               round(p.t_eq_k) as t_eq, round(p.radius_rearth, 2) as r, round(p.mass_mearth, 2) as m, p.mass_source as mass_source,
               round(p.gravity_ms2, 3) as g, round(p.star_radius_rsun, 4) as rs, round(p.star_teff_k) as teff,
               round(p.mag_j_used, 2) as j, round(p.duration_hours, 3) as hours, round(p.distance_pc) as pc,
               round(p.retention_vs_mars, 2) as keep, t.rank, t.easiest_molecule as best,
               round(t.transits_5sigma, 2) as n5, round(t.snr_one_pass, 1) as snr, coalesce(t.caution, '') as caution
        from planets p left join targets t using (planet_name) where p.mag_j_used is not null
    """)
    a = pipeline.query(p, f"""
        select planet_name, molecule, round(log_x, 2) as x, round(transits_5sigma, 1) as n, mode, metallicity
        from '{p.gold / "atlas.parquet"}'
    """)

    def clean(v):
        if v is np.ma.masked or v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        return v.item() if isinstance(v, np.generic) else v

    gases: dict[str, dict] = {}
    for row in zip(*a.values()):
        name, mol, x, n, mode, met = map(clean, row)
        g = gases.setdefault(name, {"mode": mode, "met": met, "gas": {}})
        if x is not None:
            g["gas"][mol] = [x, n]
    out = []
    for row in zip(*d.values()):
        rec = {k: clean(v) for k, v in zip(d, row)}
        if rec["name"] not in depth:
            continue
        s = depth[rec["name"]].astype(float)
        lo, span = s.min(), max(np.ptp(s), 1e-12)
        rec |= gases[rec["name"]] | {"lo": float(f"{lo:.7g}"), "span": float(f"{span:.6g}"),
                                     "s": b64(np.round((s - lo) / span * 65535).astype("<u2"))}
        out.append(rec)
    return sorted(out, key=lambda r: (r["rank"] is None, r["rank"] or 0, r["name"]))


def real_spectrum(p: Paths) -> dict:
    op = load(p.exo_transmit / "Opac", p.opacity_cache)
    obs = retrieval.to_grid(validate.WASP39, *validate.read_wasp39(p.raw / "wasp39b_niriss.csv"))
    wide = retrieval.with_model_error(retrieval.load_net(p.model), op, obs)

    def r(a):
        return [round(float(v), 4) for v in a]

    pl = obs.planet
    return {"z": r(obs.z), "err": r(obs.err), "total": r(wide.err), "seen": obs.seen.astype(int).tolist(),
            "ctx": r(pl.context()), "hRef": pl.h_ref, "rStar": pl.r_star, "k0": 0.1457}


def export(p: Paths) -> Path:
    p.web.mkdir(parents=True, exist_ok=True)
    for f in WEB.iterdir():
        shutil.copy(f, p.web / f.name)
    report = json.loads((p.gold / "retrieval_report.json").read_text())
    health = {k: v[0].item() for k, v in pipeline.query(p, "select * exclude (ingested_at) from catalogue_health").items()}
    health["ingested"] = str(pipeline.query(p, "select max(ingested_at)::date::varchar as d from stg_planets")["d"][0])
    extra = {
        "wl": np.round(WL, 5).tolist(), "width": np.round(np.diff(EDGES), 6).tolist(),
        "modes": {m.name: {"segments": m.segments, "visits": m.visits} for m in noise.MODES},
        "wasp39": real_spectrum(p), "report": report, "health": health,
        "mass": json.loads((p.gold / "mass_metrics.json").read_text()),
    }
    for name, data in (("planets", planets(p)), ("model", network(p)), ("extra", extra)):
        (p.web / f"{name}.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    return p.web / "index.html"
