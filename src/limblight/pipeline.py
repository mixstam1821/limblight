"""The steps of the pipeline as plain functions. The CLI and Dagster both call these."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import atlas, catalogue, massmodel, retrieval, simulate, validate
from .config import Paths

DBT_DIR = Path(os.environ.get("LIMBLIGHT_DBT", Path(__file__).resolve().parents[2] / "dbt"))


def fetch(p: Paths) -> None:
    catalogue.download(catalogue.OEC_URL, p.catalogue_xml)
    catalogue.fetch_exo_transmit(p.exo_transmit)


def ingest(p: Paths) -> Path:
    return catalogue.ingest(p.catalogue_xml, p.bronze)


def dbt(p: Paths, *args: str) -> None:
    env = os.environ | {"LIMBLIGHT_DATA": str(p.root), "DBT_TARGET_PATH": str(p.root / "dbt_target")}
    exe = Path(sys.executable).with_name("dbt")
    subprocess.run([str(exe), *args, "--project-dir", str(DBT_DIR), "--profiles-dir", str(DBT_DIR), "--indirect-selection", "buildable"], check=True, env=env)


def query(p: Paths, sql: str) -> dict[str, np.ndarray]:
    with duckdb.connect(str(p.warehouse), read_only=True) as con:
        return con.sql(sql).fetchnumpy()


def write_parquet(table: pa.Table, to: Path) -> None:
    to.parent.mkdir(parents=True, exist_ok=True)
    tmp = to.with_suffix(".tmp")
    pq.write_table(table, tmp)
    tmp.rename(to)


def predict_masses(p: Paths) -> dict:
    d = query(p, """
        select planet_name, system_name, radius_rearth, insolation_earth, star_mass_used, period_days,
               measured_mass_mearth as mass
        from int_transiting order by planet_name
    """)
    x = massmodel.features(d["radius_rearth"], d["insolation_earth"], d["star_mass_used"], d["period_days"])
    mass = np.ma.filled(np.ma.asarray(d["mass"], float), np.nan)
    known = mass > 0
    y, groups = np.log10(mass[known]), d["system_name"][known]
    metrics = massmodel.cross_validate(x[known], y, groups)
    q = 10 ** massmodel.fit(x[known], y, groups).predict(x)
    write_parquet(
        pa.table({"planet_name": d["planet_name"], "mass_p16": q[:, 0], "mass_p50": q[:, 1], "mass_p84": q[:, 2]}),
        p.gold / "mass_predictions.parquet",
    )
    (p.gold / "mass_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def build_atlas(p: Paths) -> int:
    d = query(p, """
        select planet_name as name, t_eq_k as t_eq, mass_mearth as mass, radius_rearth as radius, gravity_ms2 as gravity,
               star_radius_rsun as r_star, star_teff_k as teff, mag_j_used as mag_j, duration_hours as duration
        from planets where mag_j_used is not null order by planet_name
    """)
    planets = [dict(zip(d, row)) for row in zip(*(v.tolist() for v in d.values()))]
    table, names, spectra = atlas.build(planets, p.exo_transmit, p.opacity_cache)
    write_parquet(table, p.gold / "atlas.parquet")
    np.savez(p.gold / "spectra.npz", name=np.array(names), depth=spectra)
    return len(names)


def simulate_test(p: Paths) -> None:
    simulate.generate(p.exo_transmit / "Opac", p.opacity_cache, p.sims / "test.npz", 2000, seed=99)


def simulate_training(p: Paths, n: int = 100_000) -> None:
    simulate.generate(p.exo_transmit / "Opac", p.opacity_cache, p.sims / "train.npz", n, seed=1)
    simulate_test(p)


def train_retrieval(p: Paths, epochs: int = 45) -> dict:
    return retrieval.train(p.sims / "train.npz", p.root / "model" / "retrieval.pt", epochs=epochs)


def validate_retrieval(p: Paths, exact_cases: int = 24) -> dict:
    """Calibration on unseen planets, agreement with exact physics, and real JWST data."""
    from .opacity import load

    if not (p.sims / "test.npz").exists():
        simulate_test(p)
    net, op = retrieval.load_net(p.model), load(p.exo_transmit / "Opac", p.opacity_cache)
    report = {"calibration": validate.calibration(*validate.ranks(net, p.sims / "test.npz"))}

    # Same observation answered by the network and by reweighting with exact physics
    rng, eff, shift = np.random.default_rng(5), [], []
    while len(eff) < exact_cases:
        planet = simulate.draw_planet(rng)
        planet = simulate.Planet(planet.t_eq, planet.gravity, planet.radius, r_star=planet.radius * 8)
        theta = rng.uniform(simulate.LOW, simulate.HIGH)
        err_z = np.exp(rng.uniform(np.log(0.05), np.log(0.6)))
        err_depth = np.full(simulate.WL.size, 2 * err_z * planet.radius * planet.h_ref / planet.r_star**2)
        try:
            obs = validate.synthetic(net, op, planet, theta, err_depth, np.ones(simulate.WL.size), seed=len(eff))
        except ValueError:
            continue
        exact, (fast, _) = retrieval.refine(net, op, obs, 1500), retrieval.retrieve(net, obs, 1500)
        eff.append(exact.efficiency)
        if exact.efficiency * 1500 > 60:
            a, b = exact.quantiles(), fast.quantiles()
            shift += [abs(a[k][1] - b[k][1]) / max((a[k][2] - a[k][0]) / 2, 1e-3) for k in a]
    report["exact_physics"] = {
        "cases": exact_cases, "median_efficiency": float(np.median(eff)),
        "cases_with_over_4_percent_efficiency": int(np.sum(np.array(eff) > 0.04)),
        "median_shift_in_sigma": float(np.median(shift)) if shift else None,
    }

    csv = catalogue.download(validate.WASP39_URL, p.raw / "wasp39b_niriss.csv")
    obs = retrieval.to_grid(validate.WASP39, *validate.read_wasp39(csv))
    wide = retrieval.with_model_error(net, op, obs)
    exact, (fast, _) = retrieval.refine(net, op, wide, 3000), retrieval.retrieve(net, wide)
    seen = obs.seen > 0
    report["wasp39b"] = {
        "points": exact.n_data, "chi2_per_point": exact.best_chi2 / exact.n_data, "efficiency": exact.efficiency,
        "median_data_error_heights": float(np.median(obs.err[seen])),
        "median_total_error_heights": float(np.median(wide.err[seen])),
        "network": fast.quantiles(), "exact": exact.quantiles(),
    }
    p.gold.mkdir(parents=True, exist_ok=True)
    (p.gold / "retrieval_report.json").write_text(json.dumps(report, indent=2))
    return report
