"""limblight command line."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from . import pipeline as steps
from .config import Paths

app = typer.Typer(help="Exoplanet atmospheres: catalogue, physics and fast retrievals.", no_args_is_help=True, pretty_exceptions_enable=False)


@app.command()
def refresh():
    """Download the latest catalogue and rebuild every table (about 10 minutes)."""
    p = Paths.default()
    typer.echo("Downloading the catalogue and opacity tables")
    steps.fetch(p)
    steps.ingest(p)
    steps.dbt(p, "build", "--quiet", "--select", "staging", "intermediate")
    m = steps.predict_masses(p)
    typer.echo(f"Mass model: {m['rms_dex']:.2f} dex error, 68% interval covers {m['coverage_68']:.0%}")
    steps.dbt(p, "build", "--quiet", "--select", "planets", "catalogue_health", "catalogue_issues")
    typer.echo(f"Simulated {steps.build_atlas(p)} planets")
    steps.dbt(p, "build", "--quiet", "--select", "targets")


@app.command()
def targets(limit: int = 20, planet_class: str = "", max_transits: float = 1000, min_radius: float = 0, max_teq: float = 1e9):
    """Best planets to observe with JWST."""
    if planet_class and planet_class not in ("rocky", "sub-Neptune", "Neptune-like", "giant"):
        raise typer.BadParameter("use rocky, sub-Neptune, Neptune-like or giant")
    where = f"and planet_class = '{planet_class}'" if planet_class else ""
    d = steps.query(Paths.default(), f"""
        select rank, planet_name, planet_class, round(t_eq_k)::int as t_eq, round(radius_rearth, 1) as radius, mass_source,
               easiest_molecule, transits_5sigma, jwst_mode
        from targets where transits_5sigma <= {float(max_transits)} and radius_rearth >= {float(min_radius)}
            and t_eq_k <= {float(max_teq)} {where}
        order by rank limit {int(limit)}
    """)
    typer.echo(f"{'rank':>5} {'planet':<22}{'class':<14}{'Teq':>5} {'R/Re':>5}  {'mass':<10}{'easiest':<8}{'transits':>8}  mode")
    for r in zip(*d.values()):
        typer.echo(f"{r[0]:>5} {r[1]:<22}{r[2]:<14}{r[3]:>5} {r[4]:>5}  {r[5]:<10}{r[6]:<8}{np.ceil(r[7] - 1e-6):>8.0f}  {r[8]}")


@app.command()
def train(sims: int = 100_000, epochs: int = 45):
    """Simulate spectra and train the retrieval network (about 30 minutes on two cores)."""
    p = Paths.default()
    steps.catalogue.fetch_exo_transmit(p.exo_transmit)
    steps.simulate_training(p, sims)
    typer.echo(json.dumps(steps.train_retrieval(p, epochs)))


@app.command()
def validate():
    """Test the network: calibration, exact physics, and the real WASP-39 b spectrum."""
    r = steps.validate_retrieval(Paths.default())
    typer.echo(json.dumps({k: r[k] for k in ("exact_physics", "wasp39b")}, indent=2))


@app.command()
def retrieve(
    spectrum: Annotated[Path, typer.Argument(help="CSV without header: wavelength (micron), transit depth, error")],
    t_eq: Annotated[float, typer.Option(help="Equilibrium temperature, K")],
    gravity: Annotated[float, typer.Option(help="m/s^2")],
    radius: Annotated[float, typer.Option(help="Planet radius, Jupiter radii")],
    star_radius: Annotated[float, typer.Option(help="Solar radii")],
    ppm: Annotated[bool, typer.Option(help="Depths are in parts per million")] = False,
    exact: Annotated[bool, typer.Option(help="Reweight with the full physics model (about 30 s)")] = False,
):
    """Read an atmosphere from a transmission spectrum."""
    from . import physics as ph
    from . import retrieval as r
    from .opacity import load
    from .simulate import Planet

    p = Paths.default()
    d = np.genfromtxt(spectrum, delimiter=",", comments="#")
    if d.ndim != 2 or d.shape[1] < 3:
        raise typer.BadParameter("expected three comma-separated columns")
    scale = 1e-6 if ppm else 1.0
    if not 1e-7 < np.nanmedian(d[:, 1]) * scale < 0.5:
        raise typer.BadParameter("depths look wrong; are they in ppm? then add --ppm")
    planet = Planet(t_eq, gravity, radius * ph.R_JUP, star_radius * ph.R_SUN)
    net, op = r.load_net(p.model), load(p.exo_transmit / "Opac", p.opacity_cache)
    obs = r.with_model_error(net, op, r.to_grid(planet, d[:, 0], d[:, 1] * scale, d[:, 2] * scale))
    post = r.refine(net, op, obs) if exact else r.retrieve(net, obs)[0]
    typer.echo(f"{'':<12}{'16%':>8}{'50%':>8}{'84%':>8}")
    for name, q in post.quantiles().items():
        typer.echo(f"{name:<12}" + "".join(f"{v:>8.2f}" for v in q))
    if exact:
        typer.echo(f"\nbest fit chi2/N {post.best_chi2 / post.n_data:.2f}, sampling efficiency {post.efficiency:.1%}")
        if post.efficiency < 0.02 or post.best_chi2 / post.n_data > 1.5:
            typer.echo("Warning: the model does not describe this spectrum well. Treat the numbers as a rough guide.")


@app.command()
def web():
    """Write the interactive explorer to data/web/index.html."""
    from .export_web import export

    typer.echo(export(Paths.default()))


if __name__ == "__main__":
    app()
