"""Dagster: the same steps as `limblight refresh`, as a graph of assets with a weekly schedule.

    dagster dev -m limblight.definitions
"""

import os
import sys
from pathlib import Path

import dagster as dg
from dagster_dbt import DagsterDbtTranslator, DbtCliResource, DbtProject, dbt_assets

from . import pipeline as steps
from .config import Paths

paths = Paths.default()
os.environ["LIMBLIGHT_DATA"] = str(paths.root)
project = DbtProject(project_dir=steps.DBT_DIR, profiles_dir=steps.DBT_DIR)
dbt_exe = str(Path(sys.executable).with_name("dbt"))
if not project.manifest_path.exists():
    DbtCliResource(project_dir=project, dbt_executable=dbt_exe).cli(["parse"], target_path=Path(project.project_dir) / "target").wait()


class Names(DagsterDbtTranslator):
    def get_asset_key(self, props):
        return dg.AssetKey(props["name"])


@dg.asset(group_name="bronze", retry_policy=dg.RetryPolicy(max_retries=3, delay=60))
def oec_planets() -> dg.MaterializeResult:
    """Open Exoplanet Catalogue, flattened."""
    import pyarrow.parquet as pq

    steps.fetch(paths)
    return dg.MaterializeResult(metadata={"planets": pq.read_metadata(steps.ingest(paths)).num_rows})


@dg.asset(group_name="ml", deps=["int_transiting"])
def mass_predictions() -> dg.MaterializeResult:
    """Masses from radius and starlight, with calibrated intervals."""
    return dg.MaterializeResult(metadata=steps.predict_masses(paths))


@dg.asset_check(asset=mass_predictions, blocking=True)
def mass_intervals_are_honest() -> dg.AssetCheckResult:
    import json

    m = json.loads((paths.gold / "mass_metrics.json").read_text())
    return dg.AssetCheckResult(passed=0.62 <= m["coverage_68"] <= 0.76, metadata=m)


@dg.asset(group_name="physics", deps=["planets"])
def atlas() -> dg.MaterializeResult:
    """Simulated JWST detectability of six molecules for every planet."""
    return dg.MaterializeResult(metadata={"planets": steps.build_atlas(paths)})


@dbt_assets(manifest=project.manifest_path, dagster_dbt_translator=Names())
def warehouse(context: dg.AssetExecutionContext, dbt: DbtCliResource):
    # A test that spans two layers waits until both exist
    yield from dbt.cli(["build", "--indirect-selection", "buildable"], context=context).stream()


refresh = dg.define_asset_job("refresh", selection=dg.AssetSelection.all())
defs = dg.Definitions(
    assets=[oec_planets, mass_predictions, atlas, warehouse],
    asset_checks=[mass_intervals_are_honest],
    jobs=[refresh],
    schedules=[dg.ScheduleDefinition(job=refresh, cron_schedule="17 4 * * 1", execution_timezone="UTC")],
    resources={"dbt": DbtCliResource(project_dir=project, dbt_executable=dbt_exe)},
)
