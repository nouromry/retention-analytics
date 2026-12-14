"""What the assets need from outside: the paths, the dbt project and the warehouse lock."""

import os
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import dagster as dg
from dagster_dbt import DbtCliResource, DbtProject

from pipelines.config import CSV_DIR, DOCS_DIR, PROJECT_ROOT, WAREHOUSE_PATH

# DuckDB allows one writing process at a time. Every asset that uses the warehouse is in this
# pool, and .dagster_home/dagster.yaml limits pools to one step at a time, over all runs.
WAREHOUSE_POOL = "duckdb_warehouse"


class PipelinePaths(dg.ConfigurableResource):
    """Where the pipeline reads and writes.

    The defaults come from pipelines/config.py, so RA_WAREHOUSE, RA_CSV_DIR and RA_DATA_DIR work
    here too. Tests pass their own temporary paths.
    """

    warehouse: str = str(WAREHOUSE_PATH.resolve())
    csv_dir: str = str(CSV_DIR.resolve())
    docs_dir: str = str(DOCS_DIR)
    log_dir: str = str(PROJECT_ROOT / "logs")
    # Not dbt/target itself: Dagster reads manifest.json there while dbt would be rewriting it.
    dbt_target_dir: str = str(PROJECT_ROOT / "dbt" / "target" / "dagster")
    # fitted models and metrics.json (Phase 5b), not in git
    artifacts_dir: str = str(PROJECT_ROOT / "artifacts")
    # the dashboard's data (Phase 7), committed to git
    app_data_dir: str = str(PROJECT_ROOT / "app" / "data")
    # the semantic catalog of the AI analyst (Phase 8), committed to git
    ai_catalog_path: str = str(PROJECT_ROOT / "ai_analyst" / "catalog.json")


@contextmanager
def dbt_warehouse(warehouse: str) -> Iterator[None]:
    """Tell the dbt processes started in this block which warehouse to use.

    dagster-dbt starts dbt inside dbt/, where the relative default path of profiles.yml would
    point to a second, empty warehouse. So the path has to be given, and has to be absolute.
    """
    before = os.environ.get("RA_WAREHOUSE")
    os.environ["RA_WAREHOUSE"] = str(Path(warehouse).resolve())
    try:
        yield
    finally:
        if before is None:
            del os.environ["RA_WAREHOUSE"]
        else:
            os.environ["RA_WAREHOUSE"] = before


dbt_project = DbtProject(project_dir=PROJECT_ROOT / "dbt")

# `dagster dev` writes the manifest itself. Everything else (tests, CI, `dagster job execute`)
# needs a `dbt parse` first.
with dbt_warehouse(str(WAREHOUSE_PATH)):
    dbt_project.prepare_if_dev()

# The dbt of this Python environment, even when the environment is not activated.
DBT_EXECUTABLE = shutil.which("dbt", path=str(Path(sys.executable).parent)) or "dbt"

dbt_resource = DbtCliResource(project_dir=dbt_project, dbt_executable=DBT_EXECUTABLE)
