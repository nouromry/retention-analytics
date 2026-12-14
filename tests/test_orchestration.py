"""The Dagster project on the fake Olist files: what is defined, how it is connected, and real runs.

orchestration is imported inside the fixtures, because it needs dbt's manifest, which `dbt parse`
writes first.
"""
import os
from pathlib import Path
from types import SimpleNamespace

import dagster as dg
import duckdb
import pytest
import yaml

from pipelines.config import PROJECT_ROOT, RAW_TABLES, TABLES_BY_NAME
from tests.conftest import run_dbt, write_fixture_csvs

# They need hundreds of customers; test_models.py and test_decisions.py run them on synthetic data.
STATISTICAL = ("clv_model", "propensity_model", "targeting_report", "causal_effects", "lever_model",
               "experiment_design")
RAW_KEYS = {dg.AssetKey(["raw", t.name]) for t in RAW_TABLES}


@pytest.fixture(scope="module")
def orch(tmp_path_factory) -> SimpleNamespace:
    # in dbt/target, where DbtProject looks for the manifest
    parsed = run_dbt(
        "parse", warehouse=tmp_path_factory.mktemp("parse") / "warehouse.duckdb",
        workdir=PROJECT_ROOT / "dbt",
    )
    assert parsed.returncode == 0, f"dbt parse failed:\n{parsed.stdout}\n{parsed.stderr}"

    from orchestration import assets, resources, sensors
    from orchestration.assets.dbt import DbtBuildConfig
    from orchestration.definitions import defs

    return SimpleNamespace(
        defs=defs, graph=defs.resolve_asset_graph(), assets=assets, resources=resources,
        sensors=sensors, DbtBuildConfig=DbtBuildConfig,
    )


def temporary_paths(orch, tmp: Path):
    """Fixture CSVs, and every output in tmp."""
    return orch.resources.PipelinePaths(
        warehouse=str(tmp / "warehouse.duckdb"),
        csv_dir=str(write_fixture_csvs(tmp / "raw_csv")),
        docs_dir=str(tmp / "docs"),
        log_dir=str(tmp / "logs"),
        dbt_target_dir=str(tmp / "target"),
        artifacts_dir=str(tmp / "artifacts"),
        app_data_dir=str(tmp / "app_data"),
        ai_catalog_path=str(tmp / "catalog.json"),
    )


@pytest.fixture
def paths(orch, tmp_path):
    return temporary_paths(orch, tmp_path)


# ---------- definitions

def test_every_asset_is_defined(orch):
    groups: dict[str, set[str]] = {}
    for key in orch.graph.get_all_asset_keys():
        groups.setdefault(orch.graph.get(key).group_name, set()).add(key.to_user_string())

    models = PROJECT_ROOT / "dbt" / "models"
    for layer in ("staging", "intermediate", "marts"):
        assert groups.pop(layer) == {f"{layer}/{f.stem}" for f in (models / layer).glob("*.sql")}
    assert groups == {
        # the dbt models of dbt/models/ml (schema marts) and the Python models
        "models": {f"marts/{f.stem}" for f in (models / "ml").glob("*.sql")}
        | {"clv_model", "propensity_model", "targeting_report"},
        "decisions": {"causal_effects", "lever_model", "experiment_design"},
        "raw": {"raw_csv_files"} | {k.to_user_string() for k in RAW_KEYS},
        "reports": {"raw_profile_report", "data_quality_report"},
        "seeds": {f"seeds/{f.stem}" for f in (PROJECT_ROOT / "dbt" / "seeds").glob("*.csv")},
        "analysis": {"retention_analysis"},
        "app": {"app_export", "ai_catalog"},
    }


def test_every_asset_explains_itself(orch):
    for key in orch.graph.get_all_asset_keys():
        node = orch.graph.get(key)
        assert node.description and node.owners, key


def test_jobs_schedule_and_sensors(orch):
    defs = orch.defs
    full = defs.resolve_job_def("full_pipeline_job").asset_layer.executable_asset_keys
    assert full == orch.graph.get_all_asset_keys()
    transform = defs.resolve_job_def("transform_job").asset_layer.executable_asset_keys
    assert full - transform == RAW_KEYS | {
        dg.AssetKey("raw_csv_files"), dg.AssetKey("raw_profile_report"),
        dg.AssetKey("retention_analysis"), dg.AssetKey("clv_model"),
        dg.AssetKey("propensity_model"), dg.AssetKey("targeting_report"),
        *(dg.AssetKey(n) for n in ("causal_effects", "lever_model", "experiment_design")),
        dg.AssetKey("app_export"), dg.AssetKey("ai_catalog"),
    }

    schedule = defs.resolve_schedule_def("daily_full_pipeline")
    assert schedule.job_name == "full_pipeline_job"
    assert (schedule.cron_schedule, schedule.execution_timezone) == ("0 6 * * *", "Africa/Tunis")
    assert schedule.default_status == dg.DefaultScheduleStatus.STOPPED

    assert defs.resolve_sensor_def("csv_change_sensor").job_name == "full_pipeline_job"
    assert defs.resolve_sensor_def("log_run_failure")


def test_graph_is_connected(orch):
    parents = {k: orch.graph.get(k).parent_keys for k in orch.graph.get_all_asset_keys()}
    for t in RAW_TABLES:
        key = dg.AssetKey(["raw", t.name])
        assert parents[key] == {dg.AssetKey("raw_csv_files")}
        # the dbt source and the raw table are the same asset
        assert any(key in p for k, p in parents.items() if k.path[0] == "staging"), key
    marts = {k for k in parents if k.path[0] == "marts"}
    assert parents[dg.AssetKey("data_quality_report")] == marts
    assert parents[dg.AssetKey("raw_profile_report")] == RAW_KEYS


def test_every_dbt_test_is_an_asset_check(orch):
    checks = {c.name for c in orch.graph.asset_check_keys}
    # tests that read several models are lost without meta.dagster.ref, see dbt/tests/_tests.yml
    assert {f.stem for f in (PROJECT_ROOT / "dbt" / "tests").glob("*.sql")} <= checks
    assert "known_issue_orders_with_date_issue" in checks


def test_one_step_at_a_time_uses_the_warehouse(orch):
    a = orch.assets
    for asset in (a.raw_tables, a.dbt_models, a.raw_profile_report, a.data_quality_report,
                  a.retention_analysis, a.clv_model, a.propensity_model, a.targeting_report,
                  a.causal_effects, a.lever_model, a.experiment_design, a.app_export,
                  a.ai_catalog):
        assert asset.op.pool == orch.resources.WAREHOUSE_POOL
    settings = yaml.safe_load((PROJECT_ROOT / ".dagster_home" / "dagster.yaml").read_text("utf-8"))
    assert settings["concurrency"]["pools"]["default_limit"] == 1


# ---------- runs

@pytest.fixture(scope="module")
def two_runs(orch, tmp_path_factory) -> SimpleNamespace:
    """The full pipeline, then the raw part again on the same files and the same warehouse."""
    tmp = tmp_path_factory.mktemp("dagster")
    paths = temporary_paths(orch, tmp)
    env_before = os.environ.get("RA_WAREHOUSE")
    with dg.DagsterInstance.ephemeral() as instance:
        def run(**kwargs):
            return dg.materialize(
                orch.assets.ALL_ASSETS,
                resources={"paths": paths, "dbt": orch.resources.dbt_resource},
                instance=instance,
                **kwargs,
            )

        no_real_data = orch.DbtBuildConfig(exclude="tag:real_data")
        # The models need hundreds of customers; test_models.py runs them on synthetic data.
        everything_but_models = dg.AssetSelection.all() - dg.AssetSelection.assets(
            *STATISTICAL)
        results = [
            run(run_config=dg.RunConfig(ops={"dbt_models": no_real_data}),
                selection=everything_but_models),
            # this one only has to show that nothing is reloaded; dbt would take a minute
            run(selection=dg.AssetSelection.groups("raw")),
        ]
        logs = [[e.user_message for e in instance.all_logs(r.run_id)] for r in results]
        assert os.environ.get("RA_WAREHOUSE") == env_before
        yield SimpleNamespace(tmp=tmp, results=results, logs=logs)


def metadata(result, key: dg.AssetKey) -> dict:
    [event] = [e for e in result.get_asset_materialization_events() if e.asset_key == key]
    return {name: v.value for name, v in event.materialization.metadata.items()}


def test_full_pipeline_succeeds(orch, two_runs):
    first = two_runs.results[0]
    assert first.success
    done = {e.asset_key for e in first.get_asset_materialization_events()}
    assert done == orch.graph.get_all_asset_keys() - {dg.AssetKey(n) for n in STATISTICAL}

    checks = first.get_asset_check_evaluations()
    assert len(checks) > 100 and all(c.passed for c in checks)
    with duckdb.connect(str(two_runs.tmp / "warehouse.duckdb"), read_only=True) as con:
        assert con.execute("SELECT count(*) FROM marts.fct_orders").fetchone() == (5,)


def test_reports_are_written_with_metadata(two_runs):
    first = two_runs.results[0]
    dq = metadata(first, dg.AssetKey("data_quality_report"))
    assert dq["tests"] == dq["passes"] == len(first.get_asset_check_evaluations())
    assert (dq["warnings"], dq["errors"], dq["skipped"]) == (0, 0, 0)
    assert dq["preview"].startswith("# Data quality")
    assert (two_runs.tmp / "docs" / "data_quality.md").exists()

    profile = metadata(first, dg.AssetKey("raw_profile_report"))
    assert profile["order_level_repeat_rate_pct"] == 66.67
    assert profile["first_purchase"] == "2017-01-05 10:00:00"
    assert (two_runs.tmp / "docs" / "raw_profile.md").exists()


def test_app_export_writes_what_the_fixture_allows(two_runs):
    """Without the statistical assets, the files built from their results are skipped, not faked."""
    first = two_runs.results[0]
    m = metadata(first, dg.AssetKey("app_export"))
    written = {p.stem for p in (two_runs.tmp / "app_data").glob("*.parquet")}
    assert m["files"] == len(written) > 0
    assert {"kpis", "monthly_metrics", "cohort_retention", "km_curves", "rfm_segments",
            "data_quality_summary"} <= written
    assert not written & {"clv_summary", "causal_effects", "lever_baseline", "experiment_designs"}
    assert "clv" in m["skipped"] and "causal" in m["skipped"]
    warnings = [msg for msg in two_runs.logs[0] if "not written" in msg]
    assert warnings


def test_ai_catalog_describes_what_was_exported(two_runs):
    import json

    m = metadata(two_runs.results[0], dg.AssetKey("ai_catalog"))
    catalog = json.loads((two_runs.tmp / "catalog.json").read_text(encoding="utf-8"))
    hosted = {t["name"] for t in catalog["modes"]["hosted"]}
    assert hosted == {p.stem for p in (two_runs.tmp / "app_data").glob("*.parquet")}
    assert "marts.fct_orders" in {t["name"] for t in catalog["modes"]["local"]}
    assert m["tables"] == {"hosted": len(hosted), "local": len(catalog["modes"]["local"])}


def test_second_run_skips_unchanged_raw_tables(two_runs):
    first, second = two_runs.results
    assert second.success
    orders = dg.AssetKey(["raw", "orders"])
    assert metadata(first, orders)["reloaded"] is True
    for key in RAW_KEYS:
        assert metadata(second, key)["reloaded"] is False
    assert metadata(second, orders)["dagster/row_count"] == 5
    assert metadata(second, orders)["file_sha256"] == metadata(first, orders)["file_sha256"]

    skipped = [m for m in two_runs.logs[1] if "has not changed, reload skipped" in m]
    assert len(skipped) == len(RAW_TABLES)
    with duckdb.connect(str(two_runs.tmp / "warehouse.duckdb"), read_only=True) as con:
        n_loads = con.execute("SELECT count(*) FROM raw._load_log").fetchone()[0]
    assert n_loads == len(RAW_TABLES)


# ---------- sensors

def test_csv_sensor_asks_for_a_run_only_when_a_file_changes(orch, paths):
    from pipelines.load_raw import load_all

    sensor = orch.sensors.csv_change_sensor
    csv_dir, warehouse = Path(paths.csv_dir), Path(paths.warehouse)
    with dg.DagsterInstance.ephemeral() as instance:
        def check(cursor=None):
            # resources in the context, not as an argument: Dagster would then work on a copy of
            # the context and the new cursor would be lost
            context = dg.build_sensor_context(
                instance=instance, cursor=cursor, resources={"paths": paths}
            )
            return sensor(context), context.cursor

        load_all(csv_dir=csv_dir, warehouse=warehouse)
        result, cursor = check()
        assert isinstance(result, dg.SkipReason)

        sellers = TABLES_BY_NAME["sellers"].file
        with (csv_dir / sellers).open("a", encoding="utf-8") as f:
            f.write("s9,01037,sao paulo,SP\n")

        # while another process writes to the warehouse, the change must not be forgotten
        with pytest.MonkeyPatch.context() as mp:
            def locked(*args):
                raise duckdb.IOException("file is locked")
            mp.setattr(orch.sensors, "changed_files", locked)
            result, cursor_after = check(cursor)
            assert isinstance(result, dg.SkipReason) and cursor_after == cursor

        result, cursor = check(cursor)
        assert isinstance(result, dg.RunRequest) and result.tags["changed_files"] == sellers
        result, _ = check(cursor)  # asked once, not every minute
        assert isinstance(result, dg.SkipReason)

        (csv_dir / sellers).unlink()
        result, _ = check(cursor)
        assert isinstance(result, dg.SkipReason) and sellers in result.skip_message


def test_failure_sensor_writes_the_failed_step_and_its_cause(orch, paths):
    bad = Path(paths.csv_dir) / TABLES_BY_NAME["sellers"].file
    bad.write_text("seller_id,zip\ns1,13023\n", encoding="utf-8")

    with dg.DagsterInstance.ephemeral() as instance:
        result = dg.materialize(
            [orch.assets.raw_csv_files, orch.assets.raw_tables],
            resources={"paths": paths}, instance=instance, raise_on_error=False,
        )
        assert not result.success
        context = dg.build_run_status_sensor_context(
            sensor_name="log_run_failure",
            dagster_instance=instance,
            dagster_run=result.dagster_run,
            dagster_event=result.get_run_failure_event(),
        ).for_run_failure()
        orch.sensors.log_run_failure(context, paths=paths)

    [line] = (Path(paths.log_dir) / "pipeline_failures.log").read_text("utf-8").splitlines()
    assert f"run={result.run_id}" in line
    assert f"job={result.dagster_run.job_name}" in line
    assert "step=raw_tables" in line
    assert "SchemaMismatchError" in line and bad.name in line
