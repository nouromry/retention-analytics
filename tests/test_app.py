"""The Streamlit dashboard, run headless with streamlit.testing.v1.AppTest.

The Parquet files come from fixture data: the marts of the small dbt fixture warehouse, the saved
results of the models and decisions run on the synthetic warehouse (enough customers to fit them),
and the dbt test results of the fixture build.
"""
from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import duckdb
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from analysis import app_export, decisions_report, experiments, levers, models_report
from analysis.settings import settings
from pipelines.config import PROJECT_ROOT
from tests.synthetic import make_warehouse

APP = PROJECT_ROOT / "app"
PAGES = [APP / "Home.py", *sorted((APP / "pages").glob("*.py"))]
TIMEOUT = 60  # the first run of a page imports plotly and scipy
MISSING = "isn't available yet"  # start of the message in data_access.load_all


@pytest.fixture(scope="module")
def app_data(dbt_warehouse: Path, tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("app")
    synthetic = make_warehouse(tmp / "synthetic.duckdb")
    artifacts = tmp / "artifacts"
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(settings()["causal"], "bootstrap", 20)
        mp.setitem(settings()["causal"], "n_jobs", 1)
        with duckdb.connect(str(synthetic)) as con:
            models_report.run_all(con, artifacts, tmp / "docs")
            decisions_report.run_all(con, artifacts, tmp / "docs")
    out = tmp / "data"
    with duckdb.connect(str(dbt_warehouse), read_only=True) as con:
        result = app_export.export_all(con, out, artifacts, dbt_warehouse.parent / "target")
    assert not result["skipped"], result["skipped"]
    return out


@pytest.fixture
def use_data(monkeypatch):
    """Point the app at a data folder, with an empty cache."""
    def use(folder: Path) -> None:
        monkeypatch.setenv("RA_APP_DATA", str(folder))
        st.cache_data.clear()
    return use


def run(page: Path) -> AppTest:
    at = AppTest.from_file(str(page), default_timeout=TIMEOUT)
    return at.run()


def test_export_has_every_file_and_no_customer_rows(app_data):
    files = {p.stem for p in app_data.glob("*.parquet")}
    assert len(files) == 25
    for p in app_data.glob("*.parquet"):
        assert not set(pd.read_parquet(p).columns) & app_export.FORBIDDEN_COLUMNS, p.name


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_page_runs_without_exceptions(page, app_data, use_data):
    use_data(app_data)
    at = run(page)
    assert not at.exception, [e.message for e in at.exception]
    assert at.title
    assert not any(MISSING in i.value for i in at.info)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_page_explains_missing_data(page, tmp_path, use_data):
    use_data(tmp_path)  # an empty folder
    at = run(page)
    assert not at.exception, [e.message for e in at.exception]
    messages = " ".join(i.value for i in at.info)
    assert MISSING in messages and ".parquet" in messages


def test_whatif_with_every_slider_at_zero_is_the_baseline(app_data, use_data):
    use_data(app_data)
    at = run(APP / "pages" / "4_Growth_levers.py")
    for key in ("new_customers", "aov", "return_rate", "late"):
        at.slider(key=key).set_value(0)
    at.run()
    assert not at.exception
    row = pd.read_parquet(app_data / "lever_baseline.parquet").iloc[0]
    baseline = levers.Baseline(**{f.name: row[f.name] for f in fields(levers.Baseline)})
    assert at.session_state["whatif_revenue"] == pytest.approx(baseline.revenue)
    assert baseline.revenue == pytest.approx(row.total_revenue)


@pytest.mark.parametrize(("base", "mde", "alpha", "power"),
                         [(3.0, 30, 0.05, 0.8), (1.5, 50, 0.01, 0.9), (10.0, 10, 0.10, 0.8)])
def test_sample_size_calculator_matches_the_toolkit(base, mde, alpha, power, app_data, use_data):
    use_data(app_data)
    at = run(APP / "pages" / "5_Experiment_planner.py")
    at.number_input(key="base_rate").set_value(base)
    at.slider(key="mde").set_value(mde)
    at.selectbox(key="alpha").set_value(alpha)
    at.selectbox(key="power").set_value(power)
    at.run()
    assert not at.exception
    assert at.session_state["n_per_arm"] == experiments.n_per_arm(base / 100, mde / 100,
                                                                  alpha, power)
