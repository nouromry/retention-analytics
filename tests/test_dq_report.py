"""The report script on a small hand-written run_results.json and manifest.json."""
import json
from pathlib import Path

import pytest

from pipelines import dq_report as dq

HARD = {"severity": "ERROR", "warn_if": "!= 0", "error_if": "!= 0"}
SOFT = {"severity": "error", "warn_if": "> 0", "error_if": "> max(total_rows) * 3 / 100.0"}


def generic(name, model, kind, config=HARD, description="", **kwargs):
    return {
        "name": name,
        "description": description,
        "attached_node": f"model.ra.{model}",
        "depends_on": {"nodes": [f"model.ra.{model}"]},
        "test_metadata": {"name": kind, "kwargs": kwargs},
        "config": config,
        "relation_name": f'"warehouse"."test_failures"."{name}"',
    }


NODES = {
    "test.ra.unique_items.1": generic(
        "unique_items", "stg_order_items", "unique",
        column_name="order_id || '-' || order_item_id"),
    "test.ra.non_negative_price.2": generic(
        "non_negative_price", "stg_order_items", "non_negative", column_name="price"),
    "test.ra.link.3": generic(
        "link", "fct_orders", "relationships",
        column_name="purchase_date", to="ref('dim_date')", field="date_day"),
    "test.ra.no_category.4": generic(
        "no_category", "dim_products", "known_issue", SOFT,
        "Products without\n  a category.\n", condition="category = 'unknown'", error_above_pct=3),
    "test.ra.assert_totals": {
        "name": "assert_totals",
        "description": "The totals match.",
        "depends_on": {"nodes": ["model.ra.metrics_monthly", "model.ra.fct_orders"]},
        "config": HARD,
        "relation_name": '"warehouse"."test_failures"."assert_totals"',
    },
}


def write_target(target: Path, results: list[tuple]) -> Path:
    target.mkdir(exist_ok=True)
    (target / "manifest.json").write_text(json.dumps({"nodes": NODES}), encoding="utf-8")
    (target / "run_results.json").write_text(json.dumps({
        "metadata": {"generated_at": "2026-12-02T10:38:34.480510Z"},
        "results": [{"unique_id": u, "status": s, "failures": f} for u, s, f in results],
    }), encoding="utf-8")
    return target


@pytest.fixture
def mixed_run(tmp_path) -> Path:
    return write_target(tmp_path / "target", [
        ("model.ra.fct_orders", "success", None),
        ("test.ra.unique_items.1", "pass", 0),
        ("test.ra.non_negative_price.2", "fail", 12),
        ("test.ra.link.3", "skipped", None),
        ("test.ra.no_category.4", "warn", 1610),
        ("test.ra.assert_totals", "pass", 0),
    ])


def test_summary_counts_tests_but_not_models(mixed_run):
    run = dq.load_run(mixed_run)
    assert dq.summary_line(run) == "5 tests: 2 passed, 1 warnings, 1 failed, 1 skipped"
    assert not run.ok


def test_problems_come_first(mixed_run):
    run = dq.load_run(mixed_run)
    assert [t.status for t in run.tests] == ["fail", "skipped", "warn", "pass", "pass"]


def test_report_shows_model_status_rows_and_severity(tmp_path, mixed_run):
    out = tmp_path / "docs" / "data_quality.md"
    dq.write_report(mixed_run, out)
    text = out.read_text(encoding="utf-8")
    assert "**5 tests: 2 passed, 1 warnings, 1 failed, 1 skipped**" in text
    assert ("| stg_order_items | non_negative | `price` is never below 0 | ❌ fail | 12 "
            "| error |") in text
    assert ("| dim_products | known_issue | Products without a category. | ⚠️ warn | 1,610 "
            "| warn, error above 3% of rows |") in text
    assert "| fct_orders | relationships | `purchase_date` exists in dim_date.date_day |" in text
    assert "| metrics_monthly, fct_orders | singular | The totals match. | ✅ pass | 0 |" in text
    assert "`warehouse.test_failures.non_negative_price`" in text


def test_pipes_in_sql_do_not_break_the_table(mixed_run):
    text = dq.build_report(dq.load_run(mixed_run))
    assert r"`order_id \|\| '-' \|\| order_item_id` has no duplicates" in text


def test_warnings_alone_are_ok(tmp_path):
    run = dq.load_run(write_target(tmp_path / "t", [("test.ra.no_category.4", "warn", 5)]))
    assert run.ok


def test_a_model_that_cannot_be_built_is_not_ok(tmp_path):
    run = dq.load_run(write_target(tmp_path / "t", [
        ("model.ra.fct_orders", "error", None), ("test.ra.unique_items.1", "pass", 0)]))
    assert not run.ok
    assert dq.summary_line(run).endswith("1 models could not be built")


def test_missing_or_empty_run_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="run_results.json"):
        dq.load_run(tmp_path)
    with pytest.raises(ValueError, match="ran no tests"):
        dq.load_run(write_target(tmp_path / "t", [("model.ra.fct_orders", "success", None)]))
