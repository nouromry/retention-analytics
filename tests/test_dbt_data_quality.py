"""Break the fake data on purpose and check that the dbt tests catch every problem.

Half of the problems are planted in the raw tables, as a bad file would bring them. The other half
go straight into the marts, as a bug in a model would, because correct models can't produce them.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from pipelines import dq_report
from pipelines.load_raw import load_all
from tests.conftest import run_dbt, write_fixture_csvs

BAD_RAW = """
    UPDATE raw.order_items SET price = '-59.90' WHERE order_id = 'o1' AND order_item_id = '1';
    UPDATE raw.order_items SET price = 'abc' WHERE order_id = 'o2';
    UPDATE raw.order_items SET product_id = 'p9' WHERE order_id = 'o5';
    UPDATE raw.orders SET order_status = 'lost' WHERE order_id = 'o4';
    UPDATE raw.order_payments SET payment_type = 'crypto' WHERE order_id = 'o1';
    UPDATE raw.customers SET customer_unique_id = ' ' WHERE customer_id = 'c3';
"""

BAD_MARTS = """
    UPDATE marts.metrics_monthly SET revenue = revenue + 1 WHERE year_month = '2017-01';
    UPDATE marts.dim_customers SET n_orders = 3, lat = 50 WHERE customer_unique_id = 'u1';
    UPDATE marts.dim_customers SET cohort_month = NULL WHERE customer_unique_id = 'u4';
    UPDATE marts.fct_order_items SET item_value = item_value + 1 WHERE order_id = 'o4';
    UPDATE marts.fct_orders SET has_date_issue = false WHERE order_id = 'o2';
    UPDATE marts.fct_orders SET purchase_number = 9, review_score = 7 WHERE order_id = 'o1';
    UPDATE marts.fct_orders SET customer_unique_id = 'ghost' WHERE order_id = 'o5';
    UPDATE marts.mart_cohort_retention SET cumulative_repeat_rate = 0
        WHERE cohort_month = '2017-01-01' AND months_since_first = 5;
    UPDATE marts.mart_cohort_retention SET cohort_size = 7
        WHERE cohort_month = '2017-01-01' AND months_since_first = 0;
    DELETE FROM marts.mart_customer_rfm WHERE customer_unique_id = 'u1';
    UPDATE marts.mart_first_purchase_features
        SET last_source_purchase_date = DATE '2017-03-01' WHERE customer_unique_id = 'u1';
"""


@pytest.fixture(scope="module")
def broken_warehouse(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("dbt_broken")
    warehouse = tmp / "warehouse.duckdb"
    load_all(csv_dir=write_fixture_csvs(tmp / "raw_csv"), warehouse=warehouse)
    with duckdb.connect(str(warehouse)) as con:
        con.execute(BAD_RAW)
    seeded = run_dbt("seed", warehouse=warehouse, workdir=tmp)
    assert seeded.returncode == 0, f"dbt seed failed:\n{seeded.stdout}\n{seeded.stderr}"
    built = run_dbt("run", warehouse=warehouse, workdir=tmp)
    assert built.returncode == 0, f"dbt run failed:\n{built.stdout}\n{built.stderr}"
    with duckdb.connect(str(warehouse)) as con:
        con.execute(BAD_MARTS)
    tested = run_dbt("test", warehouse=warehouse, workdir=tmp)
    assert tested.returncode == 1, f"dbt test should fail:\n{tested.stdout}\n{tested.stderr}"
    return warehouse


@pytest.fixture(scope="module")
def failed(broken_warehouse) -> list[dq_report.TestResult]:
    run = dq_report.load_run(broken_warehouse.parent / "target")
    # failures is None when the SQL of a test is wrong: that must not count as "caught"
    assert all(t.failures is not None for t in run.tests)
    return [t for t in run.tests if t.status == "fail"]


@pytest.mark.parametrize(("kind", "model"), [
    ("non_negative", "stg_order_items"),        # negative price
    ("not_null", "stg_order_items"),            # unreadable price
    ("relationships", "fct_order_items"),       # unknown product
    ("accepted_values", "stg_orders"),          # unknown status
    ("accepted_values", "stg_order_payments"),  # unknown payment type
    ("not_empty_string", "stg_customers"),      # blank id
    ("value_between", "dim_customers"),         # latitude 50
    ("value_between", "fct_orders"),            # review score 7
    ("row_count_between", "fct_orders"),        # 5 orders instead of about 100,000
    ("known_issue", "dim_sellers"),             # 1 of 2 sellers without coordinates: over the limit
])
def test_generic_rule_catches_the_problem(failed, kind, model):
    assert (kind, model) in {(t.kind, t.model) for t in failed}


def test_every_business_rule_catches_its_problem(failed):
    files = (Path(__file__).parents[1] / "dbt" / "tests").glob("*.sql")
    assert {t.name for t in failed if t.kind == "singular"} == {f.stem for f in files}


def test_failing_rows_are_saved(broken_warehouse):
    with duckdb.connect(str(broken_warehouse), read_only=True) as con:
        rows = con.execute(
            "SELECT order_id, price FROM test_failures.non_negative_stg_order_items_price"
        ).fetchall()
    assert [(o, float(p)) for o, p in rows] == [("o1", -59.90)]
