"""Run the dbt project on the fake Olist files and check the marts.

The planted problems are described in conftest.py.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest

from pipelines.load_raw import load_all
from tests.conftest import ROWS, run_dbt, write_fixture_csvs


@pytest.fixture(scope="module")
def dbt_warehouse(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("dbt")
    warehouse = tmp / "warehouse.duckdb"
    load_all(csv_dir=write_fixture_csvs(tmp / "raw_csv"), warehouse=warehouse)

    # real_data tests have limits for the full Olist files, see _marts.yml
    result = run_dbt(
        "build", "--exclude", "tag:real_data", warehouse=warehouse, workdir=tmp
    )
    assert result.returncode == 0, f"dbt build failed:\n{result.stdout}\n{result.stderr}"
    return warehouse


@pytest.fixture(scope="module")
def q(dbt_warehouse):
    with duckdb.connect(str(dbt_warehouse), read_only=True) as con:
        yield lambda sql: con.execute(sql).fetchall()


def test_schemas_have_plain_names(q):
    schemas = {r[0] for r in q("SELECT DISTINCT table_schema FROM information_schema.tables")}
    assert schemas == {"raw", "staging", "intermediate", "marts", "test_failures"}


def test_fct_orders_has_one_row_per_order(q):
    rows = q("SELECT order_id FROM marts.fct_orders ORDER BY 1")
    assert rows == [(r[0],) for r in ROWS["orders"]]


def test_canceled_order_is_not_revenue(q):
    assert q("""SELECT is_revenue_order, order_number, is_first_order
                FROM marts.fct_orders WHERE order_id = 'o3'""") == [(False, None, None)]


def test_orders_are_numbered_per_person(q):
    assert q("""SELECT order_id, order_number, is_first_order FROM marts.fct_orders
                WHERE customer_unique_id = 'u1' ORDER BY order_id""") == [
        ("o1", 1, True), ("o2", 2, False)
    ]


def test_purchases_are_numbered_per_day(q):
    assert q("""SELECT order_id, purchase_number, is_first_purchase, days_since_previous_purchase
                FROM marts.fct_orders ORDER BY order_id""") == [
        ("o1", 1, True, None),
        ("o2", 2, False, 55),
        ("o3", None, None, None),
        ("o4", 1, True, None),
        ("o5", 1, True, None),
    ]


def test_split_checkout_is_one_purchase_but_two_orders(q):
    assert q("""SELECT order_id, order_number, is_first_order FROM marts.fct_orders
                WHERE customer_unique_id = 'u4' ORDER BY order_id""") == [
        ("o4", 1, True), ("o5", 2, False)
    ]
    assert q("""SELECT n_orders, n_purchases, is_repeat_customer FROM marts.dim_customers
                WHERE customer_unique_id = 'u4'""") == [(2, 1, False)]


def test_late_compares_calendar_days(q):
    # o4 arrives at 15:00 on the promised day, o5 two days later
    assert q("""SELECT order_id, days_late, is_late FROM marts.fct_orders
                WHERE order_id IN ('o4', 'o5') ORDER BY 1""") == [
        ("o4", 0.0, False), ("o5", 2.0, True)
    ]


def test_impossible_dates_give_no_delivery_metrics(q):
    assert q("""SELECT has_date_issue, days_to_deliver, days_late, is_late
                FROM marts.fct_orders WHERE order_id = 'o2'""") == [(True, None, None, None)]
    assert q("""SELECT has_date_issue, days_to_deliver, days_late, is_late
                FROM marts.fct_orders WHERE order_id = 'o1'""") == [(False, 5.21, -10.0, False)]


def test_order_value_is_prices_plus_freight(q):
    assert q("SELECT order_value FROM marts.fct_orders WHERE order_id = 'o1'") == [
        (Decimal("100.30"),)
    ]


def test_orders_sharing_a_review_id_both_keep_their_review(q):
    assert q("""SELECT order_id, review_score FROM marts.fct_orders
                WHERE review_score IS NOT NULL ORDER BY 1""") == [("o1", 5), ("o2", 2)]


def test_dim_customers_counts_people(q):
    assert q("""SELECT customer_unique_id, n_orders, n_purchases, is_repeat_customer, cohort_month
                FROM marts.dim_customers ORDER BY 1""") == [
        ("u1", 2, 2, True, date(2017, 1, 1)),
        ("u2", 0, 0, False, None),
        ("u4", 2, 1, False, date(2017, 5, 1)),
    ]


def test_zip_keeps_its_leading_zero(q):
    # lat proves that the join on the zip prefix works too
    assert q("""SELECT zip_code_prefix, round(lat, 2) FROM marts.dim_customers
                WHERE customer_unique_id = 'u1'""") == [("01037", -23.54)]


def test_untranslated_category_falls_back_to_portuguese(q):
    assert q("""SELECT product_id, category, has_translation
                FROM marts.dim_products ORDER BY 1""") == [
        ("p1", "health_beauty", True),
        ("p2", "categoria_sem_traducao", False),
    ]


def test_metrics_monthly_values(q):
    rows = q("""SELECT year_month, orders, new_customers, returning_customers,
                       all_orders, canceled_orders, repeat_order_share, repeat_purchase_share
                FROM marts.metrics_monthly
                WHERE year_month IN ('2017-01', '2017-03', '2017-04', '2017-05') ORDER BY 1""")
    assert rows == [
        ("2017-01", 1, 1, 0, 1, 0, 0.0, 0.0),
        ("2017-03", 1, 0, 1, 1, 0, 1.0, 1.0),
        ("2017-04", 0, 0, 0, 1, 1, None, None),
        # u4: two orders, one new customer, no repeat purchase
        ("2017-05", 2, 1, 0, 2, 0, 0.5, 0.0),
    ]


def test_metrics_monthly_has_every_month_of_dim_date(q):
    months = q("SELECT DISTINCT month_start FROM marts.dim_date ORDER BY 1")
    assert len(months) == 12  # all of 2017, also the months without orders
    assert q("SELECT month_start FROM marts.metrics_monthly ORDER BY 1") == months
