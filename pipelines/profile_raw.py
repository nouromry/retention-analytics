"""Profile the raw layer and write docs/raw_profile.md.

    python -m pipelines.profile_raw

This is exploration, not cleaning: it measures what is wrong or surprising in the raw
data so the dbt staging models (Phase 2) and tests (Phase 3) can deal with it.
"""
from __future__ import annotations

import numbers
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

from pipelines.config import DOCS_DIR, RAW_SCHEMA, RAW_TABLES, WAREHOUSE_PATH, RawTable

TS_FMT = "%Y-%m-%d %H:%M:%S"

# (name, what it means, SQL returning the number of offending rows)
INTEGRITY_CHECKS: list[tuple[str, str, str]] = [
    (
        "orders_unknown_customer",
        "Orders whose customer_id is not in customers",
        """SELECT count(*) FROM raw.orders o
           LEFT JOIN raw.customers c USING (customer_id) WHERE c.customer_id IS NULL""",
    ),
    (
        "orders_without_items",
        "Orders with no line in order_items",
        """SELECT count(*) FROM raw.orders o
           WHERE NOT EXISTS (SELECT 1 FROM raw.order_items i WHERE i.order_id = o.order_id)""",
    ),
    (
        "orders_without_payment",
        "Orders with no line in order_payments",
        """SELECT count(*) FROM raw.orders o
           WHERE NOT EXISTS (SELECT 1 FROM raw.order_payments p WHERE p.order_id = o.order_id)""",
    ),
    (
        "items_unknown_order",
        "Order items whose order_id is not in orders",
        """SELECT count(*) FROM raw.order_items i
           LEFT JOIN raw.orders o USING (order_id) WHERE o.order_id IS NULL""",
    ),
    (
        "items_unknown_product",
        "Order items whose product_id is not in products",
        """SELECT count(*) FROM raw.order_items i
           LEFT JOIN raw.products p USING (product_id) WHERE p.product_id IS NULL""",
    ),
    (
        "items_unknown_seller",
        "Order items whose seller_id is not in sellers",
        """SELECT count(*) FROM raw.order_items i
           LEFT JOIN raw.sellers s USING (seller_id) WHERE s.seller_id IS NULL""",
    ),
    (
        "reviews_unknown_order",
        "Reviews whose order_id is not in orders",
        """SELECT count(*) FROM raw.order_reviews r
           LEFT JOIN raw.orders o USING (order_id) WHERE o.order_id IS NULL""",
    ),
    (
        "products_untranslated_category",
        "Products whose category has no English translation (category not null)",
        """SELECT count(*) FROM raw.products p
           LEFT JOIN raw.category_translation t USING (product_category_name)
           WHERE p.product_category_name IS NOT NULL AND t.product_category_name IS NULL""",
    ),
    (
        "orders_bad_purchase_ts",
        "Orders whose purchase timestamp is missing or can't be parsed",
        f"""SELECT count(*) FROM raw.orders
            WHERE try_strptime(order_purchase_timestamp, '{TS_FMT}') IS NULL""",
    ),
    (
        "delivered_before_purchase",
        "Orders delivered to the customer before they were purchased",
        f"""SELECT count(*) FROM raw.orders
            WHERE try_strptime(order_delivered_customer_date, '{TS_FMT}')
                < try_strptime(order_purchase_timestamp, '{TS_FMT}')""",
    ),
    (
        "delivered_status_no_date",
        "Orders with status 'delivered' but no customer delivery date",
        """SELECT count(*) FROM raw.orders
           WHERE order_status = 'delivered' AND order_delivered_customer_date IS NULL""",
    ),
    (
        "items_non_positive_price",
        "Order items with price <= 0 or unparseable",
        """SELECT count(*) FROM raw.order_items
           WHERE coalesce(try_cast(price AS DOUBLE), 0) <= 0""",
    ),
    (
        "payments_bad_value",
        "Payments with a negative or unparseable value",
        """SELECT count(*) FROM raw.order_payments
           WHERE try_cast(payment_value AS DOUBLE) IS NULL
              OR try_cast(payment_value AS DOUBLE) < 0""",
    ),
    (
        "reviews_score_out_of_range",
        "Reviews with a score outside 1-5",
        """SELECT count(*) FROM raw.order_reviews
           WHERE try_cast(review_score AS INTEGER) NOT BETWEEN 1 AND 5
              OR try_cast(review_score AS INTEGER) IS NULL""",
    ),
]


def connect(warehouse: Path | str = WAREHOUSE_PATH) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(warehouse), read_only=True)


def table_overview(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    rows = []
    for t in RAW_TABLES:
        n = con.execute(f"SELECT count(*) FROM {RAW_SCHEMA}.{t.name}").fetchone()[0]
        rows.append({"table": t.name, "rows": n, "columns": len(t.columns), "source_file": t.file})
    return pd.DataFrame(rows)


def column_profile(con: duckdb.DuckDBPyConnection, table: RawTable) -> pd.DataFrame:
    total = con.execute(f"SELECT count(*) FROM {RAW_SCHEMA}.{table.name}").fetchone()[0]
    rows = []
    for c in table.columns:
        nulls, distinct, min_len, max_len = con.execute(
            f"""SELECT count(*) FILTER (WHERE "{c}" IS NULL OR trim("{c}") = ''),
                       count(DISTINCT "{c}"),
                       min(length("{c}")), max(length("{c}"))
                FROM {RAW_SCHEMA}.{table.name}"""
        ).fetchone()
        rows.append({
            "column": c,
            "nulls": nulls,
            "null_pct": round(100 * nulls / total, 2) if total else 0.0,
            "distinct": distinct,
            "min_len": min_len,
            "max_len": max_len,
        })
    return pd.DataFrame(rows)


def key_duplicates(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    rows = []
    for t in RAW_TABLES:
        if not t.key:
            continue
        key_sql = ", ".join(f'"{k}"' for k in t.key)
        dup_keys, dup_rows = con.execute(
            f"""SELECT count(*), coalesce(sum(n), 0) FROM (
                    SELECT count(*) AS n FROM {RAW_SCHEMA}.{t.name}
                    GROUP BY {key_sql} HAVING count(*) > 1)"""
        ).fetchone()
        rows.append({"table": t.name, "key": " + ".join(t.key),
                     "duplicated_keys": dup_keys, "rows_involved": int(dup_rows)})
    return pd.DataFrame(rows)


def integrity_checks(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    rows = []
    for name, desc, sql in INTEGRITY_CHECKS:
        rows.append({"check": name, "failing_rows": con.execute(sql).fetchone()[0],
                     "description": desc})
    return pd.DataFrame(rows)


def business_facts(con: duckdb.DuckDBPyConnection) -> dict:
    """A few numbers that shape the whole project."""
    first, last = con.execute(
        f"""SELECT min(try_strptime(order_purchase_timestamp, '{TS_FMT}')),
                   max(try_strptime(order_purchase_timestamp, '{TS_FMT}'))
            FROM raw.orders"""
    ).fetchone()
    # In Olist, customer_id is created per order; the real person is customer_unique_id.
    persons, repeaters = con.execute(
        """SELECT count(*), count(*) FILTER (WHERE n_orders > 1) FROM (
               SELECT c.customer_unique_id, count(DISTINCT o.order_id) AS n_orders
               FROM raw.orders o JOIN raw.customers c USING (customer_id)
               GROUP BY 1)"""
    ).fetchone()
    status = con.execute(
        """SELECT order_status, count(*) AS orders FROM raw.orders
           GROUP BY 1 ORDER BY 2 DESC"""
    ).df()
    return {
        "first_purchase": first,
        "last_purchase": last,
        "unique_customers": persons,
        "repeat_customers": repeaters,
        "repeat_rate_pct": round(100 * repeaters / persons, 2) if persons else 0.0,
        "order_status": status,
    }


def orders_per_month(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(
        f"""SELECT date_trunc('month', try_strptime(order_purchase_timestamp, '{TS_FMT}'))
                       AS month,
                   count(*) AS orders
            FROM raw.orders WHERE month IS NOT NULL GROUP BY 1 ORDER BY 1"""
    ).df()


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [f"{v:,}" if isinstance(v, numbers.Integral) and not isinstance(v, bool)
                 else str(v) for v in r.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report(con: duckdb.DuckDBPyConnection) -> str:
    facts = business_facts(con)
    checks = integrity_checks(con)
    failing = checks[checks.failing_rows > 0]
    parts = [
        "# Raw data profile",
        f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m pipelines.profile_raw`._",
        "## Key facts",
        f"- Orders from **{facts['first_purchase']}** to **{facts['last_purchase']}**",
        f"- **{facts['unique_customers']:,}** unique customers (`customer_unique_id`); "
        f"**{facts['repeat_customers']:,}** ordered more than once "
        f"(**{facts['repeat_rate_pct']}%** repeat rate)",
        "- `customer_id` is created per order, so retention analysis must use "
        "`customer_unique_id`.",
        "## Tables",
        _md_table(table_overview(con)),
        "## Order status",
        _md_table(facts["order_status"]),
        "## Duplicate keys",
        _md_table(key_duplicates(con)),
        "## Integrity checks",
        _md_table(checks),
        f"**{len(failing)} of {len(checks)} checks found problems** - each one becomes a "
        "cleaning rule in dbt staging or a test in Phase 3.",
        "## Columns",
    ]
    for t in RAW_TABLES:
        parts += [f"### raw.{t.name}", _md_table(column_profile(con, t))]
    return "\n\n".join(parts) + "\n"


def write_report(warehouse: Path | str = WAREHOUSE_PATH,
                 out: Path = DOCS_DIR / "raw_profile.md") -> Path:
    with connect(warehouse) as con:
        text = build_report(con)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(f"Wrote {write_report()}")
