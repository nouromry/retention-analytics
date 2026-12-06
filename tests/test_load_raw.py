from pathlib import Path

import duckdb
import pytest

from pipelines.config import RAW_TABLES, TABLES_BY_NAME
from pipelines.load_raw import SchemaMismatchError, changed_files, load_all
from tests.conftest import ROWS


def q(warehouse: Path, sql: str):
    with duckdb.connect(str(warehouse), read_only=True) as con:
        return con.execute(sql).fetchall()


def test_every_table_loaded_with_all_rows(warehouse):
    for t in RAW_TABLES:
        assert q(warehouse, f"SELECT count(*) FROM raw.{t.name}")[0][0] == len(ROWS[t.name])


def test_all_columns_are_varchar_plus_lineage(warehouse):
    cols = q(warehouse, """SELECT column_name, data_type FROM information_schema.columns
                           WHERE table_schema = 'raw' AND table_name = 'orders'
                           ORDER BY ordinal_position""")
    names = [c for c, _ in cols]
    assert names == [*TABLES_BY_NAME["orders"].columns, "_source_file", "_loaded_at"]
    assert all(t == "VARCHAR" for c, t in cols if not c.startswith("_"))


def test_leading_zeros_kept(warehouse):
    assert q(warehouse, "SELECT DISTINCT customer_zip_code_prefix FROM raw.customers "
                        "WHERE customer_id = 'c1'")[0][0] == "01037"


def test_multiline_quoted_comment(warehouse):
    msg = q(warehouse, "SELECT review_comment_message FROM raw.order_reviews WHERE order_id='o1'")
    assert msg[0][0] == 'Great, "fast" delivery\nwould buy again'


def test_empty_fields_become_null(warehouse):
    sql = "SELECT order_approved_at FROM raw.orders WHERE order_id='o3'"
    assert q(warehouse, sql)[0][0] is None


def test_bom_file_loads(warehouse):
    assert q(warehouse, "SELECT product_category_name FROM raw.category_translation") == [
        ("beleza_saude",)
    ]


def test_load_log_records_each_file(warehouse):
    log = q(warehouse, "SELECT table_name, row_count, length(sha256) FROM raw._load_log")
    assert {r[0] for r in log} == {t.name for t in RAW_TABLES}
    assert all(r[2] == 64 for r in log)


def test_rerun_is_idempotent(csv_dir, warehouse):
    load_all(csv_dir=csv_dir, warehouse=warehouse)
    assert q(warehouse, "SELECT count(*) FROM raw.orders")[0][0] == len(ROWS["orders"])
    # the log keeps history: two runs x every table
    assert q(warehouse, "SELECT count(*) FROM raw._load_log")[0][0] == 2 * len(RAW_TABLES)


def test_wrong_header_fails_before_touching_warehouse(tmp_path, csv_dir):
    f = csv_dir / TABLES_BY_NAME["sellers"].file
    f.write_text("seller_id,zip,city,state\ns1,13023,campinas,SP\n", encoding="utf-8")
    wh = tmp_path / "new.duckdb"
    with pytest.raises(SchemaMismatchError, match="sellers"):
        load_all(csv_dir=csv_dir, warehouse=wh)
    assert not wh.exists()


def test_missing_file_fails(tmp_path, csv_dir):
    (csv_dir / TABLES_BY_NAME["orders"].file).unlink()
    with pytest.raises(FileNotFoundError, match="olist_orders_dataset.csv"):
        load_all(csv_dir=csv_dir, warehouse=tmp_path / "x.duckdb")


def test_skip_unchanged_only_reloads_changed_files(csv_dir, warehouse):
    again = load_all(csv_dir=csv_dir, warehouse=warehouse, skip_unchanged=True)
    assert all(r.skipped for r in again)
    assert [r.rows for r in again] == [len(ROWS[t.name]) for t in RAW_TABLES]
    assert q(warehouse, "SELECT count(*) FROM raw._load_log")[0][0] == len(RAW_TABLES)

    with (csv_dir / TABLES_BY_NAME["sellers"].file).open("a", encoding="utf-8") as f:
        f.write("s9,01037,sao paulo,SP\n")
    assert changed_files(csv_dir, warehouse) == [TABLES_BY_NAME["sellers"].file]
    third = load_all(csv_dir=csv_dir, warehouse=warehouse, skip_unchanged=True)
    assert [r.table for r in third if not r.skipped] == ["sellers"]
    assert changed_files(csv_dir, warehouse) == []


def test_a_dropped_table_is_reloaded(csv_dir, warehouse):
    with duckdb.connect(str(warehouse)) as con:
        con.execute("DROP TABLE raw.sellers")
    results = load_all(csv_dir=csv_dir, warehouse=warehouse, skip_unchanged=True)
    assert [r.table for r in results if not r.skipped] == ["sellers"]
