"""Load the Olist CSVs into the DuckDB warehouse, schema `raw`.

    python -m pipelines.load_raw

Rules for the raw layer:
- Data is stored exactly as it arrives: every column is VARCHAR. Types, renames and
  cleaning happen later in dbt staging. (This also keeps the leading zeros of zip
  prefixes like "01037".)
- Each row gets lineage columns: _source_file and _loaded_at.
- The header of every file is checked against config.RAW_TABLES before loading, so a
  changed or wrong file fails loudly instead of silently loading garbage.
- Loading is idempotent: re-running replaces the tables. Each file is loaded inside a
  transaction, so a failure never leaves a half-loaded table behind.
- Every load is recorded in raw._load_log (file hash, row count, time).
"""
from __future__ import annotations

import csv
import hashlib
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from pipelines.config import CSV_DIR, RAW_SCHEMA, RAW_TABLES, WAREHOUSE_PATH, RawTable


class SchemaMismatchError(ValueError):
    """The CSV header doesn't match the columns declared in config."""


@dataclass
class LoadResult:
    table: str
    rows: int
    seconds: float
    sha256: str


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_header(path: Path) -> list[str]:
    # utf-8-sig drops the byte-order mark some Olist files start with
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [c.strip() for c in next(csv.reader(f))]


def check_header(table: RawTable, path: Path) -> None:
    found = read_header(path)
    if tuple(found) != table.columns:
        missing = [c for c in table.columns if c not in found]
        extra = [c for c in found if c not in table.columns]
        raise SchemaMismatchError(
            f"{path.name}: header does not match raw.{table.name}. "
            f"missing={missing} unexpected={extra} found={found}"
        )


def _sql_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def ensure_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(f"CREATE SCHEMA IF NOT EXISTS {RAW_SCHEMA}")
    con.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {RAW_SCHEMA}._load_log (
            table_name   VARCHAR,
            source_file  VARCHAR,
            sha256       VARCHAR,
            row_count    BIGINT,
            loaded_at    TIMESTAMP
        )
        """
    )


def load_table(
    con: duckdb.DuckDBPyConnection, table: RawTable, csv_dir: Path, loaded_at: datetime
) -> LoadResult:
    path = csv_dir / table.file
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m pipelines.download` first")
    check_header(table, path)

    start = time.perf_counter()
    digest = file_sha256(path)
    col_types = "{" + ", ".join(f"{_sql_str(c)}: 'VARCHAR'" for c in table.columns) + "}"
    select_cols = ", ".join(f'"{c}"' for c in table.columns)
    target = f"{RAW_SCHEMA}.{table.name}"

    con.execute("BEGIN TRANSACTION")
    try:
        con.execute(
            f"""
            CREATE OR REPLACE TABLE {target} AS
            SELECT {select_cols},
                   {_sql_str(table.file)}            AS _source_file,
                   TIMESTAMP {_sql_str(loaded_at.isoformat(sep=' '))} AS _loaded_at
            FROM read_csv(
                {_sql_str(path.as_posix())},
                header = true,
                columns = {col_types},
                delim = ',',
                quote = '"',
                escape = '"',
                strict_mode = false
            )
            """
        )
        rows = con.execute(f"SELECT count(*) FROM {target}").fetchone()[0]
        con.execute(
            f"INSERT INTO {RAW_SCHEMA}._load_log VALUES (?, ?, ?, ?, ?)",
            [table.name, table.file, digest, rows, loaded_at],
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return LoadResult(table.name, rows, time.perf_counter() - start, digest)


def load_all(
    csv_dir: Path = CSV_DIR,
    warehouse: Path | str = WAREHOUSE_PATH,
    tables: tuple[RawTable, ...] = RAW_TABLES,
) -> list[LoadResult]:
    # Check every header first: fail before touching the warehouse if any file is wrong.
    for t in tables:
        path = csv_dir / t.file
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run `python -m pipelines.download` first")
        check_header(t, path)

    if isinstance(warehouse, Path):
        warehouse.parent.mkdir(parents=True, exist_ok=True)
    loaded_at = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    results = []
    with duckdb.connect(str(warehouse)) as con:
        ensure_schema(con)
        for t in tables:
            r = load_table(con, t, csv_dir, loaded_at)
            print(f"  raw.{r.table:<22} {r.rows:>9,} rows  {r.seconds:5.2f}s")
            results.append(r)
    return results


if __name__ == "__main__":
    print(f"Loading {len(RAW_TABLES)} files from {CSV_DIR} into {WAREHOUSE_PATH}")
    try:
        res = load_all()
    except (FileNotFoundError, SchemaMismatchError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Done: {sum(r.rows for r in res):,} rows in {len(res)} tables.")
