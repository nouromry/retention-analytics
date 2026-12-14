"""The data the analyst can query, behind one interface, in two modes.

- hosted: an in-memory DuckDB with one table per app/data/*.parquet (what the dashboard has on
  Streamlit Cloud). Tables rather than views over the files: once loaded, file access is switched
  off, and a view over read_parquet() would need it at query time.
- local: a read-only connection to the warehouse, schema marts only.

In both modes DuckDB is locked down after setup (no file access, no configuration changes), so
even a query that got past the validator couldn't read or write a file.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd

from ai_analyst import config

HOSTED, LOCAL = "hosted", "local"
# Olist ids are 32 hex characters (md5). A result that shows one is withheld.
_ID_PATTERN = re.compile(r"[0-9a-f]{32}")


class QueryTimeout(Exception):
    pass


@dataclass
class DataSource:
    mode: str
    con: duckdb.DuckDBPyConnection
    tables: set[str] = field(default_factory=set)   # the allowlist, as written in SQL

    def run(self, sql: str, timeout: float = config.QUERY_TIMEOUT_S) -> pd.DataFrame:
        """Run one (already validated) query, interrupting it after `timeout` seconds."""
        cur = self.con.cursor()
        out: dict = {}

        def work():
            try:
                out["df"] = cur.execute(sql).df()
            except Exception as e:  # handed back to the caller's thread
                out["error"] = e

        t = threading.Thread(target=work, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            cur.interrupt()
            t.join(2)
            raise QueryTimeout(f"The query took more than {timeout:.0f} seconds and was stopped.")
        cur.close()
        if "error" in out:
            raise out["error"]
        return out["df"]

    def close(self) -> None:
        self.con.close()


def _literal(path: Path) -> str:
    return "'" + Path(path).as_posix().replace("'", "''") + "'"


def _lock(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")


def hosted(data_dir: Path = config.APP_DATA_DIR) -> DataSource:
    files = sorted(Path(data_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files in {data_dir}")
    con = duckdb.connect()
    for f in files:
        con.execute(f'CREATE TABLE "{f.stem}" AS SELECT * FROM read_parquet({_literal(f)})')
    _lock(con)
    return DataSource(HOSTED, con, {f.stem for f in files})


def local(warehouse: Path | None = None) -> DataSource:
    from pipelines.config import WAREHOUSE_PATH

    path = Path(warehouse or WAREHOUSE_PATH)
    if not path.exists():
        raise FileNotFoundError(f"No warehouse at {path}")
    con = duckdb.connect(str(path), read_only=True)
    names = con.execute("""SELECT table_name FROM information_schema.tables
                           WHERE table_schema = 'marts'""").fetchall()
    _lock(con)
    return DataSource(LOCAL, con, {f"marts.{n}" for (n,) in names})


def connect(mode: str = "auto", **kwargs) -> DataSource:
    """hosted, local, or auto: the warehouse when it is there and readable, else the Parquet."""
    if mode == HOSTED:
        return hosted(**kwargs)
    if mode == LOCAL:
        return local(**kwargs)
    try:
        return local()
    except (FileNotFoundError, duckdb.Error, ImportError):
        return hosted()


def shows_identifiers(df: pd.DataFrame) -> bool:
    """True when a text column of the result holds a customer, order or seller id."""
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            values = df[col].dropna().astype(str).head(200)
            if values.str.contains(_ID_PATTERN).any():
                return True
    return False
