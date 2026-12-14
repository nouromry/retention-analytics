"""Only one read-only SELECT on allowlisted tables gets through.

Checked on the sqlglot parse tree, not on the text: exactly one statement, a query (SELECT,
UNION, ...; CTEs allowed), no DDL/DML/PRAGMA/ATTACH/COPY/SET anywhere, no table functions and no
file or system functions, and every table in the allowlist (or a CTE of the same query).
A LIMIT of at most ROW_LIMIT is added. DuckDB is locked down as well (see data.py).
"""
from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from ai_analyst import config


class SQLRejected(Exception):
    """The query isn't allowed; the message says why (it goes back to the model)."""


_FORBIDDEN_NODES = tuple(getattr(exp, n) for n in (
    "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "TruncateTable",
    "Command", "Pragma", "Attach", "Detach", "Copy", "Set", "Use", "Install", "Describe",
    "Summarize", "Transaction", "Commit", "Rollback", "LoadData", "Export", "Grant", "Into",
) if hasattr(exp, n))

_FORBIDDEN_FUNCTIONS = {
    "glob", "getenv", "query", "query_table", "current_setting", "sniff_csv", "load_extension",
    "system", "shell", "http_get", "http_post", "list_files",
}
_FORBIDDEN_PREFIXES = ("read_", "duckdb_", "pragma_", "parquet_", "csv_", "json_scan", "iceberg_",
                       "delta_", "sqlite_", "postgres_", "mysql_")
_FORBIDDEN_SUFFIXES = ("_scan",)


def _function_name(f: exp.Func) -> str:
    return (f.name if isinstance(f, exp.Anonymous) else f.sql_name()).lower()


def _is_forbidden_function(name: str) -> bool:
    return (name in _FORBIDDEN_FUNCTIONS or name.startswith(_FORBIDDEN_PREFIXES)
            or name.endswith(_FORBIDDEN_SUFFIXES))


def _table_name(t: exp.Table) -> str:
    return ".".join(p for p in (t.catalog, t.db, t.name) if p).lower()


def validate(sql: str, allowed_tables: set[str], row_limit: int = config.ROW_LIMIT) -> str:
    """The query, ready to run (with a LIMIT), or SQLRejected."""
    text = (sql or "").strip().rstrip(";").strip()
    if not text:
        raise SQLRejected("The query is empty.")
    try:
        statements = [s for s in sqlglot.parse(text, dialect="duckdb") if s is not None]
    except ParseError as e:
        raise SQLRejected(f"The query doesn't parse: {str(e).splitlines()[0]}") from e
    if len(statements) != 1:
        raise SQLRejected("Exactly one statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise SQLRejected(f"Only SELECT queries are allowed, not {tree.key.upper()}.")

    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            raise SQLRejected(f"{node.key.upper()} is not allowed: read-only SELECT queries only.")
        if isinstance(node, exp.Func) and _is_forbidden_function(_function_name(node)):
            raise SQLRejected(f"The function {_function_name(node)}() is not allowed.")

    allowed = {t.lower() for t in allowed_tables}
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier):
            raise SQLRejected("Table functions are not allowed: query the catalog tables.")
        name = _table_name(t)
        if name in ctes and not t.db:
            continue
        if name not in allowed:
            raise SQLRejected(f"Unknown table {name!r}. Use only: {', '.join(sorted(allowed))}.")

    return _with_limit(tree, row_limit).sql(dialect="duckdb")


def _with_limit(tree: exp.Query, row_limit: int) -> exp.Query:
    limit = tree.args.get("limit")
    if isinstance(tree, exp.Select):
        if limit is None:
            return tree.limit(row_limit)
        value = limit.expression if isinstance(limit, exp.Limit) else None
        if isinstance(value, exp.Literal) and value.is_int and int(value.name) <= row_limit:
            return tree
        return tree.limit(row_limit)
    # UNION / INTERSECT / EXCEPT: wrap it
    return exp.select("*").from_(tree.subquery("q")).limit(row_limit)


def pretty(sql: str) -> str:
    """The query laid out on several lines, for display; the text itself if it doesn't parse."""
    try:
        return sqlglot.transpile(sql, read="duckdb", write="duckdb", pretty=True)[0]
    except sqlglot.errors.ParseError:
        return sql
