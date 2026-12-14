"""Small fake Olist files with the real column layout and some planted problems.

Planted on purpose, so tests can check the loader and profiler catch them:
- zip prefix with a leading zero ("01037")
- a review comment with a comma, quotes and a line break
- a duplicated review_id
- an order with no items and no payment (o3)
- a product whose category has no translation
- an order delivered before it was purchased (o2)
- a byte-order mark at the start of the translation file
- one person (u1) with two orders on different days -> one repeat customer
- one person (u4) with two orders at exactly the same time (o4, o5): one checkout split
  across two sellers -> one purchase, not a repeat customer
- an order delivered on the promised day, but after midnight (o4) -> not late
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pipelines.config import PROJECT_ROOT, TABLES_BY_NAME

ROWS: dict[str, list[list[str]]] = {
    "customers": [
        ["c1", "u1", "01037", "sao paulo", "SP"],
        ["c2", "u1", "01037", "sao paulo", "SP"],
        ["c3", "u2", "22290", "rio de janeiro", "RJ"],
        ["c4", "u4", "01037", "sao paulo", "SP"],
        ["c5", "u4", "01037", "sao paulo", "SP"],
    ],
    "geolocation": [
        ["01037", "-23.54", "-46.63", "sao paulo", "SP"],
        ["01037", "-23.54", "-46.63", "sao paulo", "SP"],
    ],
    "orders": [
        ["o1", "c1", "delivered", "2017-01-05 10:00:00", "2017-01-05 11:00:00",
         "2017-01-06 09:00:00", "2017-01-10 15:00:00", "2017-01-20 00:00:00"],
        ["o2", "c2", "delivered", "2017-03-01 08:00:00", "2017-03-01 09:00:00",
         "2017-03-01 10:00:00", "2017-02-27 12:00:00", "2017-03-15 00:00:00"],
        ["o3", "c3", "canceled", "2017-04-02 18:30:00", "", "", "", "2017-04-20 00:00:00"],
        ["o4", "c4", "delivered", "2017-05-10 14:00:00", "2017-05-10 14:10:00",
         "2017-05-11 09:00:00", "2017-05-20 15:00:00", "2017-05-20 00:00:00"],
        ["o5", "c5", "delivered", "2017-05-10 14:00:00", "2017-05-10 14:10:00",
         "2017-05-12 09:00:00", "2017-05-22 11:00:00", "2017-05-20 00:00:00"],
    ],
    "order_items": [
        ["o1", "1", "p1", "s1", "2017-01-09 10:00:00", "59.90", "12.50"],
        ["o1", "2", "p2", "s1", "2017-01-09 10:00:00", "19.90", "8.00"],
        ["o2", "1", "p1", "s1", "2017-03-05 08:00:00", "59.90", "12.50"],
        ["o4", "1", "p1", "s1", "2017-05-15 14:00:00", "59.90", "12.50"],
        ["o5", "1", "p2", "s2", "2017-05-15 14:00:00", "19.90", "8.00"],
    ],
    "order_payments": [
        ["o1", "1", "credit_card", "3", "100.30"],
        ["o2", "1", "boleto", "1", "72.40"],
        ["o4", "1", "credit_card", "1", "72.40"],
        ["o5", "1", "credit_card", "1", "27.90"],
    ],
    "order_reviews": [
        ["r1", "o1", "5", "", 'Great, "fast" delivery\nwould buy again',
         "2017-01-11 00:00:00", "2017-01-12 10:00:00"],
        ["r1", "o2", "2", "late", "arrived late", "2017-03-02 00:00:00", "2017-03-03 10:00:00"],
    ],
    "products": [
        ["p1", "beleza_saude", "40", "300", "2", "500", "20", "10", "15"],
        ["p2", "categoria_sem_traducao", "35", "120", "1", "200", "10", "5", "10"],
    ],
    "sellers": [
        ["s1", "13023", "campinas", "SP"],
        ["s2", "01037", "sao paulo", "SP"],
    ],
    "category_translation": [["beleza_saude", "health_beauty"]],
}


def write_fixture_csvs(csv_dir: Path) -> Path:
    csv_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in ROWS.items():
        t = TABLES_BY_NAME[name]
        enc = "utf-8-sig" if name == "category_translation" else "utf-8"
        with (csv_dir / t.file).open("w", encoding=enc, newline="") as f:
            w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
            w.writerow(t.columns)
            w.writerows(rows)
    return csv_dir


def run_dbt(*args: str, warehouse: Path, workdir: Path) -> subprocess.CompletedProcess:
    """Run a dbt command on a temporary warehouse, with its target and logs in workdir.

    In a subprocess, because dbt keeps its DuckDB connection open and that would block the
    connections the tests make.
    """
    return subprocess.run(
        [
            sys.executable, "-c", "from dbt.cli.main import cli; cli()",
            *args,
            "--project-dir", "dbt",
            "--profiles-dir", "dbt",
            "--target-path", str(workdir / "target"),
            "--log-path", str(workdir / "logs"),
        ],
        cwd=PROJECT_ROOT,
        env={
            **os.environ,
            "RA_WAREHOUSE": str(warehouse),
            "DBT_SEND_ANONYMOUS_USAGE_STATS": "false",
        },
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


@pytest.fixture
def csv_dir(tmp_path: Path) -> Path:
    return write_fixture_csvs(tmp_path / "raw_csv")


@pytest.fixture
def warehouse(tmp_path: Path, csv_dir: Path) -> Path:
    from pipelines.load_raw import load_all

    path = tmp_path / "warehouse.duckdb"
    load_all(csv_dir=csv_dir, warehouse=path)
    return path


@pytest.fixture(scope="session")
def dbt_warehouse(tmp_path_factory) -> Path:
    """The fixture CSVs loaded and built with dbt, once for all the tests that only read it."""
    from pipelines.load_raw import load_all

    tmp = tmp_path_factory.mktemp("dbt")
    path = tmp / "warehouse.duckdb"
    load_all(csv_dir=write_fixture_csvs(tmp / "raw_csv"), warehouse=path)
    # real_data tests have limits for the full Olist files, see _marts.yml
    result = run_dbt("build", "--exclude", "tag:real_data", warehouse=path, workdir=tmp)
    assert result.returncode == 0, f"dbt build failed:\n{result.stdout}\n{result.stderr}"
    return path



@pytest.fixture(autouse=True)
def offline_ai(monkeypatch):
    """No test may call an LLM service, even on a machine with a key in .streamlit/secrets.toml:
    keys come only from the environment here (and GROQ_API_KEY is removed), and the one HTTP
    function of ai_analyst.llm fails."""
    from ai_analyst import config, llm

    def no_network(*args, **kwargs):
        raise AssertionError("a test tried to call an LLM service over the network")

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("RA_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("RA_MAX_QUESTIONS", raising=False)
    monkeypatch.setattr(config, "secret", lambda name: os.environ.get(name) or None)
    monkeypatch.setattr(llm, "_post", no_network)
