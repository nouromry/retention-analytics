"""Retention analysis on the marts: cohorts, time to the second purchase, RFM segments.

Every function takes an open DuckDB connection (read-only is enough) and returns a DataFrame or a
plain value, so the notebook, the Dagster asset and the tests all run the same code.
"""
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cache

import yaml

from pipelines.config import PROJECT_ROOT


@dataclass(frozen=True)
class Window:
    start: date
    end: date      # last day with data, included
    as_of: date    # the day after end: follow-up and recency are counted up to here


@cache
def analysis_window() -> Window:
    """The analysis window, read from the dbt vars so that SQL and Python always agree."""
    project = yaml.safe_load((PROJECT_ROOT / "dbt" / "dbt_project.yml").read_text("utf-8"))
    v = project["vars"]
    window = Window(*(date.fromisoformat(v[k]) for k in ("analysis_start", "analysis_end",
                                                          "as_of_date")))
    assert window.as_of == window.end + timedelta(days=1), "as_of_date must be analysis_end + 1"
    return window
