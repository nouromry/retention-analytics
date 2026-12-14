"""The only way the dashboard reads data: the small Parquet files in app/data/.

They are written by `python -m analysis.app_export` (the Dagster asset `app_export`); the app
itself never touches the warehouse. RA_APP_DATA points elsewhere (tests).
"""
import os
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent


def data_dir() -> Path:
    return Path(os.environ.get("RA_APP_DATA", APP_DIR / "data"))


@st.cache_data(show_spinner=False)
def _read(path: str, modified: float) -> pd.DataFrame:
    # `modified` is part of the cache key: a re-export is picked up without a restart
    return pd.read_parquet(path)


def load(name: str) -> pd.DataFrame | None:
    """The table `name`, or None when its file isn't there."""
    path = data_dir() / f"{name}.parquet"
    if not path.exists():
        return None
    return _read(str(path), path.stat().st_mtime)


def load_all(*names: str) -> dict[str, pd.DataFrame] | None:
    """All the tables, or None (and a message on the page) when any is missing."""
    frames = {n: load(n) for n in names}
    missing = [n for n, f in frames.items() if f is None]
    if missing:
        files = ", ".join(f"`{n}.parquet`" for n in missing)
        st.info(f"**This part isn't available yet:** it needs {files} in `app/data/`. "
                "Run the pipeline (`dagster job execute -m orchestration.definitions -j "
                "full_pipeline_job`) or `python -m analysis.app_export`.", icon="ℹ️")
        return None
    return frames
