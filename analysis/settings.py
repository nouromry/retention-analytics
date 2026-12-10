"""Model settings from config/models.yml, checked against the analysis window."""
from datetime import date
from functools import cache

import yaml

from analysis import analysis_window
from pipelines.config import PROJECT_ROOT

CONFIG_PATH = PROJECT_ROOT / "config" / "models.yml"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


@cache
def settings() -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    w = analysis_window()
    for section, key in (("clv", "calibration_end"), ("clv", "holdout_end"),
                         ("propensity", "test_start")):
        cfg[section][key] = date.fromisoformat(cfg[section][key])
        assert w.start <= cfg[section][key] <= w.end, f"{section}.{key} is outside the window"
    return cfg
