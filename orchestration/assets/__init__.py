"""All assets, in the order the data flows."""
from orchestration.assets.analysis import retention_analysis
from orchestration.assets.app import ai_catalog, app_export
from orchestration.assets.dbt import dbt_models
from orchestration.assets.decisions import causal_effects, experiment_design, lever_model
from orchestration.assets.models import clv_model, propensity_model, targeting_report
from orchestration.assets.raw import raw_csv_files, raw_tables
from orchestration.assets.reports import data_quality_report, raw_profile_report

ALL_ASSETS = [
    raw_csv_files, raw_tables, raw_profile_report, dbt_models, data_quality_report,
    retention_analysis, clv_model, propensity_model, targeting_report,
    causal_effects, lever_model, experiment_design, app_export, ai_catalog,
]

__all__ = [
    "ALL_ASSETS",
    "ai_catalog",
    "app_export",
    "causal_effects",
    "experiment_design",
    "lever_model",
    "clv_model",
    "propensity_model",
    "targeting_report",
    "data_quality_report",
    "dbt_models",
    "raw_csv_files",
    "raw_profile_report",
    "raw_tables",
    "retention_analysis",
]
