"""All assets, in the order the data flows."""
from orchestration.assets.analysis import retention_analysis
from orchestration.assets.dbt import dbt_models
from orchestration.assets.raw import raw_csv_files, raw_tables
from orchestration.assets.reports import data_quality_report, raw_profile_report

ALL_ASSETS = [
    raw_csv_files, raw_tables, raw_profile_report, dbt_models, data_quality_report,
    retention_analysis,
]

__all__ = [
    "ALL_ASSETS",
    "data_quality_report",
    "dbt_models",
    "raw_csv_files",
    "raw_profile_report",
    "raw_tables",
    "retention_analysis",
]
