"""What can be run as one unit."""
import dagster as dg

from orchestration.assets.dbt import dbt_models

full_pipeline_job = dg.define_asset_job(
    "full_pipeline_job",
    selection=dg.AssetSelection.all(),
    description="Everything: CSV files, raw tables, dbt models and tests, the reports, the "
                "retention analysis, the models, the decision layer, the dashboard data and the "
                "AI analyst's catalog.",
)

transform_job = dg.define_asset_job(
    "transform_job",
    selection=dg.AssetSelection.assets(dbt_models)
    | dg.AssetSelection.assets("data_quality_report"),
    description="Only dbt (models and tests) and the data-quality report, on the raw tables that "
                "are already in the warehouse.",
)
