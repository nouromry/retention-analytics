"""What can be run as one unit."""
import dagster as dg

full_pipeline_job = dg.define_asset_job(
    "full_pipeline_job",
    selection=dg.AssetSelection.all(),
    description="Everything: CSV files, raw tables, dbt models and tests, the reports and the "
                "retention analysis.",
)

transform_job = dg.define_asset_job(
    "transform_job",
    selection=dg.AssetSelection.groups("seeds", "staging", "intermediate", "marts")
    | dg.AssetSelection.assets("data_quality_report"),
    description="Only dbt (models and tests) and the data-quality report, on the raw tables that "
                "are already in the warehouse.",
)
