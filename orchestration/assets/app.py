"""Phase 7: the small Parquet files the dashboard reads (app/data/). analysis/app_export.py does
the work; no file holds a row per customer.

Phase 8: the semantic catalog of the AI analyst (ai_analyst/catalog.json), built from those files,
dbt's manifest and the warehouse marts. It is all the model ever sees of the data."""
from pathlib import Path

import dagster as dg
import duckdb

from ai_analyst import answers as ai_answers
from ai_analyst import catalog as ai_catalog_builder
from ai_analyst import data as ai_data
from analysis import app_export as exporter
from orchestration.assets.analysis import retention_analysis
from orchestration.assets.decisions import causal_effects, experiment_design, lever_model
from orchestration.assets.models import clv_model, propensity_model, targeting_report
from orchestration.assets.reports import data_quality_report
from orchestration.resources import WAREHOUSE_POOL, PipelinePaths


@dg.asset(
    deps=[data_quality_report, retention_analysis, clv_model, propensity_model,
          targeting_report, causal_effects, lever_model, experiment_design],
    group_name="app",
    owners=["team:data"],
    kinds={"parquet", "streamlit"},
    pool=WAREHOUSE_POOL,
    description="Aggregated Parquet files for the Streamlit dashboard (`app/data/`), so the app "
                "runs without the warehouse or the raw data. Run it: `streamlit run app/Home.py`.",
)
def app_export(context: dg.AssetExecutionContext, paths: PipelinePaths) -> dg.MaterializeResult:
    with duckdb.connect(paths.warehouse, read_only=True) as con:
        r = exporter.export_all(con, Path(paths.app_data_dir), Path(paths.artifacts_dir),
                                Path(paths.dbt_target_dir))
    for name, why in r["skipped"].items():
        context.log.warning(f"{name}.parquet not written: {why}")
    return dg.MaterializeResult(metadata={
        "files": len(r["written"]),
        "skipped": dg.MetadataValue.json(r["skipped"]),
        "total_kb": round(r["total_bytes"] / 1024, 1),
        "rows": dg.MetadataValue.json(r["written"]),
    })


@dg.asset(
    deps=[app_export],
    group_name="app",
    owners=["team:data"],
    kinds={"json"},
    pool=WAREHOUSE_POOL,
    description="Semantic catalog of the AI analyst (`ai_analyst/catalog.json`): every table the "
                "analyst may query, with its description, column types, descriptions and 3 "
                "example values (none for id columns), and the project definitions. Built from "
                "`app/data/`, dbt's manifest.json and the warehouse marts.",
)
def ai_catalog(context: dg.AssetExecutionContext, paths: PipelinePaths) -> dg.MaterializeResult:
    # the manifest of the last dbt build, else the one of `dbt parse` in dbt/target
    manifest = Path(paths.dbt_target_dir) / "manifest.json"
    c = ai_catalog_builder.build(app_data_dir=Path(paths.app_data_dir),
                                 manifest_path=manifest if manifest.exists() else None,
                                 warehouse=Path(paths.warehouse))
    missing = ai_catalog_builder.missing_descriptions(c)
    for item in missing:
        context.log.warning(f"No description for {item}")
    out = ai_catalog_builder.save(c, Path(paths.ai_catalog_path))
    # the example answers the page serves without a model call: still true on the new data?
    source = ai_data.hosted(Path(paths.app_data_dir))
    try:
        stale = ai_answers.verify(source.run)
    finally:
        source.close()
    for q in stale:
        context.log.warning(f"Precomputed answer out of date (rerun python -m ai_analyst.eval): "
                            f"{q}")
    return dg.MaterializeResult(metadata={
        "tables": dg.MetadataValue.json({m: len(t) for m, t in c["modes"].items()}),
        "missing_descriptions": len(missing),
        "kb": round(out.stat().st_size / 1024, 1),
        "stale_example_answers": len(stale),
    })
