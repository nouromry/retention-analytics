"""The retention analysis: charts in docs/img/ and docs/findings_retention.md.
analysis/report.py does the work."""
from pathlib import Path

import dagster as dg
import duckdb

from analysis import report
from orchestration.resources import WAREHOUSE_POOL, PipelinePaths

ANALYSIS_DEPS = [
    dg.AssetKey(["marts", name])
    for name in ("fct_orders", "mart_cohort_retention", "mart_customer_rfm", "mart_rfm_segments")
]


@dg.asset(
    deps=ANALYSIS_DEPS,
    group_name="analysis",
    owners=["team:data"],
    kinds={"python", "markdown"},
    pool=WAREHOUSE_POOL,
    description="Cohort retention, time to the second purchase (Kaplan-Meier) and RFM segments: "
                "5 charts in `docs/img/` and the findings in `docs/findings_retention.md`.",
)
def retention_analysis(paths: PipelinePaths) -> dg.MaterializeResult:
    docs = Path(paths.docs_dir)
    with duckdb.connect(paths.warehouse, read_only=True) as con:
        r = report.run(con, docs)

    findings = (docs / "findings_retention.md").read_text(encoding="utf-8")
    strongest = report.survival.strongest(r.factor_summary)
    return dg.MaterializeResult(metadata={
        "customers": len(r.customers),
        **{f"repeat_within_{d}d": round(float(r.km_at(d).repeat_probability), 4)
           for d in (90, 180, 365)},
        "repeat_revenue_share": round(r.repeat_share["repeat_revenue_share"], 4),
        "strongest_factor": "none significant" if strongest is None else
        f"{strongest.label}: {strongest.best_group} vs {strongest.worst_group}, "
        f"p = {strongest.p_value:.4f}",
        "segments": dg.MetadataValue.md(report.segment_table(r)),
        "findings": dg.MetadataValue.md(findings.split("## The numbers behind them")[0]),
        "charts": dg.MetadataValue.json({k: str(v) for k, v in r.charts.items()}),
    })
