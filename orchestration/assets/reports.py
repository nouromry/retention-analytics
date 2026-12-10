"""The two generated documents in docs/. pipelines/profile_raw.py and dq_report.py do the work."""

from collections import Counter
from pathlib import Path

import dagster as dg

from orchestration.assets.dbt import dbt_models
from orchestration.assets.raw import raw_tables
from orchestration.resources import WAREHOUSE_POOL, PipelinePaths
from pipelines import dq_report, profile_raw

# every dbt model in the marts schema, also the model inputs of the "models" group: the report
# covers all their tests
MARTS = [key for key in dbt_models.keys if key.path[0] == "marts"]


@dg.asset(
    deps=list(raw_tables.keys),
    group_name="reports",
    owners=["team:data"],
    kinds={"markdown"},
    pool=WAREHOUSE_POOL,
    description="`docs/raw_profile.md`: missing values, duplicates and broken links in the raw "
                "tables, before any cleaning.",
)
def raw_profile_report(paths: PipelinePaths) -> dg.MaterializeResult:
    warehouse = Path(paths.warehouse)
    out = profile_raw.write_report(warehouse, Path(paths.docs_dir) / "raw_profile.md")
    with profile_raw.connect(warehouse) as con:
        facts = profile_raw.business_facts(con)
    return dg.MaterializeResult(metadata={
        "report": dg.MetadataValue.path(str(out)),
        # counts orders, canceled ones too; the marts count purchase days
        "order_level_repeat_rate_pct": facts["repeat_rate_pct"],
        "first_purchase": str(facts["first_purchase"]),
        "last_purchase": str(facts["last_purchase"]),
    })


@dg.asset(
    deps=MARTS,
    group_name="reports",
    owners=["team:data"],
    kinds={"markdown"},
    # It doesn't open the warehouse, but it reads the results file that dbt_models replaces. In the
    # pool, it can't run while the dbt step of another run is halfway.
    pool=WAREHOUSE_POOL,
    description="`docs/data_quality.md`: the result of every dbt test of the last build.",
)
def data_quality_report(paths: PipelinePaths) -> dg.MaterializeResult:
    out = Path(paths.docs_dir) / "data_quality.md"
    run = dq_report.write_report(Path(paths.dbt_target_dir), out)
    n = Counter(t.status for t in run.tests)
    preview = out.read_text(encoding="utf-8").split("## All tests")[0]
    return dg.MaterializeResult(metadata={
        "report": dg.MetadataValue.path(str(out)),
        "tests": len(run.tests),
        "passes": n["pass"],
        "warnings": n["warn"],
        "errors": n["fail"],
        "skipped": n["skipped"],
        "preview": dg.MetadataValue.md(preview),
    })
