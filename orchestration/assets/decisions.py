"""Phase 6: the decision layer. analysis/decisions_report.py does the work; seeds are fixed in
config/models.yml, so a run is reproducible."""
from pathlib import Path

import dagster as dg
import duckdb

from analysis import decisions_report
from orchestration.assets.models import targeting_report
from orchestration.resources import WAREHOUSE_POOL, PipelinePaths

OWNERS = ["team:data"]


@dg.asset(
    deps=[dg.AssetKey(["marts", "mart_first_purchase_features"]),
          dg.AssetKey(["marts", "fct_orders"])],
    group_name="decisions",
    owners=OWNERS,
    kinds={"sklearn", "python"},
    pool=WAREHOUSE_POOL,
    description="Causal effect of a late first delivery on the review score and on returning "
                "within 180 days: propensity scores, IPW, AIPW, bootstrap intervals, E-values, "
                "mediation through the review.",
)
def causal_effects(paths: PipelinePaths) -> dg.MaterializeResult:
    with duckdb.connect(paths.warehouse, read_only=True) as con:
        r = decisions_report.run_causal(con, Path(paths.artifacts_dir), Path(paths.docs_dir))
    e = r["effects"]
    return dg.MaterializeResult(metadata={
        "review_effect_aipw": round(e["review_score"]["aipw_ate"], 3),
        "review_effect_ci": dg.MetadataValue.json(e["review_score"]["ci"]["aipw_ate"]),
        "return_effect_aipw_points": round(e["label"]["aipw_ate"] * 100, 3),
        "return_effect_ci_points": dg.MetadataValue.json(
            [round(v * 100, 3) for v in e["label"]["ci"]["aipw_ate"]]),
        "evalue_return": round(e["label"]["evalue"]["point"], 2),
        "max_smd_after_weighting": round(r["summary"]["max_abs_smd_after"], 3),
    })


@dg.asset(
    deps=[causal_effects, dg.AssetKey(["marts", "fct_orders"])],
    group_name="decisions",
    owners=OWNERS,
    kinds={"python"},
    pool=WAREHOUSE_POOL,
    description="What-if revenue model on the 12-month baseline: new customers, first-order "
                "value, return rate and late deliveries (through the causal effect).",
)
def lever_model(paths: PipelinePaths) -> dg.MaterializeResult:
    with duckdb.connect(paths.warehouse, read_only=True) as con:
        r = decisions_report.run_levers(con, Path(paths.artifacts_dir), Path(paths.docs_dir))
    top = r["tornado"][0]
    return dg.MaterializeResult(metadata={
        "baseline_revenue": round(r["baseline"]["model_revenue"], 2),
        "biggest_lever": top["label"],
        "biggest_lever_plausible_revenue": round(top["plausible"], 2),
        "levers": dg.MetadataValue.md("\n".join(f"- {s}" for s in r["sentences"])),
    })


@dg.asset(
    deps=[lever_model, targeting_report],
    group_name="decisions",
    owners=OWNERS,
    kinds={"python", "markdown"},
    pool=WAREHOUSE_POOL,
    description="Coupon experiment: sample size and duration, peeking simulation, a SIMULATED "
                "test with its write-up, and whether the test is worth running. Writes "
                "`docs/findings_decisions.md`.",
)
def experiment_design(paths: PipelinePaths) -> dg.MaterializeResult:
    docs = Path(paths.docs_dir)
    with duckdb.connect(paths.warehouse, read_only=True) as con:
        r = decisions_report.run_experiments(con, Path(paths.artifacts_dir), docs)
    sizes = r["sample_size"]
    return dg.MaterializeResult(metadata={
        "n_per_arm_by_uplift": dg.MetadataValue.json({k: v["n_per_arm"] for k, v in sizes.items()}),
        "months_by_uplift": dg.MetadataValue.json(
            {k: round(v["total_months"], 1) for k, v in sizes.items()}),
        "peeking_false_positive_rate": round(r["peeking"]["naive_every_week"], 4),
        "simulated_test_launch": r["simulated_coupon_test"]["launch"],
        "findings": dg.MetadataValue.md(
            (docs / "findings_decisions.md").read_text(encoding="utf-8").split("## 2.")[0]),
    })
