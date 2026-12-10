"""Phase 5b: CLV, return propensity and the campaign simulation. analysis/models_report.py does
the work; seeds are fixed in config/models.yml, so a run is reproducible."""
from pathlib import Path

import dagster as dg
import duckdb

from analysis import models_report
from orchestration.resources import WAREHOUSE_POOL, PipelinePaths

OWNERS = ["team:data"]


def _md(value: str) -> dg.MetadataValue:
    return dg.MetadataValue.md(value)


@dg.asset(
    deps=[dg.AssetKey(["marts", "fct_orders"]), dg.AssetKey(["marts", "mart_customer_rfm"]),
          dg.AssetKey(["marts", "mart_rfm_segments"])],
    group_name="models",
    owners=OWNERS,
    kinds={"pymc", "duckdb"},
    pool=WAREHOUSE_POOL,
    description="BG/NBD + Gamma-Gamma customer lifetime value. Validated on a calibration/holdout "
                "split, then refitted on the whole window. Writes `predictions.customer_clv`.",
)
def clv_model(paths: PipelinePaths) -> dg.MaterializeResult:
    with duckdb.connect(paths.warehouse) as con:
        m = models_report.run_clv(con, Path(paths.artifacts_dir), Path(paths.docs_dir))
    h = m["holdout"]
    return dg.MaterializeResult(metadata={
        "holdout_actual_purchases": h["actual_purchases"],
        "holdout_predicted_bgnbd": round(h["predicted_bgnbd"], 1),
        "holdout_predicted_naive": round(h["predicted_naive"], 1),
        "total_clv_12m": round(m["total_clv_12m"], 2),
        "top10_share": round(m["top10_share"], 4),
        "gamma_gamma_spend_frequency_corr": round(m["gamma_gamma_check"]["pearson"], 4),
        "dagster/row_count": m["predictions_written"],
    })


@dg.asset(
    deps=[dg.AssetKey(["marts", "mart_first_purchase_features"]),
          dg.AssetKey(["marts", "fct_orders"]), clv_model],
    group_name="models",
    owners=OWNERS,
    kinds={"lightgbm", "sklearn", "duckdb"},
    pool=WAREHOUSE_POOL,
    description="Chance of a second purchase within 180 days, from the first purchase only: "
                "logistic regression and LightGBM, time-based split, SHAP. Writes "
                "`predictions.customer_return_propensity` for the test cohorts.",
)
def propensity_model(paths: PipelinePaths) -> dg.MaterializeResult:
    with duckdb.connect(paths.warehouse) as con:
        r = models_report.run_propensity(con, Path(paths.artifacts_dir), Path(paths.docs_dir))
    lg = r.metrics["models"]["lightgbm"]
    return dg.MaterializeResult(metadata={
        "test_base_rate": round(lg["base_rate"], 4),
        "pr_auc": round(lg["pr_auc"], 4),
        "pr_auc_over_base": round(lg["pr_auc_over_base"], 3),
        "roc_auc": round(lg["roc_auc"], 3),
        "top10_lift": round(lg["top10"]["lift"], 3),
        "split": dg.MetadataValue.json(r.metrics["split"]),
        "dagster/row_count": len(r.test_scores),
    })


@dg.asset(
    deps=[propensity_model],
    group_name="models",
    owners=OWNERS,
    kinds={"python", "markdown"},
    pool=WAREHOUSE_POOL,
    description="Coupon campaign simulation (assumptions in `config/models.yml`), then "
                "`artifacts/metrics.json`, `docs/model_card.md` and `docs/findings_models.md`.",
)
def targeting_report(paths: PipelinePaths) -> dg.MaterializeResult:
    docs = Path(paths.docs_dir)
    with duckdb.connect(paths.warehouse, read_only=True) as con:
        m = models_report.run_targeting(con, Path(paths.artifacts_dir), docs)
    t = m["targeting"]
    findings = (docs / "findings_models.md").read_text(encoding="utf-8")
    return dg.MaterializeResult(metadata={
        "break_even_uplift_top10_model": round(t["top10"]["break_even_uplift_model"], 3),
        "break_even_uplift_top10_random": round(t["top10"]["break_even_uplift_random"], 3),
        "profitable_shares": str(t["profitable_shares"]),
        "assumptions": dg.MetadataValue.json(t["assumptions"]),
        "findings": _md(findings.split("## Limits")[0]),
    })
