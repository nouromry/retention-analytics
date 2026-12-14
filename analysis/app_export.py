"""Small aggregated Parquet files for the dashboard (app/data/), so the app runs without the
warehouse, the raw data or the models.

    python -m analysis.app_export

Every file is built on its own from the marts and the saved results in artifacts/. When an input
is missing, that file is skipped (and the app says so on the page that needs it). No file may
contain a row per customer: `export_all` refuses any column that identifies one.
"""
import json
from collections.abc import Callable
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from analysis import analysis_window, survival
from analysis.settings import ARTIFACTS_DIR
from pipelines import dq_report
from pipelines.config import PROJECT_ROOT, WAREHOUSE_PATH

APP_DATA_DIR = PROJECT_ROOT / "app" / "data"
FORBIDDEN_COLUMNS = {"customer_unique_id", "customer_id", "order_id"}
KM_DAYS = np.arange(0, 366)
KM_FACTORS = ("review", "delivery", "state", "payment_type", "freight_share")


class Missing(Exception):
    """An input of this file doesn't exist (yet)."""


def _artifact(artifacts: Path, name: str) -> dict:
    path = artifacts / name
    if not path.exists():
        raise Missing(f"{path.name} not found: run the models and decisions stages first")
    return json.loads(path.read_text(encoding="utf-8"))


def _table(con: duckdb.DuckDBPyConnection, sql: str, params: dict | None = None) -> pd.DataFrame:
    try:
        return con.execute(sql, params or {}).df()
    except duckdb.CatalogException as e:
        raise Missing(str(e).splitlines()[0]) from e


# ---------- from the marts

def kpis(con, customers: pd.DataFrame) -> pd.DataFrame:
    w = analysis_window()
    row = _table(con, """
        SELECT sum(order_value)::DOUBLE AS revenue, count(*) AS orders,
               count(DISTINCT customer_unique_id) AS customers,
               avg(is_late::INT) AS late_delivery_rate, avg(review_score) AS avg_review_score
        FROM marts.fct_orders
        WHERE is_revenue_order AND is_in_analysis_window""")
    km = survival.repeat_probability(survival.fit(customers), [180]).iloc[0]
    row["return_rate_180d"] = km.repeat_probability
    row["return_rate_180d_ci_low"], row["return_rate_180d_ci_high"] = km.ci_low, km.ci_high
    row["new_customers"] = len(customers)
    row["window_start"], row["window_end"] = pd.Timestamp(w.start), pd.Timestamp(w.end)
    return row


def monthly_metrics(con) -> pd.DataFrame:
    return _table(con, """
        SELECT month_start, year_month, is_in_analysis_window, orders, revenue::DOUBLE AS revenue,
               active_customers, new_customers, returning_customers, avg_order_value,
               repeat_purchase_share, late_delivery_rate, avg_days_to_deliver, avg_review_score,
               all_orders, canceled_orders, cancel_rate
        FROM marts.metrics_monthly ORDER BY month_start""")


def cohort_retention(con) -> pd.DataFrame:
    return _table(con, """
        SELECT cohort_month, months_since_first, calendar_month, cohort_size, active_customers,
               retention_rate, cumulative_repeat_rate, revenue::DOUBLE AS revenue,
               cumulative_revenue_per_customer::DOUBLE AS cumulative_revenue_per_customer
        FROM marts.mart_cohort_retention WHERE is_complete
        ORDER BY cohort_month, months_since_first""")


def _curve(df: pd.DataFrame) -> pd.DataFrame:
    kmf = survival.fit(df)
    s = kmf.survival_function_at_times(KM_DAYS).to_numpy()
    ci = kmf.confidence_interval_survival_function_.reindex(KM_DAYS, method="ffill").bfill()
    return pd.DataFrame({"day": KM_DAYS, "repeat_probability": 1 - s,
                         "ci_low": 1 - ci.iloc[:, 1].to_numpy(),
                         "ci_high": 1 - ci.iloc[:, 0].to_numpy()})


def km_curves(customers: pd.DataFrame) -> pd.DataFrame:
    """Share with a second purchase by day since the first, overall and per first-purchase group."""
    parts = [_curve(customers).assign(factor="overall", group="all customers",
                                      customers=len(customers))]
    for factor in KM_FACTORS:
        col = survival.group_column(factor)
        for group, g in customers.groupby(col):
            parts.append(_curve(g).assign(factor=factor, group=str(group), customers=len(g)))
    return pd.concat(parts, ignore_index=True)


def km_groups(customers: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables, summary = survival.compare_all(customers)
    return tables, summary


def rfm_segments(con) -> pd.DataFrame:
    return _table(con, """
        SELECT segment_order, segment, definition, action, n_customers, pct_customers,
               revenue::DOUBLE AS revenue, pct_revenue, avg_r_score, avg_frequency,
               avg_monetary::DOUBLE AS avg_monetary, avg_recency_days
        FROM marts.mart_rfm_segments ORDER BY segment_order""")


def rfm_grid(con) -> pd.DataFrame:
    return _table(con, """
        SELECT r_score, m_score, count(*) AS customers, sum(monetary)::DOUBLE AS revenue
        FROM marts.mart_customer_rfm GROUP BY ALL ORDER BY r_score, m_score""")


# ---------- from the saved model and decision results

def clv(artifacts: Path) -> dict[str, pd.DataFrame]:
    m = _artifact(artifacts, "clv_metrics.json")
    h = m["holdout"]
    summary = pd.DataFrame([{
        "total_clv_12m": m["total_clv_12m"], "historical_spend": m["historical_spend"],
        "clv_vs_historical_spend": m["clv_vs_historical_spend"], "top10_share": m["top10_share"],
        "customers": m["customers"], "repeat_customers": m["repeat_customers"],
        "holdout_actual": h["actual_purchases"], "holdout_bgnbd": h["predicted_bgnbd"],
        "holdout_naive": h["predicted_naive"], "monthly_discount_rate":
        m["full_fit"]["monthly_discount_rate"]}])
    return {"clv_summary": summary, "clv_segments": pd.DataFrame(m["by_segment"]),
            "clv_deciles": pd.DataFrame(m.get("by_decile") or [])}


def propensity(artifacts: Path) -> dict[str, pd.DataFrame]:
    p = _artifact(artifacts, "propensity_metrics.json")
    t = _artifact(artifacts, "targeting_metrics.json")
    lg = p["models"]["lightgbm"]
    summary = pd.DataFrame([{
        "base_rate": lg["base_rate"], "pr_auc": lg["pr_auc"],
        "pr_auc_over_base": lg["pr_auc_over_base"], "roc_auc": lg["roc_auc"],
        "top10_lift": lg["top10"]["lift"], "top10_capture": lg["top10"]["capture"],
        "top10_lift_ci_low": lg.get("ci95", {}).get("top10_lift", [np.nan])[0],
        "top10_lift_ci_high": lg.get("ci95", {}).get("top10_lift", [np.nan, np.nan])[1],
        "test_customers": p["population"]["test"], "shap_top3": ", ".join(p["shap_top3"]),
        "break_even_uplift_top10": t["top10"]["break_even_uplift_model"],
        "break_even_uplift_random": t["top10"]["break_even_uplift_random"]}])
    return {"propensity_summary": summary, "propensity_gains": pd.DataFrame(p.get("gains") or []),
            "targeting_curve": pd.DataFrame(t.get("curve") or [])}


def causal(artifacts: Path) -> dict[str, pd.DataFrame]:
    c = _artifact(artifacts, "decisions_causal.json")
    rows = []
    for outcome, e in c["effects"].items():
        for key, label in (("naive", "Raw difference"), ("ipw_ate", "Weighted (IPW)"),
                           ("aipw_ate", "Causal estimate (AIPW)"),
                           ("aipw_att", "Causal, on late orders (ATT)")):
            rows.append({"outcome": outcome, "estimator": key, "label": label,
                         "estimate": e[key], "ci_low": e["ci"][key][0],
                         "ci_high": e["ci"][key][1], "evalue": e["evalue"]["point"],
                         "evalue_ci": e["evalue"]["ci_limit"]})
    med = c["mediation"]
    summary = pd.DataFrame([{**{k: v for k, v in c["summary"].items() if not isinstance(v, dict |
                                                                                        list)},
                             "mediated_indirect": med["indirect"],
                             "mediated_indirect_ci_low": med["ci"]["indirect"][0],
                             "mediated_indirect_ci_high": med["ci"]["indirect"][1],
                             "mediated_total": med["total"],
                             "return_risk_ratio": c["effects"]["label"].get("risk_ratio")}])
    return {"causal_effects": pd.DataFrame(rows), "causal_summary": summary}


def levers(artifacts: Path) -> dict[str, pd.DataFrame]:
    lv = _artifact(artifacts, "decisions_levers.json")
    baseline = pd.DataFrame([{**lv["baseline"], "late_effect_att": lv["late_effect_used"]["att"],
                              "late_effect_ci_low": lv["late_effect_used"]["ci"][0],
                              "late_effect_ci_high": lv["late_effect_used"]["ci"][1]}])
    return {"lever_baseline": baseline, "lever_tornado": pd.DataFrame(lv["tornado"]),
            "lever_sensitivity": pd.DataFrame(lv["sensitivity"])}


def experiments(artifacts: Path) -> dict[str, pd.DataFrame]:
    ex = _artifact(artifacts, "decisions_experiments.json")
    sim, peek = ex["simulated_coupon_test"], ex["peeking"]
    summary = pd.DataFrame([{
        "base_rate": ex["base_rate"], "second_purchase_value": ex["second_purchase_value"],
        "new_customers_per_month": ex["new_customers_per_month"], "alpha": ex["alpha"],
        "power": ex["power"], "peeking_naive": peek["naive_every_week"],
        "peeking_fixed_horizon": peek["fixed_horizon"],
        "peeking_alpha_spending": peek["alpha_spending"], "peeking_weeks": peek["weeks"],
        "simulated_true_uplift": sim["true_uplift"], "simulated_rel_uplift":
        sim["z_test"]["rel_uplift"], "simulated_ci_low": sim["z_test"]["rel_ci"][0],
        "simulated_ci_high": sim["z_test"]["rel_ci"][1], "simulated_launch": sim["launch"],
        "break_even_uplift": sim["break_even_uplift"]}])
    sizes = pd.DataFrame([{"relative_uplift": float(k), **v}
                          for k, v in ex["sample_size"].items()])
    designs = pd.DataFrame([{k: v for k, v in d.items() if k != "prior"}
                            for d in ex["value_of_test"]])
    designs["worth_testing"] = designs.evpi > designs.test_cost
    looks = pd.DataFrame({"looks": np.arange(1, len(peek["naive_by_looks"]) + 1),
                          "false_positive_rate": peek["naive_by_looks"]})
    return {"experiment_summary": summary, "experiment_sizes": sizes,
            "experiment_designs": designs, "peeking": looks}


def data_quality(dbt_target_dir: Path) -> dict[str, pd.DataFrame]:
    try:
        run = dq_report.load_run(dbt_target_dir)
    except (FileNotFoundError, ValueError) as e:
        raise Missing(str(e)) from e
    tests = pd.DataFrame([{"model": t.model, "kind": t.kind, "status": t.status,
                           "failing_rows": t.failures, "severity": t.severity,
                           "description": t.description} for t in run.tests])
    summary = tests.status.value_counts().rename_axis("status").reset_index(name="tests")
    return {"data_quality_tests": tests, "data_quality_summary": summary}


# ---------- all of it

def export_all(con: duckdb.DuckDBPyConnection, out_dir: Path = APP_DATA_DIR,
               artifacts: Path = ARTIFACTS_DIR, dbt_target_dir: Path | None = None) -> dict:
    """Write every file that can be built; return {file: rows} and {file: why it was skipped}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dbt_target_dir = dbt_target_dir or next(
        (d for d in (PROJECT_ROOT / "dbt" / "target" / "dagster", PROJECT_ROOT / "dbt" / "target")
         if (d / "run_results.json").exists()), PROJECT_ROOT / "dbt" / "target")

    def from_customers(build: Callable) -> Callable:
        def run():
            try:
                customers = survival.first_purchases(con)
            except duckdb.CatalogException as e:
                raise Missing(str(e).splitlines()[0]) from e
            if customers.empty:
                raise Missing("no customer has a first purchase in the analysis window")
            return build(customers)
        return run

    builders: dict[str, Callable[[], pd.DataFrame | dict]] = {
        "kpis": from_customers(lambda cu: kpis(con, cu)),
        "monthly_metrics": lambda: monthly_metrics(con),
        "cohort_retention": lambda: cohort_retention(con),
        "km_curves": from_customers(km_curves),
        "km": from_customers(lambda cu: dict(zip(("km_groups", "km_factors"), km_groups(cu),
                                                 strict=True))),
        "rfm_segments": lambda: rfm_segments(con),
        "rfm_grid": lambda: rfm_grid(con),
        "clv": lambda: clv(artifacts),
        "propensity": lambda: propensity(artifacts),
        "causal": lambda: causal(artifacts),
        "levers": lambda: levers(artifacts),
        "experiments": lambda: experiments(artifacts),
        "data_quality": lambda: data_quality(dbt_target_dir),
    }
    written, skipped = {}, {}
    for name, build in builders.items():
        try:
            result = build()
        except Missing as e:
            skipped[name] = str(e)
            continue
        frames = result if isinstance(result, dict) else {name: result}
        for file, frame in frames.items():
            bad = FORBIDDEN_COLUMNS & set(frame.columns)
            if bad:
                raise ValueError(f"{file} would contain customer-level columns: {sorted(bad)}")
            if frame.empty:
                skipped[file] = "no rows"
                continue
            frame.to_parquet(out_dir / f"{file}.parquet", index=False)
            written[file] = len(frame)
    return {"written": written, "skipped": skipped,
            "total_bytes": sum(p.stat().st_size for p in out_dir.glob("*.parquet"))}


if __name__ == "__main__":
    with duckdb.connect(str(WAREHOUSE_PATH), read_only=True) as connection:
        result = export_all(connection)
    print(json.dumps(result, indent=2))
