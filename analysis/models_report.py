"""Phase 5b end to end: CLV, return propensity, campaign simulation, and their documents.

    python -m analysis.models_report

Three stages, which are also three Dagster assets (clv_model -> propensity_model ->
targeting_report). Each writes its metrics to artifacts/; the last one joins them into
artifacts/metrics.json and writes docs/model_card.md and docs/findings_models.md from them, so the
documents always show the numbers of the last run.
"""
import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from analysis import analysis_window, clv, model_charts, propensity, targeting
from analysis.settings import ARTIFACTS_DIR, settings
from pipelines.config import DOCS_DIR, WAREHOUSE_PATH

CHARTS = {
    "clv_holdout": "clv_holdout_by_frequency.png",
    "clv_segments": "clv_by_segment.png",
    "gains": "propensity_gains.png",
    "reliability": "propensity_reliability.png",
    "shap": "shap_beeswarm.png",
    "shap_dependence": "shap_dependence_top3.png",
    "targeting": "targeting_profit.png",
}
# features that Phase 5a looked at, as they are named in the model
PHASE_5A = {"customer_state": "state", "review_score": "review score",
            "days_late": "late delivery", "is_late": "late delivery"}


def _json(obj) -> object:
    """numpy and pandas values -> plain JSON."""
    if isinstance(obj, dict):
        return {str(k): _json(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _write_json(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json(data), indent=2), encoding="utf-8")
    return path


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------- stage 1: CLV

def run_clv(con: duckdb.DuckDBPyConnection, artifacts: Path = ARTIFACTS_DIR,
            docs: Path = DOCS_DIR) -> dict:
    tx = clv.purchases(con)
    holdout, _ = clv.holdout_validation(tx)
    full_rfm = clv.rfm_table(tx, analysis_window().end)
    predictions, info = clv.predict_clv(tx)
    written = clv.write_predictions(con, predictions)
    seg = clv.clv_by_segment(con, predictions)

    total, past = float(predictions.clv_12m.sum()), float(predictions.historical_spend.sum())
    repeaters = predictions.frequency > 0
    metrics = {
        "calibration_end": str(settings()["clv"]["calibration_end"]),
        "holdout_end": str(settings()["clv"]["holdout_end"]),
        "holdout": {
            "customers": holdout.customers, "days": holdout.holdout_days,
            "actual_purchases": holdout.actual,
            "predicted_bgnbd": holdout.predicted_bgnbd,
            "predicted_naive": holdout.predicted_naive,
            "error_bgnbd_pct": (holdout.predicted_bgnbd / holdout.actual - 1) if holdout.actual
            else None,
            "error_naive_pct": (holdout.predicted_naive / holdout.actual - 1) if holdout.actual
            else None,
            "mae_per_customer_bgnbd": holdout.mae_bgnbd,
            "mae_per_customer_naive": holdout.mae_naive,
            "by_frequency": holdout.by_group.to_dict(orient="records"),
            "bgnbd_params": holdout.params,
        },
        "gamma_gamma_check": clv.spend_frequency_correlation(full_rfm),
        "full_fit": info,
        "customers": int(len(predictions)), "predictions_written": int(written),
        "total_clv_12m": total, "historical_spend": past,
        "clv_vs_historical_spend": total / past if past else None,
        "top10_share": clv.concentration(predictions, 0.10),
        "clv_from_repeat_customers_share": float(predictions.clv_12m[repeaters].sum() / total)
        if total else None,
        "repeat_customers": int(repeaters.sum()),
        "mean_p_alive_one_time_buyers": float(predictions.p_alive[~repeaters].mean()),
        "by_segment": seg.to_dict(orient="records"),
        "by_decile": clv.clv_by_decile(predictions).to_dict(orient="records"),
    }
    img = docs / "img"
    model_charts.clv_holdout(holdout.by_group, {"actual": holdout.actual,
                                                 "predicted_bgnbd": holdout.predicted_bgnbd,
                                                 "predicted_naive": holdout.predicted_naive},
                             img / CHARTS["clv_holdout"])
    model_charts.clv_by_segment(seg, total, past, img / CHARTS["clv_segments"])

    # the fitted models (pymc-marketing saves its own format: the posterior in NetCDF)
    artifacts.mkdir(parents=True, exist_ok=True)
    bgnbd, gg = clv.fit_bgnbd(full_rfm), clv.fit_gamma_gamma(full_rfm)
    bgnbd.save(str(artifacts / "clv_bgnbd.nc"))
    gg.save(str(artifacts / "clv_gamma_gamma.nc"))
    _write_json(artifacts / "clv_metrics.json", metrics)
    return metrics


# ---------- stage 2: propensity

def gains_table(y: np.ndarray, scores: dict[str, np.ndarray], steps: int = 100) -> list[dict]:
    """Share of all returners found when contacting the top x% by score, per model."""
    y = np.asarray(y)
    rows = []
    for name, s in scores.items():
        found = np.cumsum(y[np.argsort(-s, kind="stable")]) / max(y.sum(), 1)
        for k in range(steps + 1):
            share = k / steps
            idx = round(share * len(y)) - 1
            rows.append({"model": name, "share": share,
                         "returners_found": float(found[idx]) if idx >= 0 else 0.0})
    return rows


def _phase_5a_comparison(importance: pd.Series, values) -> list[dict]:
    data = pd.DataFrame(values.data, columns=values.feature_names)
    shap_df = pd.DataFrame(values.values, columns=values.feature_names)
    rank = {f: i + 1 for i, f in enumerate(importance.index)}
    rows = []
    for f, name in PHASE_5A.items():
        if f not in rank:
            continue
        x = pd.to_numeric(data[f], errors="coerce")
        if shap_df[f].abs().max() == 0:
            direction, corr = "not used by the model (another feature carries it)", None
        elif x.notna().mean() > 0.5:
            corr = float(pd.Series(x).corr(shap_df[f], method="spearman"))
            direction = ("higher -> more returns" if corr > 0.1 else
                         "higher -> fewer returns" if corr < -0.1 else "no clear direction")
        else:
            means = pd.DataFrame({"c": data[f].astype(str), "s": shap_df[f]}) \
                .groupby("c").s.agg(["mean", "size"])
            means = means[means["size"] >= 100].sort_values("mean")
            direction = (f"highest: {means.index[-1]}, lowest: {means.index[0]}"
                         if len(means) >= 2 else "too few customers per value")
            corr = None
        rows.append({"feature": f, "phase_5a_factor": name, "rank": rank[f],
                     "of": len(rank), "mean_abs_shap": float(importance[f]),
                     "direction": direction, "spearman_value_vs_shap": corr})
    return rows


def run_propensity(con: duckdb.DuckDBPyConnection, artifacts: Path = ARTIFACTS_DIR,
                   docs: Path = DOCS_DIR) -> propensity.PropensityResult:
    r = propensity.run(con)
    written = propensity.write_scores(con, r.test_scores)
    values, importance = propensity.shap_values(r)
    te = r.split.test
    lg = r.metrics["models"]["lightgbm"]
    img = docs / "img"
    model_charts.gains(te.label.to_numpy(), {
        "LightGBM": r.test_scores.score_raw.to_numpy(),
        "logistic regression": r.test_scores.score_logistic.to_numpy(),
    }, img / CHARTS["gains"])
    model_charts.reliability(propensity.reliability(te.label.to_numpy(),
                                                    r.test_scores.p_return_180d.to_numpy()),
                             lg["brier"], lg["brier_base_rate_only"], img / CHARTS["reliability"])
    model_charts.shap_beeswarm(values, img / CHARTS["shap"])
    top3 = importance.index[:3].tolist()
    model_charts.shap_dependence(values, top3, img / CHARTS["shap_dependence"])

    metrics = {**r.metrics, "predictions_written": int(written),
               "gains": gains_table(te.label.to_numpy(), {
                   "lightgbm": r.test_scores.score_raw.to_numpy(),
                   "logistic": r.test_scores.score_logistic.to_numpy()}),
               "cv_grid": r.cv_grid.to_dict(orient="records"),
               "shap_importance": importance.to_dict(), "shap_top3": top3,
               "phase_5a_comparison": _phase_5a_comparison(importance, values)}
    artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump({"logistic": r.logistic, "lightgbm": r.lgbm,
                 "lightgbm_purchase_time": r.lgbm_purchase_time, "features": propensity.FEATURES},
                artifacts / "propensity_models.joblib")
    _write_json(artifacts / "propensity_metrics.json", metrics)
    return r


# ---------- stage 3: targeting + documents

def run_targeting(con: duckdb.DuckDBPyConnection, artifacts: Path = ARTIFACTS_DIR,
                  docs: Path = DOCS_DIR) -> dict:
    scores = con.execute(
        """SELECT customer_unique_id, score_raw, returned_within_180d AS label
           FROM predictions.customer_return_propensity
           ORDER BY customer_unique_id"""  # a fixed order: tied scores then sort the same way
    ).df()
    aov = targeting.second_purchase_value(con, settings()["propensity"]["test_start"])
    curve = targeting.campaign_curve(scores, aov)
    summary = targeting.summarize(curve, aov)
    summary["scenarios"] = targeting.scenarios(scores, aov).to_dict(orient="records")
    summary["curve"] = curve.replace([np.inf, -np.inf], np.nan).to_dict(orient="records")
    model_charts.targeting(curve, summary, docs / "img" / CHARTS["targeting"])
    _write_json(artifacts / "targeting_metrics.json", summary)

    metrics = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "random_seed": settings()["random_seed"],
        "analysis_window": {k: str(v) for k, v in vars(analysis_window()).items()},
        "clv": _read_json(artifacts / "clv_metrics.json"),
        "propensity": _read_json(artifacts / "propensity_metrics.json"),
        "targeting": summary,
    }
    _write_json(artifacts / "metrics.json", metrics)
    write_model_card(metrics, docs / "model_card.md")
    write_findings(metrics, docs / "findings_models.md")
    return metrics


def run_all(con: duckdb.DuckDBPyConnection, artifacts: Path = ARTIFACTS_DIR,
            docs: Path = DOCS_DIR) -> dict:
    run_clv(con, artifacts, docs)
    run_propensity(con, artifacts, docs)
    return run_targeting(con, artifacts, docs)


# ---------- documents

def _pct(x: float, d: int = 1) -> str:
    return f"{x:.{d}%}"


def _img(name: str) -> str:
    return f"[`img/{CHARTS[name]}`](img/{CHARTS[name]})"


def findings(m: dict) -> list[str]:
    c, p, t = m["clv"], m["propensity"], m["targeting"]
    h, lg = c["holdout"], p["models"]["lightgbm"]
    lr = p["models"]["logistic"]
    ci = lg.get("ci95", {})
    out = []

    out.append(
        f"**Future repeat revenue is small: about R$ {c['total_clv_12m']:,.0f} in the next 12 "
        f"months,** {_pct(c['clv_vs_historical_spend'])} of the R$ {c['historical_spend']:,.0f} "
        f"these {c['customers']:,} customers have already spent. The top 10% by CLV hold only "
        f"{_pct(c['top10_share'], 0)} of it, so there is no small group of high-value customers "
        f"to protect. {_img('clv_segments')}\n\n"
        "*Action:* budget on new customers and on the value of their first order. A VIP or "
        "loyalty program would be built for a group that barely exists."
    )
    out.append(
        f"**The CLV model is trustworthy for volumes, a naive forecast is not.** Fitted on "
        f"purchases up to {c['calibration_end']}, BG/NBD predicted {h['predicted_bgnbd']:,.0f} "
        f"purchases for the next {h['days']} days; {h['actual_purchases']:,} happened "
        f"({h['error_bgnbd_pct']:+.0%}). Assuming everyone keeps their past rate predicted "
        f"{h['predicted_naive']:,.0f} ({h['error_naive_pct']:+.0%}). {_img('clv_holdout')}\n\n"
        "*Action:* use BG/NBD for repeat-purchase forecasts. Don't extrapolate the few repeat "
        "customers' past rate: most of them don't buy a third time."
    )
    out.append(
        f"**Who will come back is close to unpredictable from the first purchase.** On the test "
        f"cohorts (base rate {_pct(lg['base_rate'], 2)}), LightGBM reaches a PR-AUC of "
        f"{lg['pr_auc']:.4f}, {lg['pr_auc_over_base']:.2f}x the base rate, and a ROC-AUC of "
        f"{lg['roc_auc']:.3f}. Its top 10% has a lift of {lg['top10']['lift']:.2f} "
        f"(95% CI {ci.get('top10_lift', [np.nan, np.nan])[0]:.2f}-"
        f"{ci.get('top10_lift', [np.nan, np.nan])[1]:.2f}) and holds "
        f"{_pct(lg['top10']['capture'], 0)} of the returners. A plain logistic regression does "
        f"as well (ROC-AUC {lr['roc_auc']:.3f}), and LightGBM's probabilities predict no better "
        f"than the base rate (Brier {lg['brier']:.4f} vs {lg['brier_base_rate_only']:.4f}). "
        f"{_img('gains')}\n\n"
        "*Action:* do not use the score to decide about individual customers. At most it can "
        "order a list slightly better than chance."
    )

    comp = {r["feature"]: r for r in p["phase_5a_comparison"]}
    top3 = p["shap_top3"]
    lines = []
    for f in ("customer_state", "review_score", "days_late"):
        if f in comp:
            r = comp[f]
            lines.append(f"{r['phase_5a_factor']} ranks {r['rank']} of {r['of']} "
                         f"({r['direction']})")
    month_note = (" Purchase month is near the top, but the training cohorts never contain "
                  "October to December, so that part is extrapolation, not seasonality."
                  if "purchase_month" in top3 else "")
    out.append(
        f"**The model leans on what was bought and where, not on how it went.** The three "
        f"features that move the score most are {', '.join(top3)} (SHAP). Against Phase 5a: "
        f"{'; '.join(lines)}: the same directions.{month_note} The model uses delivery and "
        f"review, but leaving them out costs nothing: a model with only what is known at "
        f"checkout scores the same (ROC-AUC "
        f"{p['models']['lightgbm_purchase_time']['roc_auc']:.3f}). {_img('shap')}\n\n"
        "*Action:* if a score is used at all, use the checkout-time one: it is ready at once, "
        f"while {p['population']['test_positives_back_before_features_known']} of "
        f"{p['population']['test_positives']} test returners were back before their first "
        "order's delivery and review were known."
    )

    a, t10 = t["assumptions"], t["top10"]
    if t["profitable_shares"] is None:
        verdict = (f"**Under the stated assumptions, no coupon campaign pays, at any share.** "
                   f"With a {_pct(a['discount_rate'], 0)} discount paid by everyone who comes "
                   f"back, a {_pct(a['margin_rate'], 0)} margin and R$ {a['send_cost']:.2f} per "
                   f"coupon, the coupon would have to raise the chance of returning by "
                   f"+{t10['break_even_uplift_model']:.0%} for the top 10% by score, or "
                   f"+{t10['break_even_uplift_random']:.0%} for random customers. The assumed "
                   f"uplift is +{a['uplift']:.0%}. The model lowers the bar, but not enough; at "
                   f"+{a['uplift']:.0%} it even loses more than random (R$ "
                   f"{t10['profit_model']:,.0f} vs R$ {t10['profit_random']:,.0f} for 10%), "
                   "because it hands more discounts to people who would have come back anyway.")
    else:
        lo, hi = t["profitable_shares"]
        verdict = (f"**Under the stated assumptions, couponing the top {_pct(lo, 0)} to "
                   f"{_pct(hi, 0)} by score pays,** best at {_pct(t['best_share'], 0)} "
                   f"(R$ {t['best_profit']:,.0f}).")
    out.append(
        f"{verdict} {_img('targeting')}\n\n"
        "*Action:* no broad coupon campaign. First measure the real uplift with a small A/B test "
        "(Phase 6); only if it comes out above the break-even line is targeting worth it."
    )
    return out


def limits(m: dict) -> str:
    p = m["propensity"]
    return f"""## Limits

- **Little signal, few positives.** The test period has {p['population']['test_positives']}
  returners out of {p['population']['test']:,} customers; every metric has a wide interval.
- **MAP, not full Bayes.** The CLV models give point estimates without uncertainty bands (MCMC
  hangs on Windows with several chains).
- **BG/NBD and one-time buyers.** BG/NBD lets customers drop out only after a repeat purchase, so
  everyone who bought once has `p_alive` = 1. Read `p_alive` only for repeat customers.
- **Gamma-Gamma ignores the first basket.** Expected spend is learned from repeat purchases;
  every one-time buyer gets the same expected spend (the population average), whatever they
  spent first.
- **Time split.** Training cohorts (Jan-Sep 2017) and test cohorts (Oct 2017-Feb 2018) differ in
  season; their labels overlap in calendar time.
- **Campaign assumptions.** Margin, discount, sending cost and above all the uplift are assumptions
  (`config/models.yml`). The real uplift is unknown until it is measured (Phase 6).
- **Associations, not causes.** SHAP shows what the model uses, not what would change behaviour.
"""


def write_findings(m: dict, path: Path) -> Path:
    numbered = "\n\n".join(f"### {i}. {f}" for i, f in enumerate(findings(m), 1))
    text = f"""# Model findings: customer lifetime value and return propensity

_Generated by `python -m analysis.models_report` (also the Dagster assets of the group `models`) on
{m['generated_at'][:10]}. All numbers come from `artifacts/metrics.json`._

{numbered}

{limits(m)}"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _rows(rows: list[tuple[str, str]]) -> str:
    return "\n".join(["| | |", "|---|---|", *(f"| **{k}** | {v} |" for k, v in rows)])


def write_model_card(m: dict, path: Path) -> Path:
    c, p, t = m["clv"], m["propensity"], m["targeting"]
    h, lg, lr = c["holdout"], p["models"]["lightgbm"], p["models"]["logistic"]
    s, pop, w = p["split"], p["population"], m["analysis_window"]
    gg, ff = c["gamma_gamma_check"], c["full_fit"]
    days, ci = settings()["propensity"]["label_days"], lg.get("ci95", {})

    def ci_text(key: str) -> str:
        v = ci.get(key)
        return f" (95% CI {v[0]:.2f}-{v[1]:.2f})" if v else ""

    clv_rows = [
        ("Purpose", "Forecast repeat purchases and revenue of existing customers over the next "
                    f"{ff['horizon_months']} months."),
        ("Code / output", "`analysis/clv.py` · table `predictions.customer_clv` · "
                          "`artifacts/clv_bgnbd.nc`, `artifacts/clv_gamma_gamma.nc`"),
        ("Data", "Revenue orders in `marts.fct_orders`; a purchase is one customer on one "
                 "calendar day."),
        ("Population", f"{c['customers']:,} customers whose first purchase is between "
                       f"{w['start']} and {w['end']}."),
        ("Inputs", "frequency (repeat purchase days), recency and T in days, average repeat "
                   "purchase value."),
        ("Fit", "pymc-marketing `BetaGeoModel` and `GammaGammaModel`, MAP estimates. "
                f"Gamma-Gamma on the {c['repeat_customers']:,} repeat customers only."),
        ("Validation", f"Fit to {c['calibration_end']}, predict to {c['holdout_end']}: "
                       f"{h['predicted_bgnbd']:,.0f} purchases predicted, "
                       f"{h['actual_purchases']:,} actual ({h['error_bgnbd_pct']:+.1%}). Naive "
                       f"past-rate baseline: {h['predicted_naive']:,.0f} "
                       f"({h['error_naive_pct']:+.1%}). Mean absolute error per customer "
                       f"{h['mae_per_customer_bgnbd']:.4f} vs {h['mae_per_customer_naive']:.4f}."),
        ("Assumption check", "Gamma-Gamma needs spend independent of frequency: correlation "
                             f"{gg['pearson']:.3f} (Pearson), {gg['spearman']:.3f} (Spearman) on "
                             f"{gg['customers']:,} repeat customers."),
        ("Result", f"12-month CLV, {ff['monthly_discount_rate']:.0%} monthly discount: "
                   f"R$ {c['total_clv_12m']:,.0f} in total, "
                   f"{c['clv_vs_historical_spend']:.1%} of past spend; top 10% hold "
                   f"{c['top10_share']:.0%}."),
        ("Known limits", "No uncertainty bands (MAP). `p_alive` = 1 for every one-time buyer by "
                         "construction. One-time buyers get the average spend, not their own. "
                         "No new customers in the forecast."),
        ("Do not use for", "Promises or decisions about one customer; ranking one-time buyers "
                           "against each other (they differ only by first-purchase date); "
                           "forecasting revenue from new customers."),
    ]
    prop_rows = [
        ("Purpose", f"Rank customers by their chance of a second purchase (another day) within "
                    f"{days} days of the first."),
        ("Code / output", "`analysis/propensity.py` · table "
                          "`predictions.customer_return_propensity` (test cohorts) · "
                          "`artifacts/propensity_models.joblib`"),
        ("Data", "`marts.mart_first_purchase_features`: first purchase only (tested in dbt: no "
                 "later order is read)."),
        ("Population", f"{pop['customers']:,} customers whose first purchase is at least {days} "
                       f"days before {w['end']}, so the label is fully observed."),
        ("Features", f"{', '.join(p['features'])}. Known only after delivery: "
                     f"{', '.join(p['after_purchase_features'])}."),
        ("Split (by time)", f"Train: first purchase {s['train_first_purchase_from']} to "
                            f"{s['train_first_purchase_to']} ({pop['train']:,} customers, base "
                            f"rate {pop['train_base_rate']:.2%}). Test: "
                            f"{s['test_first_purchase_from']} to {s['test_first_purchase_to']} "
                            f"({pop['test']:,}, base rate {pop['test_base_rate']:.2%}). No "
                            "random split."),
        ("Training", "Class weights (balanced), no resampling. Logistic regression on scaled "
                     "numbers and one-hot categories. LightGBM tuned on "
                     f"{len(p['cv_grid'])} settings with {settings()['propensity']['cv_folds']}"
                     f"-fold time-series cross-validation (chosen: {p['lightgbm_params']}). "
                     "Probabilities corrected for the class weights before calibration is "
                     "measured."),
        ("Test metrics, LightGBM", f"PR-AUC {lg['pr_auc']:.4f} = {lg['pr_auc_over_base']:.2f}x "
                                   f"base rate{ci_text('pr_auc_over_base')} · ROC-AUC "
                                   f"{lg['roc_auc']:.3f}{ci_text('roc_auc')} · top 10%: lift "
                                   f"{lg['top10']['lift']:.2f}{ci_text('top10_lift')}, captures "
                                   f"{lg['top10']['capture']:.0%} · top 20%: lift "
                                   f"{lg['top20']['lift']:.2f}, captures "
                                   f"{lg['top20']['capture']:.0%} · Brier {lg['brier']:.4f} "
                                   f"(base rate alone {lg['brier_base_rate_only']:.4f})"),
        ("Test metrics, logistic", f"PR-AUC {lr['pr_auc']:.4f} = {lr['pr_auc_over_base']:.2f}x "
                                   f"· ROC-AUC {lr['roc_auc']:.3f} · top 10% lift "
                                   f"{lr['top10']['lift']:.2f} · Brier {lr['brier']:.4f}"),
        ("Explainability", f"SHAP top 3: {', '.join(p['shap_top3'])}."),
        ("Known limits", f"Very weak signal; {pop['test_positives']} positives in the test "
                         "period. Training and test cohorts differ in season (purchase month is "
                         "extrapolated). "
                         f"{pop['test_positives_back_before_features_known']} of "
                         f"{pop['test_positives']} test returners came back before delivery and "
                         "review were known."),
        ("Do not use for", "Decisions about one customer; budget or revenue forecasts from the "
                           "probabilities; claims that a feature *causes* returns."),
    ]
    a = t["assumptions"]
    text = f"""# Model card

_Generated from `artifacts/metrics.json` on {m['generated_at'][:10]}. Random seed
{m['random_seed']}: in one run the models are deterministic; rebuilding the marts can move
metrics in the 7th significant digit (DuckDB adds floating-point numbers in parallel)._

## 1. Customer lifetime value (BG/NBD + Gamma-Gamma)

{_rows(clv_rows)}

## 2. Return propensity (logistic regression and LightGBM)

{_rows(prop_rows)}

## 3. Campaign simulation

Assumptions (`config/models.yml`, not measured): discount {a['discount_rate']:.0%}, margin
{a['margin_rate']:.0%}, R$ {a['send_cost']:.2f} per coupon, uplift +{a['uplift']:.0%}. Uplift
needed to break even, top 10% by score: +{t['top10']['break_even_uplift_model']:.0%}; random
customers: +{t['top10']['break_even_uplift_random']:.0%}.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


if __name__ == "__main__":
    with duckdb.connect(str(WAREHOUSE_PATH)) as connection:
        result = run_all(connection)
    print(f"Wrote {ARTIFACTS_DIR / 'metrics.json'}, docs/model_card.md, docs/findings_models.md")
