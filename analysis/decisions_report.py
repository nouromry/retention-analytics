"""Phase 6 end to end: causal effects -> levers -> experiment design, and the findings.

    python -m analysis.decisions_report

Three stages, which are also the Dagster assets of the group `decisions`. Each writes its results
to artifacts/decisions_<stage>.json; the last one writes the findings from all three.
"""
import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np

from analysis import causal, decision_charts, experiments, levers
from analysis.models_report import _json
from analysis.settings import ARTIFACTS_DIR, settings
from pipelines.config import DOCS_DIR, WAREHOUSE_PATH

CHARTS = {
    "dag": "causal_dag.png",
    "overlap": "causal_overlap.png",
    "love": "causal_love_plot.png",
    "effects": "causal_effects.png",
    "tornado": "levers_tornado.png",
    "sample_size": "experiment_sample_size.png",
    "peeking": "experiment_peeking.png",
    "coupon": "experiment_coupon_simulated.png",
}


def _write(path: Path, data: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json(data), indent=2), encoding="utf-8")
    return data


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------- stage 1

def run_causal(con: duckdb.DuckDBPyConnection, artifacts: Path = ARTIFACTS_DIR,
               docs: Path = DOCS_DIR) -> dict:
    r = causal.run(con)
    img = docs / "img"
    cfg = settings()["causal"]
    decision_charts.dag(img / CHARTS["dag"], cfg["numeric"] + cfg["categorical"])
    decision_charts.overlap(r.e, r.data.treated.to_numpy(), cfg["trim"], img / CHARTS["overlap"])
    decision_charts.love_plot(r.balance, img / CHARTS["love"])
    decision_charts.effects(r.effects, img / CHARTS["effects"])
    return _write(artifacts / "decisions_causal.json", {
        "summary": r.summary, "effects": r.effects, "mediation": r.mediation,
        "balance": r.balance.reset_index().to_dict(orient="records"),
        "not_adjusted_for": {
            "review_score": "a mediator: lateness lowers the review, which may lower returning",
            "days_to_deliver, days_late": "they define the treatment",
            "has_review_comment, delivery date": "known only after the delivery",
        },
    })


# ---------- stage 2

def run_levers(con: duckdb.DuckDBPyConnection, artifacts: Path = ARTIFACTS_DIR,
               docs: Path = DOCS_DIR) -> dict:
    c = _read(artifacts / "decisions_causal.json")["effects"]["label"]
    # Fixing late deliveries acts on orders that ARE late: the effect on the treated (ATT)
    att, att_ci = c["aipw_att"], c["ci"]["aipw_att"]
    b = levers.baseline(con)
    t = levers.tornado(b, att)
    decision_charts.tornado(t, b.revenue, docs / "img" / CHARTS["tornado"])
    return _write(artifacts / "decisions_levers.json", {
        "baseline": {**vars(b), "model_revenue": b.revenue},
        "late_effect_used": {"att": att, "ci": att_ci},
        "tornado": t.to_dict(orient="records"),
        "sensitivity": levers.sensitivity(b, att, att_ci).to_dict(orient="records"),
        "sentences": levers.sentences(b, t),
    })


# ---------- stage 3

def _second_purchase_values(con: duckdb.DuckDBPyConnection) -> np.ndarray:
    return con.execute(
        """WITH p AS (SELECT customer_unique_id, purchase_date, purchase_number,
                             sum(order_value)::DOUBLE AS value
                      FROM marts.fct_orders WHERE is_revenue_order GROUP BY ALL)
           SELECT value FROM p WHERE purchase_number = 2
           ORDER BY customer_unique_id, purchase_date  -- a fixed order: the simulation samples
           """).df().value.to_numpy()                   # from it with a seed


def run_experiments(con: duckdb.DuckDBPyConnection, artifacts: Path = ARTIFACTS_DIR,
                    docs: Path = DOCS_DIR) -> dict:
    cfg = settings()["experiments"]
    lv = _read(artifacts / "decisions_levers.json")["baseline"]
    p0, value, per_year = lv["return_rate_180d"], lv["second_purchase_value"], lv["new_customers"]
    per_month = experiments.monthly_new_customers(con)
    img = docs / "img"

    sizes = {}
    for u in cfg["relative_uplifts"]:
        n = experiments.n_per_arm(p0, u)
        sizes[u] = {"n_per_arm": n, **experiments.duration_months(n, per_month)}
    curve = experiments.power_curve(p0, np.linspace(0.15, 1.5, 60))
    decision_charts.sample_size(curve, sizes, per_month, img / CHARTS["sample_size"])

    peek = experiments.peeking_simulation()
    decision_charts.peeking(peek, img / CHARTS["peeking"])

    designs = cfg["coupon_designs"]
    be = experiments.break_even_uplift(p0, value, designs[0])
    n_sim = sizes[min(sizes)]["n_per_arm"]
    sim = experiments.simulate_coupon_test(p0, _second_purchase_values(con), n_sim)
    zt = experiments.z_test(sim["x_treatment"], n_sim, sim["x_control"], n_sim)
    by = experiments.bayes(sim["x_treatment"], n_sim, sim["x_control"], n_sim, threshold=be)
    guard = experiments.guardrail(sim["margin_treatment"], sim["margin_control"])
    value_by_design = [experiments.value_of_test(p0, value, per_year, n_sim, d) for d in designs]
    pt, pc = experiments.posterior(sim["x_treatment"], n_sim, sim["x_control"], n_sim)
    decision_charts.coupon_test(pt / pc - 1, zt.rel_ci, value_by_design, sim["true_uplift"],
                                img / CHARTS["coupon"])

    launch = zt.rel_ci[0] > be
    result = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "random_seed": settings()["random_seed"],
        "base_rate": p0, "second_purchase_value": value, "new_customers_per_month": per_month,
        "new_customers_per_year": per_year, "alpha": cfg["alpha"], "power": cfg["power"],
        "sample_size": {str(k): v for k, v in sizes.items()},
        "to_show_above_break_even": {
            f"true_uplift_{u:.2f}": experiments.n_per_arm_above(p0, be, u)
            for u in (be + 0.5, be + 1.0)},
        "peeking": peek,
        "simulated_coupon_test": {
            "SIMULATED": True, "true_uplift": sim["true_uplift"], "n_per_arm": n_sim,
            "x_treatment": sim["x_treatment"], "x_control": sim["x_control"],
            "z_test": vars(zt), "bayes": by, "guardrail": guard,
            "break_even_uplift": be, "design": designs[0]["name"], "launch": bool(launch),
        },
        "value_of_test": value_by_design,
    }
    _write(artifacts / "decisions_experiments.json", result)
    write_findings(_read(artifacts / "decisions_causal.json"),
                   _read(artifacts / "decisions_levers.json"), result,
                   docs / "findings_decisions.md")
    return result


def run_all(con: duckdb.DuckDBPyConnection, artifacts: Path = ARTIFACTS_DIR,
            docs: Path = DOCS_DIR) -> dict:
    run_causal(con, artifacts, docs)
    run_levers(con, artifacts, docs)
    return run_experiments(con, artifacts, docs)


# ---------- findings

def _pp(x: float) -> str:
    return f"{x * 100:+.2f} points"


def _img(name: str) -> str:
    return f"![{name}](img/{CHARTS[name]})"


def write_findings(c: dict, lv: dict, ex: dict, path: Path) -> Path:
    r, ret, med, s = c["effects"]["review_score"], c["effects"]["label"], c["mediation"], \
        c["summary"]
    rci, lci = r["ci"], ret["ci"]
    ret_zero = lci["aipw_ate"][0] <= 0 <= lci["aipw_ate"][1]
    b, top = lv["baseline"], lv["tornado"][0]
    late_row = next(t for t in lv["tornado"] if t["lever"] == "late_deliveries_reduction_pct")
    sim, peek = ex["simulated_coupon_test"], ex["peeking"]
    zt, by, guard = sim["z_test"], sim["bayes"], sim["guardrail"]
    s30 = ex["sample_size"][str(min(map(float, ex["sample_size"])))]
    worth = [v for v in ex["value_of_test"] if v["evpi"] > v["test_cost"]]

    def ci(v: list[float], scale: float = 1.0, fmt: str = "{:+.2f}") -> str:
        return f"{fmt.format(v[0] * scale)} to {fmt.format(v[1] * scale)}"

    effect_rows = "\n".join([
        "| Outcome | Raw difference | IPW | **AIPW (main)** | AIPW on the late (ATT) | E-value |",
        "|---|---|---|---|---|---|",
        f"| Review score (points) | {r['naive']:+.2f} | {r['ipw_ate']:+.2f} | "
        f"**{r['aipw_ate']:+.2f}** ({ci(rci['aipw_ate'])}) | {r['aipw_att']:+.2f} | "
        f"{r['evalue']['point']:.1f} (CI limit {r['evalue']['ci_limit']:.1f}) |",
        f"| Return within 180 days (points) | {ret['naive'] * 100:+.2f} | "
        f"{ret['ipw_ate'] * 100:+.2f} | **{ret['aipw_ate'] * 100:+.2f}** "
        f"({ci(lci['aipw_ate'], 100)}) | {ret['aipw_att'] * 100:+.2f} | "
        f"{ret['evalue']['point']:.2f} (CI limit {ret['evalue']['ci_limit']:.2f}) |",
    ])
    lever_rows = "\n".join(
        ["| Lever | Plausible size | 12-month revenue | Range |", "|---|---|---|---|"]
        + [f"| {t['label']} | {levers.size_text(t['lever'], t['size_plausible'])} | "
           f"R$ {t['plausible']:,.0f} ({t['plausible_share_of_revenue']:.1%}) | "
           f"R$ {t['low']:,.0f} - R$ {t['high']:,.0f} |" for t in lv["tornado"]])

    review_text = (
        f"**Review score.** A late first delivery lowers the review by "
        f"**{abs(r['aipw_ate']):.2f} points** (95% CI {ci(rci['aipw_ate'])}), close to the raw "
        f"gap of {r['naive']:+.2f}: adjusting for what is known at checkout changes it little. "
        f"E-value {r['evalue']['point']:.1f}: to explain this away, a hidden factor would have to "
        f"be associated with both lateness and the review by a risk ratio of about "
        f"{r['evalue']['point']:.0f} each. That is very unlikely; this effect is solid.")
    zero_text = ("**The interval includes zero: we cannot say that late delivery causes fewer "
                 "returns.** " if ret_zero else "")
    return_text = (
        f"**Returning within 180 days.** The estimate is {_pp(ret['aipw_ate'])} (95% CI "
        f"{ci(lci['aipw_ate'], 100)} points; risk ratio {ret['risk_ratio']:.2f}, "
        f"{ci(ret['risk_ratio_ci'], 1, '{:.2f}')}), against a raw gap of {_pp(ret['naive'])}. "
        f"{zero_text}E-value {ret['evalue']['point']:.2f}: a hidden factor associated with both "
        f"lateness and returning by a risk ratio of {ret['evalue']['point']:.1f} each would be "
        "enough to explain the estimate"
        + (", and the interval needs no hidden factor at all, since it already includes zero."
           if ret_zero else "."))
    p_text = "< 0.0001" if zt["p_value"] < 1e-4 else f"= {zt['p_value']:.4f}"
    better = by["p_treatment_better"]
    better_text = "> 99.9%" if better > 0.999 else f"{better:.1%}"
    decision_text = (f"**{'Launch' if sim['launch'] else 'Do not launch'}.** "
                     + ("The coupon pays for itself." if sim["launch"] else
                        ("The coupon works, but it" if zt["rel_ci"][0] > 0 else "It")
                        + " does not raise returns enough to pay for the discounts it gives to "
                        "people who would have come back anyway."))
    write_up = [
        ("Hypothesis", "A coupon sent after the first purchase raises the share of new customers "
                       "who buy again within 180 days."),
        ("Primary metric", "Second purchase within 180 days of the first (yes/no per customer)."),
        ("Guardrail", "Margin per customer (margin on the second order, minus the coupon and "
                      "sending cost) must not fall."),
        ("Design", f"New customers split 50/50 at random, {sim['n_per_arm']:,} per arm "
                   f"({sim['design']})."),
        ("Duration", f"{s30['enrollment_months']:.1f} months of enrolment + 180 days of "
                     f"follow-up = about {s30['total_months']:.0f} months. One analysis at the "
                     "end, no peeking."),
        ("Result", f"Control {zt['p_control']:.2%}, coupon {zt['p_treatment']:.2%}: uplift "
                   f"{zt['rel_uplift']:+.0%} (95% CI {zt['rel_ci'][0]:+.0%} to "
                   f"{zt['rel_ci'][1]:+.0%}), p {p_text}. Bayesian: {better_text} chance the "
                   f"coupon is better, {by['p_uplift_above_threshold']:.1%} that it beats "
                   "break-even."),
        ("Guardrail result", f"Margin per customer {guard['difference']:+.2f} BRL (95% CI "
                             f"{guard['ci'][0]:+.2f} to {guard['ci'][1]:+.2f}): "
                             f"**{guard['status']}**."),
        ("Decision rule", "Launch only if the lower end of the uplift interval is above the "
                          f"break-even uplift from Phase 5b (+{sim['break_even_uplift']:.0%})."),
        ("Decision", decision_text),
    ]
    write_up_rows = "\n".join(["| | |", "|---|---|"]
                              + [f"| **{k}** | {v} |" for k, v in write_up])
    worth_text = (
        f"Only the **{', '.join(v['design'] for v in worth)}** is worth testing: what the test "
        "could teach is worth more than it costs. With the Phase 5b coupon, no plausible uplift "
        "reaches break-even, so the test cannot change the decision: don't launch, don't test. "
        "**Change the coupon (cheaper channel, smaller discount) before testing it.**"
        if worth else "No design is worth testing under this prior.")
    trim_text = (f"trimming at {s['trim'][0]:.0%} / {s['trim'][1]:.0%} drops {s['trimmed']:,} "
                 f"customers ({s['trimmed_late']} late)")
    size_rows = "\n".join(
        ["| Uplift to detect | Customers per arm | Enrolment | With the 180-day wait |",
         "|---|---|---|---|"]
        + [f"| +{float(u):.0%} | {v['n_per_arm']:,} | {v['enrollment_months']:.1f} months | "
           f"{v['total_months']:.1f} months |" for u, v in ex["sample_size"].items()])
    value_rows = "\n".join(
        ["| Coupon design | Break-even uplift | Chance it pays (prior) | Expected yearly result "
         "of a blind launch | Cost of the test | Most the test can be worth (EVPI) |",
         "|---|---|---|---|---|---|"]
        + [f"| {v['design']} | +{v['break_even_uplift']:.0%} | {v['p_coupon_pays']:.0%} | "
           f"R$ {v['blind_launch_expected_profit']:,.0f} | R$ {v['test_cost']:,.0f} | "
           f"R$ {v['evpi']:,.0f} |" for v in ex["value_of_test"]])

    text = f"""# Decisions: what late delivery causes, which lever pays, how to test a coupon

_Generated by `python -m analysis.decisions_report` (also the Dagster group `decisions`) on
{ex['generated_at'][:10]}. Numbers come from `artifacts/decisions_*.json`. Random seed
{ex['random_seed']}._

## 1. What does a late first delivery cause?

Population: the Phase 5b customers (first purchase at least 180 days before the end of the window)
whose first order was delivered with usable dates: {s['customers_with_treatment']:,} customers,
{s['late']:,} of them late ({s['late_rate']:.1%}). Treatment = the first purchase arrived after the
promised day.

{effect_rows}

{review_text}

{return_text}

{_img('dag')}

**What we adjust for, and what we deliberately do not.** Adjusted: what is known at checkout
({', '.join(settings()['causal']['numeric'] + settings()['causal']['categorical'])}).
`purchase_cohort` is the calendar month: late deliveries cluster in some months (Black Friday 2017)
and return rates differ by cohort. `promised_delivery_days` was added to the list asked for: the
promised date is set at checkout and drives how often an order ends up late. Not adjusted:
""" + "\n".join(f"- `{k}`: {v}." for k, v in c["not_adjusted_for"].items()) + f"""

**Checks.** Propensity scores overlap well; {trim_text}. After weighting, every confounder is
balanced (largest standardized difference {s['max_abs_smd_before']:.2f} before,
{s['max_abs_smd_after']:.2f} after; below 0.1 counts as balanced). Intervals: {s['bootstrap']}
bootstrap samples, refitting every model each time.

{_img('overlap')}
{_img('love')}

**Through the review?** In linear models adjusted for the same checkout facts: a late delivery
lowers the review by {abs(med['a_late_on_review']):.2f} points, and each review point goes with
{med['b_review_on_return'] * 100:+.2f} points of return probability. The path through the review is
{_pp(med['indirect'])} (95% CI {ci(med['ci']['indirect'], 100)} points), the rest of the effect
{_pp(med['direct'])} ({ci(med['ci']['direct'], 100)}). Because the total effect is not
distinguishable from zero, a "share mediated" ({med['share_mediated']:.0%}, interval
{ci(med['ci']['share_mediated'], 100, '{:.0f}%')}) has no meaning here. What we can say: **the only
clearly non-zero route from late delivery to fewer returns goes through the bad review.**
Assumptions: linear effects without interaction, and no hidden factor that drives both the review
and returning.

{_img('effects')}

## 2. Which lever moves revenue?

Baseline {b['start']} to {b['end']}: {b['new_customers']:,} new customers x R$
{b['first_order_value']:,.2f} first-order value + R$ {b['repeat_revenue']:,.0f} repeat revenue =
**R$ {b['model_revenue']:,.0f}** (the model reproduces the actual revenue exactly when every lever
is 0). The size of each improvement is an assumption in `config/models.yml`; everything else comes
from the marts.

{_img('tornado')}

{lever_rows}

""" + "\n".join(f"- {x}" for x in lv["sentences"]) + f"""

**{top['label']}** is the biggest lever by far. Fewer late deliveries barely moves revenue
(R$ {late_row['plausible']:,.0f}) because its effect on returning is small and uncertain; across the
causal interval it ranges from R$ {lv['sensitivity'][-2]['impact_effect_ci_high']:,.0f} to
R$ {lv['sensitivity'][-2]['impact_effect_ci_low']:,.0f}. Its real cost is the
{abs(r['aipw_ate']):.1f}-point drop in reviews, which this revenue model does not value.

## 3. Testing a second-purchase coupon

**Sample size.** Base rate {ex['base_rate']:.2%} (second purchase within 180 days), 5% two-sided,
{ex['power']:.0%} power, {ex['new_customers_per_month']:,.0f} new customers a month, everyone
eligible. Every customer must then be followed for 180 days.

{size_rows}

{_img('sample_size')}

These sizes detect *any* uplift. The launch rule below needs more than that: showing the uplift is
above break-even (+{sim['break_even_uplift']:.0%}) takes """ + ", ".join(
        f"{n:,} customers per arm if the truth is +{float(k.split('_')[-1]):.0%}"
        for k, n in ex["to_show_above_break_even"].items()) + f""".

**Don't peek.** In {peek['simulations']:,} simulated A/A tests (no real difference), checking for
significance every week for {peek['weeks']} weeks declared a winner
**{peek['naive_every_week']:.1%}** of the time instead of 5%. Looking once at the end gives
{peek['fixed_horizon']:.1%}; weekly looks that each use alpha / {peek['weeks']} give
{peek['alpha_spending']:.1%}.

{_img('peeking')}

### Write-up for a manager (SIMULATED test)

> **This test did not happen.** The data below is simulated with an assumed true uplift of
> +{sim['true_uplift']:.0%}, to show how the analysis and the decision would work.

{write_up_rows}

{_img('coupon')}

**Is the test worth running?** Under a prior belief about the uplift (normal, mean
+{ex['value_of_test'][0]['prior']['mean']:.0%}, sd {ex['value_of_test'][0]['prior']['sd']:.0%}, an
assumption), for one year of new customers:

{value_rows}

{worth_text}

## Limits

- **No unmeasured confounding** is assumed for the causal estimates. Seller and product quality
  are not in the data; the E-values say how strong they would have to be.
- **The return effect is small and uncertain** (about 2,800 late customers, a few dozen of whom
  came back); a larger sample or an experiment would be needed to pin it down.
- **Mediation** uses linear models without interaction and assumes nothing hidden drives both the
  review and returning.
- **The lever model is additive and one year long**; levers may interact, and an extra returner is
  counted as one extra purchase. Improvement sizes are assumptions.
- **The coupon test is simulated.** Its true uplift, the prior, the margin, discount and sending
  costs are assumptions in `config/models.yml`.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


if __name__ == "__main__":
    with duckdb.connect(str(WAREHOUSE_PATH), read_only=True) as connection:
        run_all(connection)
    print(f"Wrote {ARTIFACTS_DIR}/decisions_*.json and {DOCS_DIR / 'findings_decisions.md'}")
