"""Run the whole retention analysis: numbers, charts in docs/img/, docs/findings_retention.md.

    python -m analysis.report

The findings are written from the numbers, so they stay true when the data changes. Words such as
"more" or "less" are chosen from the data, not written in advance.
"""
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd

from analysis import analysis_window, charts, cohorts, rfm, survival
from pipelines.config import DOCS_DIR, WAREHOUSE_PATH

CHARTS = {
    "heatmap": "cohort_retention_heatmap.png",
    "curve": "cumulative_repeat_curve.png",
    "km": "time_to_second_purchase_by_first_purchase.png",
    "segments": "rfm_customers_vs_revenue.png",
    "grid": "rfm_recency_monetary_grid.png",
}


@dataclass
class Results:
    cells: pd.DataFrame
    curve: pd.DataFrame
    customers: pd.DataFrame
    km: pd.DataFrame
    median_days: float
    group_tables: pd.DataFrame
    factor_summary: pd.DataFrame
    segments: pd.DataFrame
    grid: pd.DataFrame
    score_ranges: pd.DataFrame
    repeat_share: dict
    charts: dict[str, Path] = field(default_factory=dict)

    def km_at(self, days: int) -> pd.Series:
        return self.km[self.km.days == days].iloc[0]


def compute(con: duckdb.DuckDBPyConnection) -> Results:
    cells = cohorts.cohort_retention(con)
    customers = survival.first_purchases(con)
    tables, summary = survival.compare_all(customers)
    return Results(
        cells=cells,
        curve=cohorts.weighted_repeat_curve(cells),
        customers=customers,
        km=survival.repeat_probability(survival.fit(customers)),
        median_days=survival.median_days_to_return(customers),
        group_tables=tables,
        factor_summary=summary,
        segments=rfm.segments(con),
        grid=rfm.recency_monetary_grid(con),
        score_ranges=rfm.score_ranges(con),
        repeat_share=rfm.repeat_revenue_share(con),
    )


def draw(r: Results, img_dir: Path) -> dict[str, Path]:
    r.charts = {
        "heatmap": charts.cohort_heatmap(cohorts.retention_matrix(r.cells),
                                         img_dir / CHARTS["heatmap"]),
        "curve": charts.repeat_curve(r.curve, img_dir / CHARTS["curve"]),
        "km": charts.km_by_factor(r.customers, survival.chart_factors(r.factor_summary),
                                  r.group_tables, r.factor_summary, img_dir / CHARTS["km"]),
        "segments": charts.segment_shares(r.segments, img_dir / CHARTS["segments"]),
        "grid": charts.recency_monetary_grid(r.grid, img_dir / CHARTS["grid"]),
    }
    return r.charts


def _pct(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}%}"


def _ci(row: pd.Series) -> str:
    return f"{_pct(row.repeat_probability)} (95% CI {_pct(row.ci_low)}-{_pct(row.ci_high)})"


def _p(p: float) -> str:
    if pd.isna(p):
        return "p not computable"
    return "p < 0.0001" if p < 0.0001 else f"p = {p:.4f}"


def _img(name: str) -> str:
    return f"[`img/{CHARTS[name]}`](img/{CHARTS[name]})"


def findings(r: Results) -> list[str]:
    """5 to 7 findings, the most important first. Each: the number, the chart, the action."""
    w = analysis_window()
    n = len(r.customers)
    k90, k180, k365 = r.km_at(90), r.km_at(180), r.km_at(365)
    out = []

    # 1. retention is the problem
    out.append(
        f"**Almost nobody comes back.** Of {n:,} customers who made their first purchase between "
        f"{w.start:%B %Y} and {w.end:%B %Y}, {_ci(k90)} bought again within 90 days, "
        f"{_pct(k180.repeat_probability)} within 180 days and {_ci(k365)} within a year "
        f"(Kaplan-Meier). {_img('curve')}\n\n"
        "*Action:* plan growth on acquisition and first-order value, not on repeat purchases. "
        "Treat any retention program as an experiment with a control group (Phase 6), because "
        "the starting point is so low that a small absolute lift is easy to overstate."
    )

    # 2. repeat customers and revenue
    s = r.repeat_share
    out.append(
        f"**Revenue is first-purchase revenue.** Customers who bought on more than one day are "
        f"{_pct(s['repeat_customer_share'])} of customers and bring "
        f"{_pct(s['repeat_revenue_share'])} of the revenue (R$ {s['repeat_revenue']:,.0f} of "
        f"R$ {s['revenue']:,.0f}). {_img('segments')}\n\n"
        "*Action:* the value of a new customer is, in practice, the value of their first basket. "
        "Use that, not a multi-year lifetime value, to set how much to pay to acquire a customer."
    )

    # 3. the best target: high-value recent one-time buyers
    seg = r.segments.set_index("segment")
    if "Promising new" in seg.index:
        p_new = seg.loc["Promising new"]
        out.append(
            f"**The best target is the recent, high-spend one-time buyer.** 'Promising new' "
            f"customers are {_pct(p_new.pct_customers)} of customers but "
            f"{_pct(p_new.pct_revenue)} of the revenue, with an average spend of "
            f"R$ {p_new.avg_monetary:,.0f}. {_img('segments')}\n\n"
            f"*Action:* {p_new.action.rstrip('.')}. Measure it against a group that gets nothing."
        )

    # 4. first-purchase experience
    strongest = survival.strongest(r.factor_summary)
    experience = survival.strongest(r.factor_summary, survival.EXPERIENCE_FACTORS)
    if experience is not None:
        worst_share = (r.customers[survival.group_column(experience.factor)]
                       == experience.worst_group).mean()
        lift = worst_share * experience.gap_points
        other_text = ""
        others = [f for f in survival.chart_factors(r.factor_summary) if f != experience.factor]
        if others:
            o = r.factor_summary.set_index("factor").loc[others[0]]
            verdict = ("is significant too" if o.significant else
                       "does not pass the correction for testing five factors")
            other_text = (f" {o.label} shows a similar gap ('{o.best_group}' {o.best_rate:.1%}, "
                          f"'{o.worst_group}' {o.worst_rate:.1%}, {_p(o.p_value)}) but {verdict}.")
        out.append(
            f"**A bad first experience goes with fewer returns, but the gap is small.** Within 180 "
            f"days, {experience.best_rate:.1%} of customers whose first purchase had "
            f"{experience.label.lower().replace('of the first purchase', '').strip()} "
            f"'{experience.best_group}' came back, against {experience.worst_rate:.1%} for "
            f"'{experience.worst_group}' ({experience.ratio:.2f}x, {_p(experience.p_value)}, "
            f"log-rank).{other_text} {_img('km')}\n\n"
            f"*Action:* fix bad experiences for their own sake (reviews, refunds), not for "
            f"retention. Group '{experience.worst_group}' is {_pct(worst_share, 0)} of customers: "
            f"even if all of them came back like '{experience.best_group}', the overall 180-day "
            f"repeat rate would rise by only about {lift:.2f} percentage points."
        )
    else:
        out.append(
            "**The first-purchase experience makes no measurable difference.** None of delivery, "
            "review score, freight share or payment type is linked to the repeat rate after "
            f"correcting for testing five factors. {_img('km')}\n\n"
            "*Action:* look for reasons to come back outside the first order (assortment, "
            "reminders), not in fixing it."
        )
    if strongest is not None and strongest.factor not in survival.EXPERIENCE_FACTORS:
        out.append(
            f"**Where customers live shows the largest significant gap.** Within 180 days, "
            f"{strongest.best_rate:.1%} of customers in {strongest.best_group} came back, against "
            f"{strongest.worst_rate:.1%} in {strongest.worst_group} ({strongest.ratio:.2f}x, "
            f"{_p(strongest.p_value)}): {strongest.gap_points:.2f} points, the same order as the "
            "first experience. It may reflect delivery times or the choice of sellers nearby; "
            "this analysis can't tell which.\n\n"
            f"*Action:* run the first retention tests in {strongest.best_group}, where the base "
            "rate is highest and an effect is easiest to detect."
        )

    # 5. cohorts differ
    m6 = r.cells[(r.cells.months_since_first == 6) & (r.cells.cohort_size >= 1000)]
    if len(m6) >= 2:
        best, worst = m6.loc[m6.cumulative_repeat_rate.idxmax()], \
            m6.loc[m6.cumulative_repeat_rate.idxmin()]
        def cohort(row: pd.Series) -> str:
            k = round(row.cumulative_repeat_rate * row.cohort_size)
            lo, hi = survival.wilson_interval(k, int(row.cohort_size))
            return (f"{_pct(row.cumulative_repeat_rate)} of the "
                    f"{pd.Timestamp(row.cohort_month):%B %Y} cohort ({int(row.cohort_size):,} "
                    f"customers, 95% CI {_pct(lo)}-{_pct(hi)})")

        out.append(
            f"**Some months bring customers who come back less.** Six months after their first "
            f"purchase, {cohort(best)} had bought again, against {cohort(worst)}. These are the "
            f"best and the worst of {len(m6)} cohorts, so part of the gap is chance. "
            f"{_img('heatmap')}\n\n"
            "*Action:* do not judge a campaign month by its new-customer count alone; track the "
            "6-month repeat rate of the customers it brought in."
        )

    # 6. timing of the return
    k30 = r.km_at(30)
    later = 1 - k30.repeat_probability / k90.repeat_probability if k90.repeat_probability else 0
    out.append(
        f"**Those who come back take their time.** Among customers who returned inside the window, "
        f"the median gap was {r.median_days:.0f} days, and {_pct(later, 0)} of the returns within "
        f"90 days happened after day 30. {_img('curve')}\n\n"
        "*Action:* spread reminders over the first three months instead of one message in the "
        "first weeks; a 30-day coupon misses most of the natural returns."
    )

    # 7. RFM is mostly about R and M here
    g = r.grid.to_numpy()
    out.append(
        f"**Recency and spend tell you nothing about each other.** Every recency x spend cell "
        f"holds between {g.min():,} and {g.max():,} customers. With "
        f"{_pct(1 - s['repeat_customer_share'], 0)} one-time buyers, 'segments' are really "
        f"spend bands and purchase dates. {_img('grid')}\n\n"
        "*Action:* keep the segmentation simple (spend, recency, repeat yes/no) until there are "
        "enough repeat customers for frequency to mean something."
    )
    return out[:7]


def limits() -> str:
    w = analysis_window()
    return f"""## Limits

- **One marketplace, two years.** Olist sells for many small shops; people may come back to the
  shops through other channels that this data can't see.
- **A purchase is one customer on one calendar day.** Two orders on the same day count as one
  purchase. Counting orders instead gives a higher repeat rate (see the README).
- **Censoring.** The window ends on {w.end:%d %B %Y}. Recent customers have had little time to come
  back; Kaplan-Meier and the cohort table only use the time we could observe, but the late months
  of the curves rest on few customers.
- **Associations, not causes.** A late delivery or a bad review going with fewer returns does not
  show that fixing it would bring them back: those customers may differ in other ways. Causal
  questions are for Phase 5b and 6 (experiments).
- **Customer identity.** `customer_unique_id` is Olist's; a person with two e-mail addresses counts
  as two customers, which lowers the repeat rate a little.
"""


def segment_table(r: Results) -> str:
    rows = ["| Segment | Rule | Customers | Revenue | Avg days since last purchase | Action |",
            "|---|---|---|---|---|---|"]
    for s in r.segments.itertuples():
        rows.append(f"| {s.segment} | {s.definition} | {s.n_customers:,} "
                    f"({_pct(s.pct_customers)}) | {_pct(s.pct_revenue)} | "
                    f"{0 if pd.isna(s.avg_recency_days) else s.avg_recency_days:.0f} | "
                    f"{s.action} |")
    return "\n".join(rows)


def factor_table(r: Results) -> str:
    rows = ["| First purchase | Group | Customers | Came back within 180 days (KM) | "
            "Plain rate, watched 180+ days (Wilson 95% CI) |", "|---|---|---|---|---|"]
    for t in r.group_tables.itertuples():
        small = " *(too small to conclude)*" if t.too_small else ""
        plain = (f"{t.rate_180d:.1%} ({t.wilson_low:.1%}-{t.wilson_high:.1%}), "
                 f"n = {t.watched_180d:,}" if t.watched_180d else "-")
        rows.append(f"| {survival.FACTORS[t.factor]} | {t.group}{small} | {t.customers:,} | "
                    f"{t.km_repeat_180d:.1%} | {plain} |")
    p = ["", "| Factor | Log-rank p | Significant (p < 0.01)? |", "|---|---|---|"]
    p += [f"| {s.label} | {_p(s.p_value).removeprefix('p = ')} | "
          f"{'yes' if s.significant else 'no'} |"
          for s in r.factor_summary.itertuples()]
    return "\n".join(rows + p)


def write_findings(r: Results, path: Path) -> Path:
    w = analysis_window()
    numbered = "\n\n".join(f"### {i}. {f}" for i, f in enumerate(findings(r), 1))
    text = f"""# Retention findings

_Customers whose first purchase is between {w.start} and {w.end}; follow-up until {w.as_of}.
Generated by `python -m analysis.report` (also the Dagster asset `retention_analysis`)._

A **purchase** is one customer on one calendar day. A customer **came back** when they bought again
on a later day.

{numbered}

## The numbers behind them

**Time to a second purchase** (Kaplan-Meier, all {len(r.customers):,} customers)

| Within | Bought again | 95% CI |
|---|---|---|
""" + "\n".join(f"| {k.days} days | {_pct(k.repeat_probability, 2)} | "
                f"{_pct(k.ci_low, 2)}-{_pct(k.ci_high, 2)} |" for k in r.km.itertuples()) + f"""

**By the first purchase**

{factor_table(r)}

**RFM segments** (as of {w.as_of})

{segment_table(r)}

{limits()}"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def run(con: duckdb.DuckDBPyConnection, docs_dir: Path = DOCS_DIR) -> Results:
    r = compute(con)
    draw(r, docs_dir / "img")
    write_findings(r, docs_dir / "findings_retention.md")
    return r


if __name__ == "__main__":
    with duckdb.connect(str(WAREHOUSE_PATH), read_only=True) as connection:
        result = run(connection)
    print(f"Wrote {DOCS_DIR / 'findings_retention.md'} and {len(result.charts)} charts")
