"""Which lever moves revenue? A transparent what-if model on a 12-month baseline.

    revenue = new customers x first-order value + repeat revenue

All inputs come from the marts (baseline period in config/models.yml, levers) and from the causal
estimate of Part 1. The improvements themselves (+10% new customers, ...) are assumptions from the
config. Each lever's effect, over the same 12 months:

- new customers +x:      x * (new customers x first-order value + repeat revenue they bring)
- first-order value +x:  x * new customers x first-order value
- return rate +x points: x * new customers x value of a second purchase (one extra purchase each)
- late deliveries -x:    x * late first deliveries x causal effect of lateness on returning (ATT)
                         x value of a second purchase
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

from analysis.settings import settings

if TYPE_CHECKING:  # the dashboard imports this module without duckdb installed
    import duckdb

LEVERS = {
    "new_customers_pct": "More new customers",
    "first_order_value_pct": "Higher first-order value",
    "return_rate_points": "Higher 180-day return rate",
    "late_deliveries_reduction_pct": "Fewer late first deliveries",
}


@dataclass(frozen=True)
class Baseline:
    start: str
    end: str
    new_customers: int
    first_order_value: float
    first_order_revenue: float
    repeat_revenue: float
    repeat_revenue_from_new: float
    total_revenue: float
    second_purchase_value: float
    late_rate_new: float
    return_rate_180d: float

    @property
    def revenue(self) -> float:
        """The model's revenue: new customers x first-order value + repeat revenue."""
        return self.new_customers * self.first_order_value + self.repeat_revenue


def baseline(con: duckdb.DuckDBPyConnection) -> Baseline:
    cfg = settings()["levers"]
    p = {"start": cfg["baseline_start"], "end": cfg["baseline_end"]}
    row = con.execute(
        """
        WITH days AS (
            SELECT customer_unique_id, purchase_date, purchase_number,
                   sum(order_value)::DOUBLE AS value
            FROM marts.fct_orders WHERE is_revenue_order GROUP BY ALL
        ),
        firsts AS (SELECT customer_unique_id, purchase_date AS first_date FROM days
                   WHERE purchase_number = 1),
        period AS (
            SELECT d.*, f.first_date >= $start::DATE AS new_in_period
            FROM days AS d JOIN firsts AS f USING (customer_unique_id)
            WHERE d.purchase_date BETWEEN $start::DATE AND $end::DATE
        )
        SELECT
            count(*) FILTER (WHERE purchase_number = 1),
            avg(value) FILTER (WHERE purchase_number = 1),
            coalesce(sum(value) FILTER (WHERE purchase_number = 1), 0),
            coalesce(sum(value) FILTER (WHERE purchase_number > 1), 0),
            coalesce(sum(value) FILTER (WHERE purchase_number > 1 AND new_in_period), 0),
            coalesce(sum(value), 0),
            avg(value) FILTER (WHERE purchase_number = 2)
        FROM period
        """, p).fetchone()
    late = con.execute(
        """SELECT avg(is_late::INT) FROM marts.mart_first_purchase_features
           WHERE first_purchase_date BETWEEN $start::DATE AND $end::DATE
             AND is_late IS NOT NULL""", p).fetchone()[0]
    ret = con.execute(
        """WITH second AS (
               SELECT customer_unique_id, min(purchase_date) AS second_date
               FROM marts.fct_orders WHERE is_revenue_order AND purchase_number = 2 GROUP BY 1)
           SELECT avg(CASE WHEN s.second_date - f.first_purchase_date <= 180 THEN 1 ELSE 0 END)
           FROM marts.mart_first_purchase_features AS f LEFT JOIN second AS s USING
               (customer_unique_id)
           WHERE f.first_purchase_date BETWEEN $start::DATE AND $end::DATE - 180""",
        p).fetchone()[0]
    n, aov, first_rev, repeat, repeat_new, total, v2 = row
    return Baseline(cfg["baseline_start"], cfg["baseline_end"], int(n or 0), float(aov or 0),
                    float(first_rev), float(repeat), float(repeat_new), float(total),
                    float(v2 or aov or 0), float(late or 0), float(ret or 0))


def impact(b: Baseline, lever: str, x: float, late_effect: float) -> float:
    """12-month revenue change (BRL) of one lever at size x. late_effect = change in the return
    probability caused by a late first delivery (negative = late lowers returns)."""
    if lever == "new_customers_pct":
        return x * (b.new_customers * b.first_order_value + b.repeat_revenue_from_new)
    if lever == "first_order_value_pct":
        return x * b.new_customers * b.first_order_value
    if lever == "return_rate_points":
        return x * b.new_customers * b.second_purchase_value
    if lever == "late_deliveries_reduction_pct":
        fixed = x * b.new_customers * b.late_rate_new
        return fixed * (-late_effect) * b.second_purchase_value
    raise ValueError(lever)


def revenue(b: Baseline, levers: dict[str, float], late_effect: float) -> float:
    """Baseline revenue plus the effect of every lever (each applied on its own and added up)."""
    return b.revenue + sum(impact(b, k, v, late_effect) for k, v in levers.items())


def tornado(b: Baseline, late_effect: float) -> pd.DataFrame:
    """Impact of each lever at its low, plausible and high size (config), largest first."""
    cfg = settings()["levers"]
    rows = []
    for lever, label in LEVERS.items():
        r = cfg[lever]
        rows.append({"lever": lever, "label": label,
                     **{f"size_{k}": r[k] for k in ("low", "plausible", "high")},
                     **{k: impact(b, lever, r[k], late_effect)
                        for k in ("low", "plausible", "high")}})
    t = pd.DataFrame(rows)
    t["plausible_share_of_revenue"] = t.plausible / b.revenue
    return t.sort_values("plausible", ascending=False, ignore_index=True)


def sensitivity(b: Baseline, late_effect: float, late_effect_ci: list[float]) -> pd.DataFrame:
    """Each lever at its three sizes; the late-delivery lever also at both ends of the causal
    effect's confidence interval (the effect may be zero)."""
    cfg = settings()["levers"]
    rows = []
    for lever, label in LEVERS.items():
        for k in ("low", "plausible", "high"):
            size = cfg[lever][k]
            row = {"lever": label, "size": size, "impact": impact(b, lever, size, late_effect)}
            if lever == "late_deliveries_reduction_pct":
                row["impact_effect_ci_low"] = impact(b, lever, size, late_effect_ci[0])
                row["impact_effect_ci_high"] = impact(b, lever, size, late_effect_ci[1])
            rows.append(row)
    return pd.DataFrame(rows)


def size_text(lever: str, size: float) -> str:
    """'+10%', '+0.50 points' (percentage points) or '-30%'."""
    if lever == "return_rate_points":
        return f"+{size * 100:.2f} points"
    return f"-{size:.0%}" if lever == "late_deliveries_reduction_pct" else f"+{size:.0%}"


def sentences(b: Baseline, t: pd.DataFrame) -> list[str]:
    out = []
    for r in t.itertuples():
        out.append(f"{r.label} ({size_text(r.lever, r.size_plausible)}): about R$ "
                   f"{r.plausible:,.0f} "
                   f"over 12 months ({r.plausible_share_of_revenue:.1%} of baseline revenue); "
                   f"R$ {r.low:,.0f} to R$ {r.high:,.0f} across the range.")
    return out
