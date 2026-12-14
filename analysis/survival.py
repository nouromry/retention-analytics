"""Time to the second purchase, with Kaplan-Meier (lifelines).

Each customer whose first purchase is in the analysis window is followed from that day:
- if they bought again (on another day) before the end of the window, the "event" happened and the
  duration is the number of days between the two purchases;
- if not, we don't know yet whether they will come back. The duration is the time we could watch
  them (up to as_of_date) and they are "censored". Kaplan-Meier uses them for exactly that long,
  so a customer who arrived last month doesn't count as "never came back".

These are associations with the first purchase, not causes.
"""
import math
from collections.abc import Sequence

import duckdb
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

from analysis import analysis_window

HORIZONS = (30, 90, 180, 365)
MIN_GROUP_SIZE = 500
ALPHA = 0.05

# Columns of first_purchases() that describe the first purchase, with a readable name.
FACTORS = {
    "delivery": "Delivery of the first purchase",
    "review": "Review score of the first purchase",
    "freight_share": "Freight share of the first order value",
    "payment_type": "Payment type of the first purchase",
    "state": "Customer state at the first purchase",
}
# What the business controls about the first purchase. State is where the customer lives.
EXPERIENCE_FACTORS = ("delivery", "review", "freight_share", "payment_type")


def first_purchases(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per customer of the window: follow-up time, event flag and the first purchase.

    A first purchase can be several orders on the same day; their values are added up, the delivery
    counts as late if any of them was late, and the review is the lowest score given.
    """
    w = analysis_window()
    df = con.execute(
        """
        WITH first_day AS (
            SELECT customer_unique_id,
                   min(purchase_date) AS first_purchase_date,
                   bool_or(is_late) AS any_late,
                   count(is_late) AS n_with_delivery_metrics,
                   min(review_score) AS review_score,
                   sum(freight_value) / nullif(sum(order_value), 0) AS freight_share,
                   -- from the largest order; ties to the earliest, then the smallest id
                   arg_min(main_payment_type, (-order_value, purchased_at, order_id))
                       AS payment_type,
                   arg_min(customer_state, (-order_value, purchased_at, order_id)) AS state
            FROM marts.fct_orders
            WHERE is_revenue_order AND purchase_number = 1
            GROUP BY customer_unique_id
        ),
        second_day AS (
            SELECT customer_unique_id, min(purchase_date) AS second_purchase_date
            FROM marts.fct_orders
            WHERE is_revenue_order AND purchase_number = 2 AND purchase_date <= $end
            GROUP BY customer_unique_id
        )
        SELECT f.*, s.second_purchase_date
        FROM first_day AS f
        LEFT JOIN second_day AS s USING (customer_unique_id)
        WHERE f.first_purchase_date BETWEEN $start AND $end
        """,
        {"start": w.start, "end": w.end},
    ).df()

    first = pd.to_datetime(df.first_purchase_date)
    df["event"] = df.second_purchase_date.notna()
    end = pd.to_datetime(df.second_purchase_date).fillna(pd.Timestamp(w.as_of))
    df["duration_days"] = (end - first).dt.days
    # how long we could have watched them, whatever happened
    df["followup_days"] = (pd.Timestamp(w.as_of) - first).dt.days
    df["freight_share"] = df.freight_share.astype(float)
    return add_groups(df)


def add_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the first-purchase columns into the groups that are compared."""
    out = df.copy()
    late = out.any_late.astype("boolean").fillna(False).to_numpy(dtype=bool)
    measured = (out.n_with_delivery_metrics > 0).to_numpy(dtype=bool)
    out["delivery"] = np.select(
        [late, measured], ["late", "on time"], default="not delivered or no usable dates"
    )
    out["review"] = pd.cut(out.review_score, [0, 2, 3, 5], labels=["1-2", "3", "4-5"]) \
        .astype(object).fillna("no review")

    share = out.freight_share
    cuts = share.quantile([1 / 3, 2 / 3]).tolist() if share.notna().sum() >= 3 else []
    if len(cuts) == 2 and share.min() < cuts[0] < cuts[1] < share.max():
        labels = [f"low (<{cuts[0]:.0%})", f"middle ({cuts[0]:.0%}-{cuts[1]:.0%})",
                  f"high (>{cuts[1]:.0%})"]
        out["freight_share_group"] = pd.cut(share, [-np.inf, *cuts, np.inf],
                                            labels=labels).astype(object)
    else:  # too few different values to make three groups
        out["freight_share_group"] = "all"
    out["freight_share_group"] = out.freight_share_group.fillna("unknown")

    out["payment_type"] = out.payment_type.fillna("unknown")
    top5 = out.state.value_counts().index[:5]
    out["state"] = out.state.where(out.state.isin(top5), "other").fillna("other")
    return out


def group_column(factor: str) -> str:
    return "freight_share_group" if factor == "freight_share" else factor


def fit(df: pd.DataFrame, label: str = "all customers") -> KaplanMeierFitter:
    return KaplanMeierFitter(label=label).fit(df.duration_days, event_observed=df.event)


def repeat_probability(kmf: KaplanMeierFitter, days: Sequence[int] = HORIZONS) -> pd.DataFrame:
    """Probability of a second purchase within each number of days, with its 95% interval.

    That is 1 - survival. The interval is lifelines' (exponential Greenwood), read at the last
    event time on or before each day, like the curve itself.
    """
    ci = kmf.confidence_interval_survival_function_
    rows = []
    for d in days:
        s = float(kmf.survival_function_at_times(d).iloc[0])
        at = ci.loc[:d].iloc[-1]
        lower_s, upper_s = at.iloc[0], at.iloc[1]
        rows.append({"days": d, "repeat_probability": 1 - s,
                     "ci_low": 1 - upper_s, "ci_high": 1 - lower_s})
    return pd.DataFrame(rows)


def median_days_to_return(df: pd.DataFrame) -> float:
    """Median days to the second purchase, among those who came back inside the window.

    Not the Kaplan-Meier median: fewer than half the customers ever return, so that is undefined.
    Recent customers can only have come back quickly, so this leans short.
    """
    return float(df.loc[df.event, "duration_days"].median())


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a proportion. Better than p +/- 1.96 SE when p is near 0."""
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def compare(df: pd.DataFrame, factor: str, days: int = 180) -> tuple[pd.DataFrame, float]:
    """Kaplan-Meier repeat probability at `days` per group, and the log-rank p-value.

    The table also has the plain share who came back within `days`, with a Wilson interval. That
    one only uses customers watched for at least `days` (first purchase early enough), because a
    simple proportion can't handle censoring. Groups under MIN_GROUP_SIZE are flagged.
    """
    col = group_column(factor)
    # Selected on the first purchase date only. Keeping everyone who has already come back would
    # add the quick returners of recent months without their peers who didn't, and push rates up.
    watched = df[df.followup_days >= days]
    rows = []
    for group, g in df.groupby(col, sort=True):
        km = repeat_probability(fit(g, str(group)), [days]).iloc[0]
        w = watched[watched[col] == group]
        k = int((w.event & w.duration_days.le(days)).sum())
        lo, hi = wilson_interval(k, len(w))
        rows.append({
            "factor": factor, "group": group, "customers": len(g),
            f"km_repeat_{days}d": km.repeat_probability,
            "km_ci_low": km.ci_low, "km_ci_high": km.ci_high,
            f"watched_{days}d": len(w), f"returned_{days}d": k,
            f"rate_{days}d": k / len(w) if len(w) else math.nan,
            "wilson_low": lo, "wilson_high": hi,
            "too_small": len(g) < MIN_GROUP_SIZE,
        })
    table = pd.DataFrame(rows)
    if df[col].nunique() < 2:
        return table, math.nan
    test = multivariate_logrank_test(df.duration_days, df[col], df.event)
    return table, float(test.p_value)


def compare_all(df: pd.DataFrame, days: int = 180) -> tuple[pd.DataFrame, pd.DataFrame]:
    """compare() for every factor, plus one summary row per factor.

    The effect size is the gap in Kaplan-Meier repeat probability at `days` between the best and the
    worst group, using only groups big enough to conclude. Five factors are tested, so a factor only
    counts as significant below ALPHA / 5 (Bonferroni).
    """
    tables, summary = [], []
    for factor in FACTORS:
        table, p = compare(df, factor, days)
        tables.append(table)
        # with no group big enough (small test data), describe all of them anyway
        big = table[~table.too_small] if (~table.too_small).any() else table
        col = f"km_repeat_{days}d"
        best, worst = big.loc[big[col].idxmax()], big.loc[big[col].idxmin()]
        summary.append({
            "factor": factor, "label": FACTORS[factor], "p_value": p,
            "best_group": best.group, "best_rate": best[col],
            "worst_group": worst.group, "worst_rate": worst[col],
            "gap_points": 100 * (best[col] - worst[col]),
            "ratio": best[col] / worst[col] if worst[col] > 0 else math.inf,
        })
    summary_df = pd.DataFrame(summary)
    summary_df["significant"] = summary_df.p_value < ALPHA / len(FACTORS)
    summary_df = summary_df.sort_values(["significant", "gap_points"], ascending=False)
    return pd.concat(tables, ignore_index=True), summary_df.reset_index(drop=True)


def strongest(summary: pd.DataFrame, factors: Sequence[str] = tuple(FACTORS)) -> pd.Series | None:
    """The significant factor with the largest gap, or None when no factor is significant."""
    s = summary[summary.factor.isin(factors) & summary.significant]
    return s.iloc[0] if len(s) else None


def chart_factors(summary: pd.DataFrame, n: int = 2) -> list[str]:
    """The experience factors to draw: the ones with the smallest p-values."""
    s = summary[summary.factor.isin(EXPERIENCE_FACTORS)].sort_values("p_value")
    return s.factor.head(n).tolist()
