"""Would a second-purchase coupon pay, if we send it to the customers the model ranks highest?

A simple simulation on the test period, where we know who came back on their own. For a group of
n targeted customers of whom R would have come back anyway:

    incremental purchases = uplift x R
    coupons redeemed      = R + uplift x R      (everyone who buys uses it, also those who would
                                                 have come back anyway)
    profit = uplift x R x AOV x margin  -  (1 + uplift) x R x AOV x discount  -  n x send_cost

AOV is the average value of a second purchase (from the training customers). Margin, discount,
send cost and uplift are ASSUMPTIONS from config/models.yml; the uplift is the big unknown and
Phase 6 is about measuring it. The uplift is relative: customers who were more likely to come back
gain more, which is the friendliest assumption for a targeting model.
"""
import duckdb
import numpy as np
import pandas as pd

from analysis.settings import settings


def second_purchase_value(con: duckdb.DuckDBPyConnection, before) -> float:
    """Average value of a second purchase, for customers whose first purchase is before `before`."""
    return float(con.execute(
        """WITH p AS (
               SELECT customer_unique_id, purchase_date, purchase_number,
                      sum(order_value) AS value
               FROM marts.fct_orders WHERE is_revenue_order GROUP BY ALL)
           SELECT avg(value)::DOUBLE FROM p
           WHERE purchase_number = 2 AND customer_unique_id IN (
               SELECT customer_unique_id FROM marts.mart_first_purchase_features
               WHERE first_purchase_date < $before)""",
        {"before": before},
    ).fetchone()[0] or 0.0)


def profit(n: np.ndarray, returners: np.ndarray, aov: float, uplift: float,
           cfg: dict) -> np.ndarray:
    per_returner = aov * (uplift * cfg["margin_rate"] - (1 + uplift) * cfg["discount_rate"])
    return returners * per_returner - n * cfg["send_cost"]


def break_even_uplift(n: np.ndarray, returners: np.ndarray, aov: float, cfg: dict) -> np.ndarray:
    """The uplift at which the campaign neither earns nor loses money (inf if never)."""
    m, d = cfg["margin_rate"], cfg["discount_rate"]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (n * cfg["send_cost"] / (returners * aov) + d) / (m - d)
    return np.where((returners > 0) & (m > d), u, np.inf)


def campaign_curve(scores: pd.DataFrame, aov: float, uplift: float | None = None,
                   steps: int = 100) -> pd.DataFrame:
    """Profit by share of customers targeted: top scores vs customers picked at random."""
    cfg = settings()["targeting"]
    uplift = cfg["uplift"] if uplift is None else uplift
    y = scores.sort_values("score_raw", ascending=False, kind="stable").label.to_numpy()
    total, n_all = y.sum(), len(y)
    share = np.arange(1, steps + 1) / steps
    n = np.round(share * n_all).astype(int)
    model_returners = np.array([y[:k].sum() for k in n], dtype=float)
    random_returners = share * total  # expected value of a random pick
    return pd.DataFrame({
        "share": share, "customers": n,
        "returners_model": model_returners, "returners_random": random_returners,
        "profit_model": profit(n, model_returners, aov, uplift, cfg),
        "profit_random": profit(n, random_returners, aov, uplift, cfg),
        "break_even_uplift_model": break_even_uplift(n, model_returners, aov, cfg),
        "break_even_uplift_random": break_even_uplift(n, random_returners, aov, cfg),
    })


def summarize(curve: pd.DataFrame, aov: float) -> dict:
    cfg = settings()["targeting"]
    best = curve.loc[curve.profit_model.idxmax()]
    at = {int(s * 100): curve.loc[(curve.share - s).abs().idxmin()] for s in (0.1, 0.2)}
    profitable = curve[curve.profit_model > 0]
    return {
        "assumptions": {**{k: cfg[k] for k in ("send_cost", "discount_rate", "margin_rate",
                                                 "uplift")},
                        "second_purchase_value": aov},
        "per_returner_gain": aov * (cfg["uplift"] * cfg["margin_rate"]
                                    - (1 + cfg["uplift"]) * cfg["discount_rate"]),
        "min_uplift_without_send_cost": cfg["discount_rate"]
        / (cfg["margin_rate"] - cfg["discount_rate"]),
        "best_share": float(best.share), "best_profit": float(best.profit_model),
        "profitable_shares": [float(profitable.share.min()), float(profitable.share.max())]
        if len(profitable) else None,
        **{f"top{k}": {"profit_model": float(r.profit_model),
                       "profit_random": float(r.profit_random),
                       "break_even_uplift_model": float(r.break_even_uplift_model),
                       "break_even_uplift_random": float(r.break_even_uplift_random)}
           for k, r in at.items()},
    }


def scenarios(scores: pd.DataFrame, aov: float) -> pd.DataFrame:
    """Profit at 10%, 20% and the best share for each uplift in uplift_scenarios."""
    rows = []
    for u in settings()["targeting"]["uplift_scenarios"]:
        c = campaign_curve(scores, aov, u)
        best = c.loc[c.profit_model.idxmax()]
        rows.append({"uplift": u,
                     "profit_top10_model": float(c.profit_model.iloc[9]),
                     "profit_top10_random": float(c.profit_random.iloc[9]),
                     "best_share": float(best.share), "best_profit": float(best.profit_model)})
    return pd.DataFrame(rows)
