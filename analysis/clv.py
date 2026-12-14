"""Customer lifetime value with BG/NBD (how many purchases) and Gamma-Gamma (how much per purchase).

Units: one purchase = one customer on one calendar day, time in days. For each customer:
- frequency = repeat purchase days (the first purchase doesn't count),
- recency   = days from the first to the last purchase,
- T         = days from the first purchase to the end of the observation period,
- monetary  = average value of the repeat purchases (0 without repeat).

The models are fitted with MAP (point estimates, like the classic maximum-likelihood fits).
Full MCMC sampling would add uncertainty bands, but with several chains it hangs on Windows and on
one chain it is slow; with this little repeat data the point estimates are what matters.
"""
import warnings
from dataclasses import dataclass
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from analysis import analysis_window
from analysis.settings import settings

warnings.filterwarnings("ignore", category=FutureWarning, module="pymc")
warnings.filterwarnings("ignore", category=FutureWarning, module="pymc_marketing")
# Customers whose first purchase is on the last day have T = 0; the model just learns nothing
# from them, which is right.
warnings.filterwarnings("ignore", message="T=0 is uninformative")

DAYS_PER_MONTH = 365.25 / 12


def purchases(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per customer and purchase day, for customers whose first purchase is in the
    window."""
    w = analysis_window()
    return con.execute(
        """
        WITH days AS (
            SELECT customer_unique_id AS customer_id, purchase_date AS date,
                   sum(order_value)::DOUBLE AS value
            FROM marts.fct_orders
            WHERE is_revenue_order AND purchase_date <= $end
            GROUP BY ALL
        )
        SELECT * FROM days
        WHERE customer_id IN (
            SELECT customer_id FROM days GROUP BY customer_id HAVING min(date) >= $start
        )
        ORDER BY customer_id, date
        """,
        {"start": w.start, "end": w.end},
    ).df()


def rfm_table(tx: pd.DataFrame, end: date) -> pd.DataFrame:
    """frequency / recency / T / monetary_value per customer, as of `end` (included)."""
    tx = tx[tx.date <= pd.Timestamp(end)]
    g = tx.groupby("customer_id")
    first, last = g.date.min(), g.date.max()
    out = pd.DataFrame({
        "frequency": g.date.count() - 1,
        "recency": (last - first).dt.days,
        "T": (pd.Timestamp(end) - first).dt.days,
    })
    # average of the repeat purchases: total minus the first purchase
    first_value = tx.sort_values("date").groupby("customer_id").value.first()
    repeat_total = g.value.sum() - first_value
    out["monetary_value"] = np.where(out.frequency > 0,
                                     repeat_total / out.frequency.clip(lower=1), 0)
    return out.reset_index().astype({"frequency": int, "recency": int, "T": int})


def calibration_holdout(tx: pd.DataFrame, cal_end: date, holdout_end: date) -> pd.DataFrame:
    """RFM as of cal_end, plus the purchases each customer made in the holdout period.

    Only customers whose first purchase is on or before cal_end: the others don't exist yet at
    the time of the prediction.
    """
    cal = rfm_table(tx, cal_end)
    holdout = tx[(tx.date > pd.Timestamp(cal_end)) & (tx.date <= pd.Timestamp(holdout_end))]
    cal["holdout_purchases"] = cal.customer_id.map(holdout.groupby("customer_id").size()) \
        .fillna(0).astype(int)
    return cal


def fit_bgnbd(rfm: pd.DataFrame, seed: int | None = None):
    from pymc_marketing.clv import BetaGeoModel

    model = BetaGeoModel()
    model.fit(rfm[["customer_id", "frequency", "recency", "T"]], method="map",
              random_seed=seed if seed is not None else settings()["random_seed"],
              progressbar=False)
    return model


def fit_gamma_gamma(rfm: pd.DataFrame, seed: int | None = None):
    """Fitted on customers with repeat purchases only: the others have no repeat spend to learn."""
    from pymc_marketing.clv import GammaGammaModel

    repeaters = rfm[rfm.frequency > 0][["customer_id", "frequency", "monetary_value"]]
    model = GammaGammaModel()
    model.fit(repeaters, method="map",
              random_seed=seed if seed is not None else settings()["random_seed"],
              progressbar=False)
    return model


def _values(x) -> np.ndarray:
    """Model outputs are xarray arrays with chain/draw dimensions (one each with MAP)."""
    a = np.asarray(x)
    return a.reshape(-1, a.shape[-1]).mean(axis=0) if a.ndim > 1 else a


def expected_purchases(model, rfm: pd.DataFrame, days: float) -> np.ndarray:
    return _values(model.expected_purchases(
        data=rfm[["customer_id", "frequency", "recency", "T"]], future_t=days))


def naive_purchases(rfm: pd.DataFrame, days: float) -> np.ndarray:
    """Baseline: each customer keeps repeating at their past rate (repeats per day so far)."""
    return np.where(rfm["T"] > 0, rfm.frequency / rfm["T"].clip(lower=1), 0.0) * days


@dataclass
class HoldoutResult:
    customers: int
    holdout_days: int
    actual: int
    predicted_bgnbd: float
    predicted_naive: float
    by_group: pd.DataFrame
    mae_bgnbd: float
    mae_naive: float
    params: dict


def frequency_group(freq: pd.Series) -> pd.Series:
    return pd.cut(freq, [-1, 0, 1, np.inf], labels=["0", "1", "2+"]).astype(str)


def holdout_validation(tx: pd.DataFrame) -> tuple[HoldoutResult, pd.DataFrame]:
    """Fit on the calibration period, predict the holdout period, compare with what happened."""
    cfg = settings()["clv"]
    cal = calibration_holdout(tx, cfg["calibration_end"], cfg["holdout_end"])
    days = (cfg["holdout_end"] - cfg["calibration_end"]).days
    model = fit_bgnbd(cal)
    cal["predicted_bgnbd"] = expected_purchases(model, cal, days)
    cal["predicted_naive"] = naive_purchases(cal, days)
    cal["group"] = frequency_group(cal.frequency)
    by_group = cal.groupby("group").agg(
        customers=("customer_id", "size"),
        actual=("holdout_purchases", "sum"),
        predicted_bgnbd=("predicted_bgnbd", "sum"),
        predicted_naive=("predicted_naive", "sum"),
    ).reindex(["0", "1", "2+"]).fillna(0).reset_index()
    for col in ("actual", "predicted_bgnbd", "predicted_naive"):
        by_group[f"{col}_per_customer"] = by_group[col] / by_group.customers.replace(0, np.nan)
    result = HoldoutResult(
        customers=len(cal), holdout_days=days, actual=int(cal.holdout_purchases.sum()),
        predicted_bgnbd=float(cal.predicted_bgnbd.sum()),
        predicted_naive=float(cal.predicted_naive.sum()), by_group=by_group,
        mae_bgnbd=float((cal.predicted_bgnbd - cal.holdout_purchases).abs().mean()),
        mae_naive=float((cal.predicted_naive - cal.holdout_purchases).abs().mean()),
        params=_params(model),
    )
    return result, cal


def _params(model) -> dict:
    s = model.fit_summary()
    return {k: float(v) for k, v in (s.items() if hasattr(s, "items") else [])}


def spend_frequency_correlation(rfm: pd.DataFrame) -> dict:
    """Gamma-Gamma assumes spend per purchase doesn't depend on how often a customer buys."""
    r = rfm[rfm.frequency > 0]
    return {
        "customers": int(len(r)),
        "pearson": float(r.frequency.corr(r.monetary_value)),
        "spearman": float(r.frequency.corr(r.monetary_value, method="spearman")),
    }


def predict_clv(tx: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Refit on the whole window and predict the next `horizon_months` per customer.

    clv_12m = discounted sum over the months of expected purchases x expected spend per purchase:
    revenue from FUTURE purchases of existing customers only (no new customers, no past spend).
    """
    cfg = settings()["clv"]
    end = analysis_window().end
    rfm = rfm_table(tx, end)
    bgnbd, gg = fit_bgnbd(rfm), fit_gamma_gamma(rfm)
    months, rate = cfg["horizon_months"], cfg["monthly_discount_rate"]

    spend = _values(gg.expected_customer_spend(
        data=rfm[["customer_id", "frequency", "monetary_value"]]))
    # cumulative expected purchases at the end of each month -> purchases in each month, discounted
    cumulative = np.column_stack([expected_purchases(bgnbd, rfm, m * DAYS_PER_MONTH)
                                  for m in range(1, months + 1)])
    per_month = np.diff(np.column_stack([np.zeros(len(rfm)), cumulative]), axis=1)
    discount = (1 + rate) ** -np.arange(1, months + 1)

    out = pd.DataFrame({
        "customer_unique_id": rfm.customer_id,
        "p_alive": _values(bgnbd.expected_probability_alive(
            data=rfm[["customer_id", "frequency", "recency", "T"]])),
        "expected_purchases_12m": cumulative[:, -1],
        "expected_spend": spend,
        "clv_12m": per_month @ discount * spend,
        "frequency": rfm.frequency,
        "historical_spend": tx.groupby("customer_id").value.sum().reindex(rfm.customer_id).values,
    })
    out["clv_decile"] = pd.qcut(out.clv_12m.rank(method="first"), 10, labels=False) + 1
    info = {"bgnbd": _params(bgnbd), "gamma_gamma": _params(gg), "as_of": str(end),
            "horizon_months": months, "monthly_discount_rate": rate}
    return out, info


def concentration(clv: pd.DataFrame, top: float = 0.10) -> float:
    s = clv.clv_12m.sort_values(ascending=False)
    return float(s.head(max(1, round(len(s) * top))).sum() / s.sum()) if s.sum() else 0.0


def clv_by_segment(con: duckdb.DuckDBPyConnection, clv: pd.DataFrame) -> pd.DataFrame:
    seg = con.execute("SELECT customer_unique_id, segment FROM marts.mart_customer_rfm").df()
    m = clv.merge(seg, on="customer_unique_id", how="left")
    order = con.execute("SELECT segment FROM marts.mart_rfm_segments ORDER BY segment_order") \
        .df().segment.tolist()
    g = m.groupby("segment").agg(customers=("customer_unique_id", "size"),
                                 clv_12m=("clv_12m", "sum"), avg_clv_12m=("clv_12m", "mean"),
                                 avg_p_alive=("p_alive", "mean"),
                                 historical_spend=("historical_spend", "sum"))
    g["share_of_clv"] = g.clv_12m / g.clv_12m.sum()
    return g.reindex([s for s in order if s in g.index]).reset_index()


def clv_by_decile(clv: pd.DataFrame) -> pd.DataFrame:
    """Customers, total and average 12-month CLV per decile (10 = highest), and each decile's
    share of the total."""
    g = clv.groupby("clv_decile").agg(customers=("customer_unique_id", "size"),
                                      clv_12m=("clv_12m", "sum"), avg_clv_12m=("clv_12m", "mean"),
                                      avg_p_alive=("p_alive", "mean"))
    g["share_of_clv"] = g.clv_12m / g.clv_12m.sum() if g.clv_12m.sum() else 0.0
    return g.reset_index()


def write_predictions(con: duckdb.DuckDBPyConnection, clv: pd.DataFrame) -> int:
    """predictions.customer_clv: one row per customer of the window."""
    cols = ["customer_unique_id", "p_alive", "expected_purchases_12m", "expected_spend",
            "clv_12m", "clv_decile"]
    con.register("clv_frame", clv[cols])
    con.execute("CREATE SCHEMA IF NOT EXISTS predictions")
    con.execute("CREATE OR REPLACE TABLE predictions.customer_clv AS SELECT * FROM clv_frame")
    con.unregister("clv_frame")
    return con.execute("SELECT count(*) FROM predictions.customer_clv").fetchone()[0]


