"""Cohort retention, read from marts.mart_cohort_retention."""
import duckdb
import pandas as pd


def cohort_retention(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per cohort and month since the first purchase (censored months are not there)."""
    return con.execute(
        """SELECT cohort_month, months_since_first, cohort_size, active_customers,
                  retention_rate, cumulative_repeat_rate,
                  revenue::DOUBLE AS revenue,
                  cumulative_revenue_per_customer::DOUBLE AS cumulative_revenue_per_customer
           FROM marts.mart_cohort_retention
           WHERE is_complete
           ORDER BY cohort_month, months_since_first"""
    ).df()


def retention_matrix(cells: pd.DataFrame, value: str = "retention_rate") -> pd.DataFrame:
    """Cohorts as rows, months since the first purchase as columns. Censored cells are NaN."""
    m = cells.pivot(index="cohort_month", columns="months_since_first", values=value)
    m.index = pd.to_datetime(m.index).strftime("%Y-%m")
    return m


def weighted_repeat_curve(cells: pd.DataFrame) -> pd.DataFrame:
    """Average cumulative repeat rate per month since the first purchase, weighted by cohort size.

    Each month only uses the cohorts that have been observed that long, so the curve is not pulled
    down by young cohorts. n_cohorts and n_customers say how much data is behind each point.
    """
    c = cells.assign(repeaters=cells.cumulative_repeat_rate * cells.cohort_size)
    g = c.groupby("months_since_first").agg(
        repeaters=("repeaters", "sum"),
        n_customers=("cohort_size", "sum"),
        n_cohorts=("cohort_month", "nunique"),
    )
    g["cumulative_repeat_rate"] = g.repeaters / g.n_customers
    return g.drop(columns="repeaters").reset_index()


def monthly_retention_summary(cells: pd.DataFrame) -> pd.DataFrame:
    """Customer-weighted retention rate per month since the first purchase (0 = same month)."""
    g = cells.groupby("months_since_first").agg(
        active=("active_customers", "sum"), n_customers=("cohort_size", "sum")
    )
    g["retention_rate"] = g.active / g.n_customers
    return g.reset_index()
