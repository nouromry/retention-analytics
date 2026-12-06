"""RFM segments, read from marts.mart_customer_rfm and marts.mart_rfm_segments."""
import duckdb
import pandas as pd


def segments(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per segment, in the documented order, with its rule and action."""
    return con.execute(
        """SELECT segment, definition, action, n_customers, pct_customers,
                  revenue::DOUBLE AS revenue, pct_revenue, avg_r_score, avg_frequency,
                  avg_monetary::DOUBLE AS avg_monetary, avg_recency_days
           FROM marts.mart_rfm_segments ORDER BY segment_order"""
    ).df()


def recency_monetary_grid(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Customers per R score (rows, 5 = most recent) and M score (columns, 5 = highest spend)."""
    df = con.execute(
        """SELECT r_score, m_score, count(*) AS customers
           FROM marts.mart_customer_rfm GROUP BY ALL"""
    ).df()
    grid = df.pivot(index="r_score", columns="m_score", values="customers").fillna(0).astype(int)
    return grid.reindex(index=range(5, 0, -1), columns=range(1, 6), fill_value=0)


def score_ranges(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """What each score means in days and in money, since quintiles depend on the data."""
    recency = con.execute(
        """SELECT r_score AS score, min(recency_days) AS recency_min_days,
                  max(recency_days) AS recency_max_days
           FROM marts.mart_customer_rfm GROUP BY r_score"""
    ).df()
    monetary = con.execute(
        """SELECT m_score AS score, min(monetary)::DOUBLE AS monetary_min,
                  max(monetary)::DOUBLE AS monetary_max
           FROM marts.mart_customer_rfm GROUP BY m_score"""
    ).df()
    return recency.merge(monetary, on="score", how="outer").sort_values("score", ignore_index=True)


def repeat_revenue_share(con: duckdb.DuckDBPyConnection) -> dict:
    """How much of the revenue of window customers comes from those who bought on 2+ days."""
    total, repeat, n, n_repeat = con.execute(
        """SELECT sum(monetary)::DOUBLE, sum(monetary) FILTER (WHERE is_repeat_customer)::DOUBLE,
                  count(*), count(*) FILTER (WHERE is_repeat_customer)
           FROM marts.mart_customer_rfm"""
    ).fetchone()
    return {"customers": n, "repeat_customers": n_repeat,
            "revenue": total, "repeat_revenue": repeat or 0.0,
            "repeat_customer_share": n_repeat / n if n else 0.0,
            "repeat_revenue_share": (repeat or 0.0) / total if total else 0.0}
