"""A synthetic warehouse with the tables the Phase 5b models read, and a planted signal.

Every customer makes a first purchase between 2017-01-01 and 2018-07-31. Late delivery of that
first purchase HALVES the chance of a second purchase within 180 days (base_rate vs base_rate / 2).
Some returners buy a third time, so the CLV models have repeat behaviour to learn.
"""
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

STATES = ["SP", "RJ", "MG", "RS", "PR", "BA"]
CATEGORIES = ["bed_bath_table", "health_beauty", "sports_leisure", "computers", "toys"]
PAYMENTS = ["credit_card", "boleto", "voucher", "debit_card"]
START, END = date(2017, 1, 1), date(2018, 7, 31)


def make_warehouse(path: Path, n: int = 20_000, base_rate: float = 0.10,
                   seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    ids = [f"c{i:05d}" for i in range(n)]
    first = pd.to_datetime([START + timedelta(days=int(d))
                            for d in rng.integers(0, (END - START).days + 1, n)])
    is_late = rng.random(n) < 0.3
    days_late = np.where(is_late, rng.integers(1, 15, n), -rng.integers(0, 15, n))
    p_return = np.where(is_late, base_rate / 2, base_rate)
    returns = rng.random(n) < p_return
    gap = rng.integers(1, 181, n)  # second purchase within 180 days for the returners

    features = pd.DataFrame({
        "customer_unique_id": ids,
        "first_purchase_date": first.date,
        "last_source_purchase_date": first.date,
        "features_known_at": first + pd.to_timedelta(rng.integers(3, 30, n), unit="D"),
        "order_value": rng.gamma(2.0, 70.0, n).round(2),
        "n_items": rng.integers(1, 4, n),
        "freight_share": rng.uniform(0.05, 0.4, n),
        "n_sellers": 1,
        "installments": rng.integers(1, 10, n),
        "days_to_deliver": rng.uniform(3, 30, n).round(2),
        "days_late": days_late.astype(float),
        "is_late": is_late,
        "review_score": rng.integers(1, 6, n).astype(float),
        "has_review_comment": rng.random(n) < 0.4,
        "seller_distance_km": rng.uniform(5, 3000, n).round(1),
        "purchase_month": first.month,
        "purchase_weekday": first.isocalendar().day.to_numpy(),
        "used_voucher": rng.random(n) < 0.05,
        "main_category": rng.choice(CATEGORIES, n),
        "payment_type": rng.choice(PAYMENTS, n),
        "customer_state": rng.choice(STATES, n),
    })
    # columns added later get their own generator, so the data above stays the same
    extra = np.random.default_rng(seed + 1)
    features["promised_delivery_days"] = extra.integers(10, 40, n)

    orders = [(cid, d.date(), 1, v) for cid, d, v in zip(ids, first, features.order_value,
                                                        strict=True)]
    for i in np.flatnonzero(returns):
        second = first[i] + timedelta(days=int(gap[i]))
        if second.date() <= END:
            orders.append((ids[i], second.date(), 2, float(rng.gamma(2.0, 70.0))))
            third = second + timedelta(days=int(rng.integers(20, 200)))
            if rng.random() < 0.3 and third.date() <= END:
                orders.append((ids[i], third.date(), 3, float(rng.gamma(2.0, 70.0))))
    fct = pd.DataFrame(orders, columns=["customer_unique_id", "purchase_date", "purchase_number",
                                        "order_value"])
    fct["is_revenue_order"] = True

    months = pd.DataFrame({"month_start": first.to_period("M").to_timestamp()})
    monthly = months.value_counts().rename("new_customers").reset_index()
    monthly["year_month"] = monthly.month_start.dt.strftime("%Y-%m")
    monthly["is_in_analysis_window"] = True

    segments = pd.DataFrame({"segment": ["Champions", "Promising new", "Lost"],
                             "segment_order": [1, 2, 3]})
    rfm = pd.DataFrame({"customer_unique_id": ids,
                        "segment": rng.choice(segments.segment, n)})

    with duckdb.connect(str(path)) as con:
        con.execute("CREATE SCHEMA marts")
        for name, frame in (("fct_orders", fct), ("mart_first_purchase_features", features),
                            ("mart_customer_rfm", rfm), ("mart_rfm_segments", segments),
                            ("metrics_monthly", monthly)):
            con.register("frame", frame)
            con.execute(f"CREATE TABLE marts.{name} AS SELECT * FROM frame")
            con.unregister("frame")
    return path
