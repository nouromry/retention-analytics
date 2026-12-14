"""About the data: where the numbers come from, how they are checked, and their limits."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]

import pandas as pd
import streamlit as st
import ui
from data_access import load_all

ui.page("About the data", "🔎")
ROOT = Path(__file__).resolve().parents[2]

WARNINGS = {
    "Products without a category": "Some products have no category in the source; they are shown "
                                   "as 'unknown'.",
    "Products that keep their Portuguese category": "Two categories have no English name; the "
                                                    "Portuguese one is kept.",
    "Customers whose zip prefix has no usable point": "A few zip codes have no map position, so "
                                                     "no distance can be computed for them.",
    "Sellers whose zip prefix has no usable point": "Same for a few sellers.",
    "Revenue orders where the payments differ": "Payments sometimes differ from the order value "
                                                "(e.g. installment interest); revenue uses the "
                                                "order value.",
    "Orders with impossible or missing dates": "A handful of orders say 'delivered' without a "
                                               "delivery date; they are left out of delivery "
                                               "times.",
}

dq = load_all("data_quality_summary", "data_quality_tests")
if dq:
    counts = dq["data_quality_summary"].set_index("status").tests
    total = int(counts.sum())
    ui.so_what(
        f"Every number comes from a tested pipeline: {int(counts.get('pass', 0))} of {total} "
        f"automatic data checks pass, and the {int(counts.get('warn', 0))} warnings are known "
        "gaps in the source data that the analysis handles.")

st.subheader("How the data flows")
graph = ROOT / "docs" / "img" / "asset_graph.png"
if graph.exists():
    left, right = st.columns([1.35, 1], gap="large")
    left.image(str(graph), width="stretch")
    left.caption("The pipeline in Dagster: each box is a group of steps, the number is how many; "
                 "green = built without errors.")
    right.markdown(
        "The pipeline (Dagster) rebuilds everything in order, from the source files to this "
        "dashboard, and runs every data check on the way:\n\n"
        "- **raw**: the 9 CSV files of the Olist dataset, loaded as they are.\n"
        "- **staging**: one cleaned table per file (types, duplicates, text).\n"
        "- **seeds**: the rules of the customer segments.\n"
        "- **intermediate**: orders joined with items, payments, reviews and deliveries.\n"
        "- **marts**: the tables every number comes from: orders, customers, months, "
        "cohorts, segments.\n"
        "- **models**: lifetime value and the chance of coming back.\n"
        "- **analysis**, **reports**, **decisions**: retention curves, data-quality report, "
        "causal effects, levers, experiment design.\n"
        "- **app**: the small summary files this dashboard reads; it recomputes no metric.")
else:
    st.info("The pipeline diagram (`docs/img/asset_graph.png`) isn't there yet.", icon="ℹ️")

st.subheader("Data checks")
if dq:
    a, b, c = st.columns(3)
    a.metric("Checks", f"{total}")
    b.metric("Passed", f"{int(counts.get('pass', 0))}")
    c.metric("Known warnings", f"{int(counts.get('warn', 0))}")
    tests = dq["data_quality_tests"]
    warn = tests[tests.status == "warn"]
    rows = []
    for t in warn.itertuples():
        plain = next((v for k, v in WARNINGS.items() if t.description.startswith(k)),
                     t.description)
        rows.append({"What": t.description.rstrip("."), "Rows affected": f"{t.failing_rows:,}",
                     "What it means": plain})
    ui.table(pd.DataFrame(rows))
    st.caption("Each warning has a limit: if the problem grows past it, the pipeline stops "
               "instead of warning. Failed checks would show here too.")
    failed = tests[tests.status.isin(["fail", "skipped"])]
    if len(failed):
        st.error(f"{len(failed)} checks did not pass in the last run.", icon="❌")

st.subheader("Definitions")
ui.table(pd.DataFrame([
    ("Customer", "One person (Olist's customer_unique_id). Olist creates a new customer id for "
                 "every order, so ids can't count people."),
    ("Purchase", "One customer on one calendar day. Several orders the same day (a basket split "
                 "between sellers) are one purchase."),
    ("Came back / returned", "Bought again on a later day; '180-day return rate' = within 180 "
                             "days of the first purchase."),
    ("Revenue", "Item prices + freight of orders that were not canceled and had items, in "
                "Brazilian reais (R$)."),
    ("Cohort", "The customers whose first purchase was in the same month."),
    ("Late delivery", "Delivered on a later calendar day than promised at checkout."),
    ("Analysis window", "January 2017 to July 2018, the months with complete data."),
], columns=["Term", "Meaning"]))

st.subheader("Limits")
st.markdown("""
- **One marketplace, two years, one country.** Customers may come back to the same shops through
  other channels this data can't see.
- **Few customers come back,** so every effect on returning is small and uncertain.
- **Associations unless stated otherwise.** Only the Delivery & reviews page estimates causes, and
  it assumes nothing important is missing from the data.
- **Some numbers are assumptions:** coupon costs, plausible lever sizes and the belief about a
  coupon's effect. They are marked where they are used.
- **The coupon test result in the project is simulated,** to show how the analysis would work.
""")

st.subheader("More")
st.markdown(f"Code, tests and every finding in detail: "
            f"[{ui.REPO.removeprefix('https://')}]({ui.REPO}) (see `docs/findings_*.md`). "
            "Data: Olist Brazilian E-Commerce dataset, CC BY-NC-SA 4.0.")
