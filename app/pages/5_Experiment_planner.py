"""Experiment planner: how to test a coupon before spending on it."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import theme
import ui
from data_access import load, load_all

from analysis import experiments

ui.page("Experiment planner", "🧪")

summary, designs_df = load("experiment_summary"), load("experiment_designs")
if summary is not None and designs_df is not None:
    s = summary.iloc[0]
    first = designs_df.iloc[0]
    n30 = experiments.n_per_arm(s.base_rate, 0.30, s.alpha, s.power)
    months = experiments.duration_months(n30, s.new_customers_per_month, 180, 1.0)["total_months"]
    ui.so_what(
        f"A fair test of a second-purchase coupon takes about {months:.0f} months, and with "
        f"today's costs the coupon needs a +{first.break_even_uplift:.0%} uplift to pay: "
        "redesign it (cheaper channel, smaller discount) before testing it.")
else:
    load_all("experiment_summary", "experiment_designs")

st.subheader("How many customers, how long?")
defaults = load("experiment_summary")
d = defaults.iloc[0] if defaults is not None else None
c1, c2, c3 = st.columns(3)
base = c1.number_input("Base rate: customers who buy again within the period (%)", 0.1, 90.0,
                       float(d.base_rate * 100) if d is not None else 2.0, 0.1, format="%.2f",
                       key="base_rate")
mde = c1.slider("Smallest uplift worth detecting (relative)", 5, 200, 30, 5, format="+%d%%",
                key="mde")
alpha = c2.selectbox("False-alarm risk (alpha)", [0.01, 0.05, 0.10], index=1,
                     format_func=lambda v: f"{v:.0%}", key="alpha")
power = c2.selectbox("Chance to detect a real effect (power)", [0.8, 0.9], index=0,
                     format_func=lambda v: f"{v:.0%}", key="power")
volume = c3.number_input("New customers per month", 100, 1_000_000,
                         int(round(d.new_customers_per_month)) if d is not None else 6000, 100,
                         key="volume")
follow = c3.number_input("Days to wait for the outcome", 0, 365, 180, 30, key="follow")

n = experiments.n_per_arm(base / 100, mde / 100, alpha, power)
dur = experiments.duration_months(n, volume, follow, 1.0)
st.session_state["n_per_arm"] = n
m1, m2, m3, m4 = st.columns(4)
m1.metric("Customers per group", theme.number(n))
m2.metric("Customers in total", theme.number(2 * n))
m3.metric("Months to enrol", f"{dur['enrollment_months']:.1f}")
m4.metric("Months until the answer", f"{dur['total_months']:.1f}")
st.caption(f"Two groups (coupon / no coupon), split at random. To detect a rise from "
           f"{base:.2f}% to {base * (1 + mde / 100):.2f}% with {power:.0%} power and a "
           f"{alpha:.0%} false-alarm risk. Smaller effects need many more customers: halving the "
           "uplift roughly quadruples the sample.")
ui.explain("alpha and power", (
    "**Alpha** is the risk of declaring a winner when the coupon actually does nothing (a false "
    "alarm). **Power** is the chance of noticing the uplift if it is really there. 5% and 80% "
    "are the usual choices."))

st.subheader("Which coupon is worth testing?")
designs = load_all("experiment_designs")
if designs:
    t = designs["experiment_designs"]
    ui.table(pd.DataFrame({
        "Coupon": t.design,
        "Pays if returns rise by": t.break_even_uplift.map(lambda v: f"+{v:.0%}"),
        "Chance it pays": t.p_coupon_pays.map(lambda v: theme.pct(v, 0)),
        "Blind launch, per year": t.blind_launch_expected_profit.map(theme.money),
        "Test costs": t.test_cost.map(theme.money),
        "Test is worth at most": t.evpi.map(theme.money),
        "Worth testing?": t.worth_testing.map({True: "✅ yes", False: "❌ no"}),
    }))
    st.caption("A test is worth running only if what it could teach is worth more than it costs. "
               "With the current coupon no plausible uplift pays, so testing it can't change the "
               "decision. Belief about the uplift: about +30% give or take 30% (an assumption).")
    ui.explain("break-even uplift", (
        "Everyone who comes back uses the coupon, including people who would have come back "
        "anyway, so the discount is paid on all returns. The coupon only pays if it raises the "
        "number of returning customers by at least this much."))

st.subheader("Look at the result once, at the end")
peek = load_all("peeking", "experiment_summary")
if peek:
    p, s = peek["peeking"], peek["experiment_summary"].iloc[0]
    fig = go.Figure()
    fig.add_scatter(x=p.looks, y=p.false_positive_rate * 100, mode="lines+markers",
                    name="checking every week", line={"color": theme.BAD, "width": 2.5},
                    hovertemplate="after %{x} weekly checks: %{y:.1f}% false alarms"
                                  "<extra></extra>")
    fig.add_scatter(x=[p.looks.min(), p.looks.max()], y=[s.peeking_fixed_horizon * 100] * 2,
                    mode="lines", name=f"one look at the end ({s.peeking_fixed_horizon:.1%})",
                    line={"color": theme.GOOD, "width": 2.5})
    fig.add_scatter(x=[p.looks.min(), p.looks.max()], y=[s.peeking_alpha_spending * 100] * 2,
                    mode="lines", name=f"stricter weekly checks ({s.peeking_alpha_spending:.1%})",
                    line={"color": theme.ACCENT, "width": 2, "dash": "dot"})
    fig.update_xaxes(title="Weeks checked so far", dtick=1)
    fig.update_yaxes(ticksuffix="%", title="Tests that wrongly found a winner", rangemode="tozero")
    ui.chart(theme.style(fig, 340),
             f"Simulated tests where the coupon does nothing. Checking every week and stopping "
             f"at the first 'significant' result finds a fake winner {s.peeking_naive:.0%} of the "
             f"time instead of 5%. Deciding the length in advance and looking once fixes it.")
