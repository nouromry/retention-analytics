"""Retention: who comes back, and when."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import theme
import ui
from data_access import load_all

ui.page("Retention", "🔁")

FACTORS = {"review": "Review score of the first order", "delivery": "Late or on-time delivery",
           "state": "Customer's state", "payment_type": "Payment type"}
MARKERS = (30, 90, 180, 365)

data = load_all("km_curves", "km_factors")
if data:
    overall = data["km_curves"].query("factor == 'overall'").set_index("day")
    at = {d: overall.repeat_probability.loc[d] for d in MARKERS}
    gap = data["km_factors"].gap_points.max()
    ui.so_what(
        f"Only {theme.pct(at[180], 1)} of new customers buy again within 180 days and "
        f"{theme.pct(at[365], 1)} within a year, and nothing about their first purchase changes "
        f"that by more than {gap:.1f} percentage points.")

# ---------- cohort heatmap
cohorts = load_all("cohort_retention")
if cohorts:
    c = cohorts["cohort_retention"]
    st.subheader(f"No cohort ever had more than {c.retention_rate.max():.1%} of its customers "
                 "buy again in a month")
    grid = c.pivot(index="cohort_month", columns="months_since_first", values="retention_rate")
    counts = c.pivot(index="cohort_month", columns="months_since_first",
                     values="active_customers")
    sizes = c.groupby("cohort_month").cohort_size.first()
    labels = [theme.month(m) for m in grid.index]
    text = [[f"{theme.month(m)} cohort ({sizes[m]:,} customers)<br>month {j}: "
             f"{v:.2%} bought ({counts.loc[m, j]:.0f})" if not np.isnan(v) else ""
             for j, v in zip(grid.columns, row, strict=True)]
            for m, row in zip(grid.index, grid.to_numpy(), strict=True)]
    fig = go.Figure(go.Heatmap(
        z=grid.to_numpy() * 100, x=list(grid.columns), y=labels, text=text,
        hovertemplate="%{text}<extra></extra>", colorscale=theme.RAMP, zmin=0,
        colorbar={"title": "% bought", "ticksuffix": "%", "thickness": 12},
        hoverongaps=False, xgap=1, ygap=1))
    fig.update_yaxes(autorange="reversed", title="First purchase in", showgrid=False)
    fig.update_xaxes(title="Months after the first purchase (0 = same month, another day)",
                     dtick=1, showgrid=False)
    ui.chart(theme.style(fig, 470, legend=False),
             f"Each row is the customers who first bought in that month; each cell, the share "
             f"who bought again that many months later. No cell goes above "
             f"{grid.max().max():.1%}. Blank cells are months that hadn't happened yet when the "
             "data ends: counting them as zero would make recent cohorts look worse.")

# ---------- Kaplan-Meier, everyone
st.subheader("How fast the few returners come back")
if data:
    fig = go.Figure()
    fig.add_scatter(x=overall.index, y=overall.ci_high * 100, mode="lines", line={"width": 0},
                    hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=overall.index, y=overall.ci_low * 100, mode="lines", line={"width": 0},
                    fill="tonexty", fillcolor="rgba(42,120,214,0.15)", hoverinfo="skip",
                    name="95% interval")
    fig.add_scatter(x=overall.index, y=overall.repeat_probability * 100, mode="lines",
                    line={"color": theme.ACCENT, "width": 2.5, "shape": "hv"},
                    name="bought again", hovertemplate="day %{x}: %{y:.2f}%<extra></extra>")
    fig.add_scatter(x=list(MARKERS), y=[at[d] * 100 for d in MARKERS], mode="markers+text",
                    marker={"color": theme.ACCENT, "size": 9},
                    text=[f"{d} days: {at[d]:.1%}" for d in MARKERS],
                    textposition=["bottom right", "top left", "top left", "top left"],
                    showlegend=False, hoverinfo="skip")
    fig.update_xaxes(title="Days since the first purchase", range=[0, 375])
    fig.update_yaxes(title="Customers who bought again", ticksuffix="%", rangemode="tozero")
    ui.chart(theme.style(fig, 380),
             f"{at[30]:.1%} are back within a month, {at[90]:.1%} within three months. The curve "
             "keeps rising slowly: those who return take their time, so a reminder after 30 "
             "days alone would miss most of them.")
    ui.explain("a Kaplan-Meier curve", (
        "We follow every customer from their first purchase. Customers who arrived recently "
        "haven't had a full year to come back yet; instead of counting them as 'never', the "
        "Kaplan-Meier method uses them only for the days we could actually watch them. The "
        "shaded band is the 95% confidence interval: the range the true value very likely "
        "lies in."))

# ---------- comparison by first purchase
st.subheader("Does the first purchase make a difference?")
more = load_all("km_curves", "km_groups", "km_factors")
if more:
    factor = st.radio("Compare customers by", list(FACTORS), format_func=FACTORS.get,
                      horizontal=True, key="factor")
    groups = more["km_groups"].query("factor == @factor").copy()
    info = more["km_factors"].query("factor == @factor").iloc[0]
    curves = more["km_curves"].query("factor == @factor")
    big = groups[~groups.too_small].sort_values("customers", ascending=False)
    colored = big.group.head(3).tolist()

    fig = go.Figure()
    for g, d in curves.groupby("group"):
        if g in colored:
            color, width = theme.SERIES[colored.index(g)], 2.5
        else:
            color, width = theme.CONTEXT, 1.2
        n = int(d.customers.iloc[0])
        fig.add_scatter(x=d.day, y=d.repeat_probability * 100, mode="lines",
                        line={"color": color, "width": width, "shape": "hv"},
                        name=f"{g} ({n:,})",
                        hovertemplate=f"{g}<br>day %{{x}}: %{{y:.2f}}%<extra></extra>")
    fig.update_xaxes(title="Days since the first purchase", range=[0, 375])
    fig.update_yaxes(title="Customers who bought again", ticksuffix="%", rangemode="tozero")
    verdict = ("a real but small difference" if info.significant
               else "no difference we can rule out as chance")
    ui.chart(theme.style(fig, 380),
             f"{FACTORS[factor]}: best '{info.best_group}' {info.best_rate:.1%} vs worst "
             f"'{info.worst_group}' {info.worst_rate:.1%} within 180 days, "
             f"{info.gap_points:.2f} points apart: {verdict} (p = {info.p_value:.4f}). "
             "Grey lines are the other groups. (n) = customers.")

    table = pd.DataFrame({
        "Group": groups.group,
        "Customers": groups.customers.map(theme.number),
        "Back within 180 days": [f"{r.km_repeat_180d:.2%} ({r.km_ci_low:.2%} - {r.km_ci_high:.2%})"
                                 for r in groups.itertuples()],
        "Among those watched 180+ days": [
            f"{r.rate_180d:.2%} ({r.wilson_low:.2%} - {r.wilson_high:.2%})"
            for r in groups.itertuples()],
        "Enough customers?": np.where(groups.too_small, "too few to conclude", "yes"),
    })
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Ranges in brackets are 95% confidence intervals. Groups under 500 customers are "
               "flagged: their numbers move too much by chance.")
    st.warning("**Association, not cause.** Customers with a bad first experience may differ in "
               "other ways (where they live, what they bought). The Delivery & reviews page "
               "estimates what lateness itself causes.", icon="⚠️")
