"""Customers: segments, what to do with each, and what they are worth."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]

import plotly.graph_objects as go
import streamlit as st
import theme
import ui
from data_access import load_all

ui.page("Customers", "👥")

seg_data = load_all("rfm_segments")
if seg_data:
    seg = seg_data["rfm_segments"]
    repeat = seg[seg.definition.str.startswith("F 2+")]
    pn = seg.set_index("segment").loc["Promising new"]
    ui.so_what(
        f"Repeat customers are {theme.pct(repeat.pct_customers.sum(), 1)} of customers and "
        f"{theme.pct(repeat.pct_revenue.sum(), 1)} of revenue; the group worth acting on is "
        f"'Promising new' customers: one recent, big first order, {theme.pct(pn.pct_customers)} "
        f"of customers but {theme.pct(pn.pct_revenue)} of revenue.")

    st.subheader("Who the customers are")
    s = seg.iloc[::-1]
    fig = go.Figure()
    fig.add_bar(y=s.segment, x=s.pct_customers * 100, orientation="h", name="share of customers",
                marker_color=theme.CONTEXT, hovertemplate="%{y}: %{x:.1f}% of customers"
                                                         "<extra></extra>")
    fig.add_bar(y=s.segment, x=s.pct_revenue * 100, orientation="h", name="share of revenue",
                marker_color=theme.ACCENT, hovertemplate="%{y}: %{x:.1f}% of revenue"
                                                        "<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_xaxes(ticksuffix="%", title="Share of all customers / of all revenue")
    ui.chart(theme.style(fig, 400),
             "Where the blue bar is longer than the grey one, the segment brings more than its "
             "share of revenue. The four repeat segments at the top are tiny: almost everyone "
             "has bought only once.")
    ui.explain("an RFM segment", (
        "Customers are scored on **R**ecency (how long since their last purchase), "
        "**F**requency (how many times they bought) and **M**onetary value (how much they spent), "
        "each compared with everyone else. Because 98% bought only once, frequency is just "
        "'once', 'twice' or 'three or more'. A fixed table turns every combination of scores "
        "into exactly one segment."))

    st.subheader("What to do with each segment")
    choice = st.selectbox("Segment", seg.segment.tolist(), index=int(
        seg.index[seg.segment == "Promising new"][0]), key="segment")
    row = seg.set_index("segment").loc[choice]
    a, b, c, d = st.columns(4)
    a.metric(f"Customers ({theme.pct(row.pct_customers, 1)} of all)",
             theme.number(row.n_customers))
    b.metric(f"Revenue ({theme.pct(row.pct_revenue, 1)} of all)",
             theme.money_short(row.revenue))
    c.metric("Average spend", theme.money(row.avg_monetary))
    d.metric("Days since last purchase", f"{row.avg_recency_days:.0f}")
    st.info(f"**Recommended action:** {row.action}", icon="🎯")
    st.caption(f"Rule: {row.definition} (R = recency score, F = number of purchase days, "
               "M = spend score; 5 = best).")

st.subheader("Recency and spend are unrelated")
grid_data = load_all("rfm_grid")
if grid_data:
    # recency 1 first: Plotly draws the first row at the bottom, so 5 ends up on top
    g = grid_data["rfm_grid"].pivot(index="r_score", columns="m_score", values="customers")
    fig = go.Figure(go.Heatmap(
        z=g.to_numpy(), x=[f"spend {m}" for m in g.columns], y=[f"recency {r}" for r in g.index],
        colorscale=theme.RAMP[:3], zmin=0, text=g.to_numpy(), texttemplate="%{text:,}",
        hovertemplate="%{y}, %{x}: %{z:,} customers<extra></extra>", showscale=False,
        xgap=2, ygap=2))
    ratio = g.to_numpy().max() / max(g.to_numpy().min(), 1)
    ui.chart(theme.style(fig, 330, legend=False),
             f"Customers by recency score (5 = bought most recently) and spend score (5 = spent "
             f"most). Every cell holds about the same number (the largest is only {ratio:.2f}x "
             "the smallest): how recently someone bought says nothing about how much they spend.")

st.subheader("What customers are worth from here on")
clv = load_all("clv_summary", "clv_segments", "clv_deciles")
if clv:
    sm = clv["clv_summary"].iloc[0]
    st.markdown(
        f"Over the next 12 months, existing customers are expected to spend about "
        f"**{theme.money_short(sm.total_clv_12m)}**: only "
        f"**{theme.pct(sm.clv_vs_historical_spend, 1)}** "
        f"of the {theme.money_short(sm.historical_spend)} they have already spent. "
        "Future value is small because so few come back.")
    left, right = st.columns(2)
    with left:
        cs = clv["clv_segments"].iloc[::-1]
        fig = go.Figure(go.Bar(y=cs.segment, x=cs.avg_clv_12m, orientation="h",
                               marker_color=theme.ACCENT, text=[theme.money(v, 2)
                                                                for v in cs.avg_clv_12m],
                               textposition="outside",
                               hovertemplate="%{y}: R$ %{x:,.2f} per customer<extra></extra>"))
        fig.update_xaxes(tickprefix="R$ ", title="Expected spend per customer, next 12 months",
                         range=[0, cs.avg_clv_12m.max() * 1.3])
        ui.chart(theme.style(fig, 360, legend=False),
                 "Even the best segment is worth only a few reais each over the next year.")
    with right:
        dc = clv["clv_deciles"]
        fig = go.Figure(go.Bar(x=dc.clv_decile, y=dc.share_of_clv * 100,
                               marker_color=[theme.ACCENT if v == 10 else theme.CONTEXT
                                             for v in dc.clv_decile],
                               hovertemplate="tenth %{x}: %{y:.1f}% of future value"
                                             "<extra></extra>"))
        fig.update_xaxes(title="Customers in tenths, by expected value (10 = highest)", dtick=1)
        fig.update_yaxes(ticksuffix="%", title="Share of future value")
        ui.chart(theme.style(fig, 360, legend=False),
                 f"The top tenth of customers holds only {theme.pct(sm.top10_share)} of future "
                 "value: there is no small group of high-value customers to protect.")
    ui.explain("customer lifetime value (CLV)", (
        "The revenue a customer is expected to bring from now on. Two standard models estimate "
        "it: one for how often a customer buys and whether they are still active, one for how "
        "much they spend per purchase. Checked on past data: fitted up to January 2018, they "
        f"predicted {sm.holdout_bgnbd:,.0f} repeat purchases for the next six months; "
        f"{sm.holdout_actual:,.0f} happened."))

with st.expander("Can we predict who will come back?"):
    p = load_all("propensity_summary", "propensity_gains")
    if p:
        ps = p["propensity_summary"].iloc[0]
        gains = p["propensity_gains"]
        fig = go.Figure()
        fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", name="random",
                        line={"color": theme.CONTEXT, "width": 1.5})
        for name, color in (("lightgbm", theme.ACCENT), ("logistic", theme.SERIES[1])):
            d = gains.query("model == @name")
            fig.add_scatter(x=d.share * 100, y=d.returners_found * 100, mode="lines",
                            name={"lightgbm": "best model", "logistic": "simple model"}[name],
                            line={"color": color, "width": 2})
        fig.update_xaxes(ticksuffix="%", title="Customers contacted, highest scores first")
        fig.update_yaxes(ticksuffix="%", title="Returners found")
        ui.chart(theme.style(fig, 340),
                 f"Barely better than chance: the 10% of new customers the model ranks highest "
                 f"hold {theme.pct(ps.top10_capture)} of those who came back, against 10% for a "
                 "random pick. The first purchase says little about who will return.")
