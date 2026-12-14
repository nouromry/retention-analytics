"""Overview: the whole project in one page.  Run:  streamlit run app/Home.py"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import plotly.graph_objects as go
import streamlit as st
import theme
import ui
from data_access import load, load_all

ui.page("Customer revenue & retention", "📊")

kpis = load("kpis")
if kpis is not None:
    k = kpis.iloc[0]
    months = (k.window_end.year - k.window_start.year) * 12 + k.window_end.month \
        - k.window_start.month + 1
    ui.so_what(
        f"In {months} months Olist earned {theme.money_short(k.revenue)} from "
        f"{theme.number(k.customers)} customers, but only {theme.pct(k.return_rate_180d, 1)} of "
        "new customers bought again within 180 days: growth here comes from winning new "
        "customers, not from bringing old ones back.")

    cols = st.columns(6)
    tiles = [
        ("Revenue", theme.money_short(k.revenue), "Item prices + freight of all orders that were "
         "not canceled, January 2017 - July 2018."),
        ("Orders", theme.number(k.orders), "Orders that were not canceled and had items."),
        ("Customers", theme.number(k.customers), "Different people (not accounts) who ordered."),
        ("Back within 180 days", theme.pct(k.return_rate_180d, 2), "Share of new customers who "
         "made a second purchase, on another day, within 180 days of the first."),
        ("Late deliveries", theme.pct(k.late_delivery_rate, 1), "Orders delivered after the "
         "date promised at checkout."),
        ("Average review", f"{k.avg_review_score:.2f} / 5", "Average review score of the "
         "orders that were reviewed."),
    ]
    for col, (label, value, help_text) in zip(cols, tiles, strict=True):
        col.metric(label, value, help=help_text)
    st.caption(f"Analysis window: {theme.month(k.window_start)} to {theme.month(k.window_end)}. "
               "Earlier and later months are incomplete in the source data.")
else:
    load_all("kpis")

st.subheader("How the business grew")
data = load_all("monthly_metrics")
if data:
    m = data["monthly_metrics"]
    m = m[m.is_in_analysis_window]
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Bar(x=m.month_start, y=m.revenue, marker_color=theme.ACCENT,
                               hovertemplate="%{x|%b %Y}: R$ %{y:,.0f}<extra></extra>"))
        fig.update_yaxes(tickprefix="R$ ", tickformat=",.0f", title="Revenue per month")
        fig.update_xaxes(tickformat="%b %Y")
        best = m.loc[m.revenue.idxmax()]
        ui.chart(theme.style(fig, 320, legend=False),
                 f"Monthly revenue roughly doubled during 2017 and then held at about "
                 f"{theme.money_short(m.revenue.tail(6).mean())} a month. The peak is "
                 f"{theme.month(best.month_start)} (Black Friday).")
    with right:
        fig = go.Figure()
        fig.add_bar(x=m.month_start, y=m.new_customers, name="new customers",
                    marker_color=theme.ACCENT,
                    hovertemplate="%{x|%b %Y}: %{y:,} new<extra></extra>")
        fig.add_bar(x=m.month_start, y=m.returning_customers, name="returning customers",
                    marker_color=theme.SERIES[1],
                    hovertemplate="%{x|%b %Y}: %{y:,} returning<extra></extra>")
        fig.update_layout(barmode="stack")
        fig.update_yaxes(tickformat=",", title="Customers who bought that month")
        fig.update_xaxes(tickformat="%b %Y")
        share = m.returning_customers.sum() / (m.new_customers.sum()
                                               + m.returning_customers.sum())
        ui.chart(theme.style(fig, 320),
                 f"Almost every buyer is a new customer: returning customers are "
                 f"{theme.pct(share, 1)} of the people who bought in a month (the thin orange "
                 "layer).")

st.subheader("The story in four sentences")
story = (load("causal_effects"), load("lever_tornado"), load("experiment_designs"),
         load("km_factors"))
if kpis is not None and all(s is not None for s in story):
    causal, tornado, designs, factors = story
    review = causal.query("outcome == 'review_score' and estimator == 'aipw_ate'").iloc[0]
    top = tornado.sort_values("plausible", ascending=False).iloc[0]
    cheap = designs.sort_values("break_even_uplift").iloc[0]
    st.markdown(f"""
1. **Customers buy once.** Only {theme.pct(kpis.iloc[0].return_rate_180d, 1)} come back within
   180 days, and nothing about the first purchase changes that by more than
   {factors.gap_points.max():.1f} percentage points.
2. **Late deliveries hurt reviews, not loyalty.** A late first order costs about
   {abs(review.estimate):.1f} review stars; its effect on buying again is too small to measure.
3. **Growth comes from new customers.** {top.label} (+{top.size_plausible:.0%}) would add about
   {theme.money_short(top.plausible)} a year, far more than any retention lever.
4. **Test before you spend.** Today's second-purchase coupon can't pay for itself; a cheaper one
   ({cheap.design.lower()}) might, and is worth a proper experiment.
""")
else:
    load_all("kpis", "causal_effects", "lever_tornado", "experiment_designs", "km_factors")

st.subheader("Explore")
links = [("pages/1_Retention.py", "Retention: who comes back, and when", "🔁"),
         ("pages/2_Customers.py", "Customers: segments and lifetime value", "👥"),
         ("pages/3_Delivery_and_reviews.py", "Delivery & reviews: what lateness causes", "🚚"),
         ("pages/4_Growth_levers.py", "Growth levers: what-if on revenue", "📈"),
         ("pages/5_Experiment_planner.py", "Experiment planner: test before launching", "🧪"),
         ("pages/6_About_the_data.py", "About the data: pipeline, quality, limits", "🔎")]
cols = st.columns(3)
for i, (target, label, icon) in enumerate(links):
    with cols[i % 3]:
        st.page_link(target, label=label, icon=icon)
st.page_link("pages/8_Ask_the_data.py", label="Ask the data: your own question, answered by an "
             "AI with a SQL query you can check", icon="💬")
