"""Growth levers: a what-if on 12-month revenue."""
import sys
from dataclasses import fields
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]

import plotly.graph_objects as go
import streamlit as st
import theme
import ui
from data_access import load_all

from analysis import levers

ui.page("Growth levers", "📈")

data = load_all("lever_baseline", "lever_tornado")
if data:
    row = data["lever_baseline"].iloc[0]
    baseline = levers.Baseline(**{f.name: row[f.name] for f in fields(levers.Baseline)})
    late_effect = float(row.late_effect_att)
    tornado = data["lever_tornado"].sort_values("plausible", ascending=False)
    top, retention = tornado.iloc[0], tornado.query("lever == 'return_rate_points'").iloc[0]
    ui.so_what(
        f"{top.label} is the biggest lever: +{top.size_plausible:.0%} would add about "
        f"{theme.money_short(top.plausible)} a year, about "
        f"{top.plausible / retention.plausible:.0f} times a plausible gain in the return rate.")

    st.subheader("What if...?")
    st.caption(f"Baseline: {theme.month(row.start)} to {theme.month(row.end)}, "
               f"{theme.number(baseline.new_customers)} new customers x "
               f"{theme.money(baseline.first_order_value)} first order + "
               f"{theme.money_short(baseline.repeat_revenue)} from repeat purchases.")
    plausible = tornado.set_index("lever").size_plausible
    left, right = st.columns([1, 1.3])
    with left:
        st.caption("Sliders start at a plausible size for each lever.")
        new = st.slider("More new customers", 0, 30,
                        int(round(plausible["new_customers_pct"] * 100)), format="+%d%%",
                        key="new_customers")
        aov = st.slider("Higher first-order value", 0, 20,
                        int(round(plausible["first_order_value_pct"] * 100)), format="+%d%%",
                        key="aov")
        ret = st.slider("Higher 180-day return rate (percentage points)", 0.0, 2.0,
                        round(float(plausible["return_rate_points"] * 100), 1), 0.1,
                        format="+%.1f pts", key="return_rate")
        late = st.slider("Fewer late first deliveries", 0, 100,
                         int(round(plausible["late_deliveries_reduction_pct"] * 100)), 10,
                         format="-%d%%", key="late")
    sizes = {"new_customers_pct": new / 100, "first_order_value_pct": aov / 100,
             "return_rate_points": ret / 100, "late_deliveries_reduction_pct": late / 100}
    impacts = {k: levers.impact(baseline, k, v, late_effect) for k, v in sizes.items()}
    scenario = levers.revenue(baseline, sizes, late_effect)
    st.session_state["whatif_revenue"] = scenario
    with right:
        a, b = st.columns(2)
        a.metric("Revenue today (12 months)", theme.money_short(baseline.revenue))
        b.metric("With these changes", theme.money_short(scenario),
                 f"{theme.money_short(scenario - baseline.revenue)} "
                 f"({(scenario / baseline.revenue - 1):+.1%})")
        labels = [levers.LEVERS[k] for k in impacts]
        fig = go.Figure(go.Bar(x=list(impacts.values()), y=labels, orientation="h",
                               marker_color=theme.ACCENT,
                               text=[theme.money_short(v) for v in impacts.values()],
                               textposition="outside",
                               hovertemplate="%{y}: R$ %{x:,.0f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(tickprefix="R$ ", title="Extra revenue over 12 months",
                         range=[0, max(max(impacts.values()), 1) * 1.3])
        ui.chart(theme.style(fig, 260, legend=False),
                 "Each lever on its own; the total adds them up.")
    st.caption(
        f"Fewer late deliveries works only through their effect on buying again, which is small "
        f"and uncertain ({theme.points(row.late_effect_att)} for the customers whose delivery "
        f"was late, 95% interval "
        f"{theme.points(row.late_effect_ci_low)} to {theme.points(row.late_effect_ci_high)}): "
        "it can be worth nothing. Its real value, better reviews, isn't counted here.")

    st.subheader("All levers at a plausible size")
    t = tornado.iloc[::-1]
    fig = go.Figure()
    fig.add_bar(y=t.label, x=t.high - t.low, base=t.low, orientation="h",
                marker_color=theme.ACCENT_LIGHT, name="low to high",
                hovertemplate="%{y}: R$ %{base:,.0f} to R$ %{x:,.0f} more<extra></extra>")
    fig.add_scatter(y=t.label, x=t.plausible, mode="markers+text", name="plausible",
                    marker={"color": theme.ACCENT, "size": 12},
                    text=[f"  {theme.money_short(v)}" for v in t.plausible],
                    textposition="middle right", hovertemplate="%{y}: R$ %{x:,.0f}<extra></extra>")
    fig.update_xaxes(tickprefix="R$ ", title="Extra revenue over 12 months",
                     range=[0, t.high.max() * 1.2])
    sizes_text = ", ".join(f"{r.label.lower()} {levers.size_text(r.lever, r.size_plausible)}"
                           for r in tornado.itertuples())
    ui.chart(theme.style(fig, 300),
             f"Plausible sizes (dots): {sizes_text}. Bars run from a cautious to an ambitious "
             "size. These sizes are assumptions; the revenue effects come from the data.")
    ui.explain("this what-if model", (
        "Revenue over a year = new customers x their first order + revenue from repeat "
        "purchases. Each slider changes one part: more new customers (and the repeat purchases "
        "they bring), a bigger first order, more customers making one extra purchase, or fewer "
        "late deliveries, converted through their measured effect on returning. Levers are "
        "added up; in reality they may interact."))
