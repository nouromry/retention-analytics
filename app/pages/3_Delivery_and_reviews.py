"""Delivery & reviews: what a late delivery causes."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]

import plotly.graph_objects as go
import streamlit as st
import theme
import ui
from data_access import load_all
from plotly.subplots import make_subplots

ui.page("Delivery & reviews", "🚚")

data = load_all("causal_effects", "causal_summary")
if data:
    eff = data["causal_effects"].set_index(["outcome", "estimator"])
    s = data["causal_summary"].iloc[0]
    review, ret = eff.loc[("review_score", "aipw_ate")], eff.loc[("label", "aipw_ate")]
    ret_zero = ret.ci_low <= 0 <= ret.ci_high
    ui.so_what(
        f"A late first delivery costs about {abs(review.estimate):.1f} review stars, a solid "
        f"effect; its effect on buying again ({theme.points(ret.estimate)}) is "
        f"{'too small to tell apart from zero' if ret_zero else 'small'}. Fixing delivery "
        "protects reviews and reputation, not repeat purchases.")

    st.subheader("Raw comparison vs what lateness itself causes")
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12, subplot_titles=(
        "Review score (stars)", "Bought again within 180 days (percentage points)"))
    for col, (outcome, scale, unit) in enumerate((("review_score", 1, ""), ("label", 100, " pts")),
                                                 start=1):
        for est, label in (("naive", "Raw difference"), ("aipw_ate", "Causal estimate")):
            r = eff.loc[(outcome, est)]
            color = theme.ACCENT if est == "aipw_ate" else theme.CONTEXT
            fig.add_scatter(
                x=[r.estimate * scale], y=[label], mode="markers",
                marker={"color": color, "size": 12},
                error_x={"type": "data", "symmetric": False, "color": color, "thickness": 2,
                         "array": [(r.ci_high - r.estimate) * scale],
                         "arrayminus": [(r.estimate - r.ci_low) * scale]},
                hovertemplate=f"{label}: %{{x:+.2f}}{unit} (95% interval "
                              f"{r.ci_low * scale:+.2f} to {r.ci_high * scale:+.2f})"
                              "<extra></extra>",
                showlegend=False, row=1, col=col)
        fig.add_vline(x=0, line_color=theme.TEXT_SECONDARY, line_width=1, row=1, col=col)
    fig.update_yaxes(autorange="reversed")
    ui.chart(theme.style(fig, 300, legend=False),
             f"Late vs on-time first deliveries ({int(s.late):,} of "
             f"{int(s.customers_with_treatment):,} "
             f"were late). Grey = the raw gap; blue = after accounting for what was known at "
             f"checkout (region, distance, category, price, month...). Lines are 95% intervals. "
             f"For reviews both agree: about {abs(review.estimate):.1f} stars lost. For buying "
             "again, the interval crosses zero.")
    ui.explain("a causal estimate", (
        "Late orders are not a random sample: they happen more in some months (Black Friday), "
        "regions and for distant sellers. Comparing late and on-time customers directly mixes "
        "the effect of lateness with those differences. We re-weight customers so that the "
        "late and on-time groups look alike on everything known at checkout, and combine this "
        "with a model of the outcome (a 'doubly robust' estimate). What it can't remove are "
        "differences that are not in the data."))

    st.subheader("How sure can we be?")
    rv, rt = eff.loc[("review_score", "aipw_ate")], eff.loc[("label", "aipw_ate")]
    st.markdown(
        f"- **Reviews (E-value {rv.evalue:.1f}):** to explain this effect away, a hidden factor "
        f"would have to make a late delivery *and* a bad review each about {rv.evalue:.0f} times "
        "more likely. That is very unlikely: this effect is solid.\n"
        f"- **Buying again (E-value {rt.evalue:.1f}):** a hidden factor linked to both late "
        f"delivery and not coming back by a factor of only {rt.evalue:.1f} each would be enough "
        "to explain this small effect. It is fragile.")
    ui.explain("an E-value", (
        "A sensitivity check. It answers: how strong would a factor we did not measure (seller "
        "quality, for example) have to be to fully explain the result? Large numbers mean a "
        "robust result; numbers close to 1 mean a weak one."))
    st.markdown(
        f"**Through the review?** The one clearly non-zero route from a late delivery to fewer "
        f"repeat purchases goes through the bad review ({theme.points(s.mediated_indirect)}, "
        f"95% interval {theme.points(s.mediated_indirect_ci_low)} to "
        f"{theme.points(s.mediated_indirect_ci_high)}).")

st.subheader("When deliveries were late")
monthly = load_all("monthly_metrics")
if monthly:
    m = monthly["monthly_metrics"].query("is_in_analysis_window")
    fig = go.Figure(go.Scatter(x=m.month_start, y=m.late_delivery_rate * 100, mode="lines+markers",
                               line={"color": theme.ACCENT, "width": 2}, marker={"size": 6},
                               hovertemplate="%{x|%b %Y}: %{y:.1f}% late<extra></extra>"))
    worst = m.nlargest(2, "late_delivery_rate")
    fig.update_yaxes(ticksuffix="%", title="Orders delivered late", rangemode="tozero")
    fig.update_xaxes(tickformat="%b %Y")
    ui.chart(theme.style(fig, 300, legend=False),
             "Lateness comes in waves: the worst months were "
             + " and ".join(f"{theme.month(r.month_start)} ({theme.pct(r.late_delivery_rate, 0)}"
                            " of orders late)" for r in worst.itertuples())
             + ". Customers of those months differ from the others, one reason the raw "
             "comparison has to be adjusted.")

st.success("**What to do:** treat on-time delivery as protecting reviews and reputation, which "
           "affect every future customer. Don't expect it to bring first-time buyers back: the "
           "data can't show that effect.", icon="✅")
