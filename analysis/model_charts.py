"""Charts of Phase 5b: CLV validation, propensity evaluation, SHAP and the campaign simulation.
Same style and palette as analysis/charts.py: one message per chart, stated in the title."""
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.charts import (
    BLUE_RAMP,
    GRID,
    PCT,
    SERIES,
    TEXT,
    TEXT_SECONDARY,
    _note,
    _save,
    _style,
    plt,
)


def _money(v: float) -> str:
    return f"R$ {v:,.0f}"


def clv_holdout(by_group: pd.DataFrame, totals: dict, path: Path) -> Path:
    """Holdout purchases per customer: actual vs BG/NBD vs naive, one panel per frequency group
    (their scales differ by 100x, so each panel has its own axis)."""
    _style()
    fig, axes = plt.subplots(1, len(by_group), figsize=(10.5, 4.4))
    names = [("actual_per_customer", "Actual", TEXT_SECONDARY),
             ("predicted_bgnbd_per_customer", "BG/NBD", SERIES[0]),
             ("predicted_naive_per_customer", "Naive rate", SERIES[1])]
    for ax, row in zip(np.atleast_1d(axes), by_group.itertuples(), strict=True):
        vals = [getattr(row, c) for c, _, _ in names]
        ax.bar(range(3), vals, color=[c for *_, c in names], width=0.62)
        top = max(max(vals), 1e-6)
        for i, v in enumerate(vals):
            ax.text(i, v + top * 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=TEXT)
        ax.set_xticks(range(3), [n for _, n, _ in names])
        ax.set_ylim(0, top * 1.2)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{row.group} repeat purchase{'s' if row.group != '1' else ''} before Feb 2018"
                     f"\n({row.customers:,} customers)", fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel("Purchases per customer, Feb-Jul 2018")
    fig.suptitle(f"BG/NBD predicted {totals['predicted_bgnbd']:,.0f} holdout purchases, "
                 f"{totals['actual']:,} happened; the naive rate predicted "
                 f"{totals['predicted_naive']:,.0f}", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.subplots_adjust(top=0.78, wspace=0.3)
    return _save(fig, path)


def clv_by_segment(seg: pd.DataFrame, total: float, past: float, path: Path) -> Path:
    _style()
    s = seg.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.barh(s.segment, s.avg_clv_12m, color=SERIES[0], height=0.62)
    for y, v in enumerate(s.avg_clv_12m):
        ax.text(v + s.avg_clv_12m.max() * 0.01, y, f"R$ {v:,.2f}", va="center", fontsize=9)
    ax.set_xlabel("Predicted revenue per customer, next 12 months (BRL)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, s.avg_clv_12m.max() * 1.18)
    ax.set_title(f"Existing customers will spend about {_money(total)} in the next 12 months, "
                 f"{total / past:.1%} of what they already spent", pad=22, fontsize=11.5)
    _note(ax, "12-month CLV, BG/NBD x Gamma-Gamma, 1% monthly discount; average per customer")
    return _save(fig, path)


def gains(y: np.ndarray, scores: dict[str, np.ndarray], path: Path) -> Path:
    """Share of returners found vs share of customers contacted."""
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.linspace(0, 1, 101)
    ax.plot(x, x, color=TEXT_SECONDARY, lw=1.2, label="random")
    labels = []
    for color, (name, s) in zip(SERIES, scores.items(), strict=False):
        yy = np.asarray(y)[np.argsort(-s, kind="stable")]
        cum = np.concatenate([[0], np.cumsum(yy) / yy.sum()])
        share = np.arange(len(cum)) / (len(cum) - 1)
        ax.plot(share, cum, color=color, lw=2, label=name)
        at10 = cum[round(0.1 * (len(cum) - 1))]
        labels.append((name, at10))
    ax.axvline(0.1, color=GRID, lw=1)
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Customers contacted, highest scores first")
    ax.set_ylabel("Share of all returners found")
    ax.legend(loc="lower right", fontsize=9)
    name, best = max(labels, key=lambda t: t[1])
    ax.set_title(f"The top 10% by score holds {best:.0%} of the returners, random holds 10%",
                 pad=22, fontsize=11.5)
    _note(ax, "Test cohorts (first purchase Oct 2017 - Feb 2018); return = 2nd purchase "
              "within 180 days")
    return _save(fig, path)


def reliability(table: pd.DataFrame, brier: float, brier_base: float, path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    top = max(table.predicted.max(), table.observed.max()) * 1.15
    ax.plot([0, top], [0, top], color=TEXT_SECONDARY, lw=1.2)
    ax.plot(table.predicted, table.observed, color=SERIES[0], lw=2, marker="o", ms=5)
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("Predicted chance of returning (per tenth of customers)")
    ax.set_ylabel("Share that actually returned")
    verdict = ("no better than" if brier >= brier_base * 0.995 else "slightly better than")
    ax.set_title(f"The predicted chances are {verdict} the base rate alone", pad=22,
                 fontsize=11.5)
    _note(ax, f"After undoing the class weights. Brier {brier:.4f} vs {brier_base:.4f} for the "
              "base rate; on the line = calibrated")
    return _save(fig, path)


def shap_beeswarm(values, path: Path, max_display: int = 12) -> Path:
    import shap

    _style()
    data = pd.DataFrame(values.data, columns=values.feature_names)
    # categories have no "high" or "low": shown in gray
    numeric = data.apply(lambda c: pd.to_numeric(c, errors="coerce")).to_numpy(dtype=float)
    v = shap.Explanation(values=values.values, base_values=values.base_values, data=numeric,
                         feature_names=values.feature_names)
    plt.figure(figsize=(9, 6))
    from matplotlib.colors import LinearSegmentedColormap

    ramp = LinearSegmentedColormap.from_list("value", BLUE_RAMP[1:])  # low = light, high = dark
    # the beeswarm layout jitters points with NumPy's global random state: seed it here, so the
    # chart is the same on every run, and give the caller's state back afterwards
    state = np.random.get_state()
    np.random.seed(0)
    try:
        shap.plots.beeswarm(v, max_display=max_display, show=False, color=ramp,
                            color_bar_label="Feature value (gray: category)")
    finally:
        np.random.set_state(state)
    ax = plt.gca()
    top = pd.Series(np.abs(values.values).mean(0), index=values.feature_names).idxmax()
    ax.set_title(f"'{top}' moves the score most; the ranking is still only a little better than "
                 "chance", loc="left", fontsize=11, fontweight="bold", pad=22)
    _note(ax, "SHAP values of LightGBM on the test cohorts, in log-odds of returning")
    fig = plt.gcf()
    fig.set_facecolor("#fcfcfb")
    return _save(fig, path)


def shap_dependence(values, top: list[str], path: Path) -> Path:
    """One panel per feature: SHAP value by feature value (numbers) or by category (mean)."""
    _style()
    data = pd.DataFrame(values.data, columns=values.feature_names)
    shap_df = pd.DataFrame(values.values, columns=values.feature_names)
    fig, axes = plt.subplots(1, len(top), figsize=(5 * len(top), 4.4))
    for ax, f in zip(np.atleast_1d(axes), top, strict=True):
        x = pd.to_numeric(data[f], errors="coerce")
        if x.notna().mean() > 0.5:
            ax.scatter(x, shap_df[f], s=6, alpha=0.35, color=SERIES[0], linewidths=0)
            ax.set_xlabel(f)
        else:
            d = pd.DataFrame({"cat": data[f].astype(str), "shap": shap_df[f]})
            g = d.groupby("cat").shap.agg(["mean", "size"])
            g = g[g["size"] >= 30].sort_values("mean")
            g = pd.concat([g.head(6), g.tail(6)]).drop_duplicates()
            ax.barh(g.index, g["mean"], color=SERIES[0], height=0.6)
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", labelsize=8)
            ax.set_xlabel(f"mean SHAP ({f}, lowest and highest)")
        ax.axhline(0, color=GRID, lw=1) if x.notna().mean() > 0.5 else ax.axvline(0, color=GRID)
        ax.set_title(f, fontsize=10.5)
    np.atleast_1d(axes)[0].set_ylabel("SHAP (log-odds)")
    fig.suptitle("How the top 3 features move the score", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.subplots_adjust(top=0.84, wspace=0.45)
    return _save(fig, path)


def targeting(curve: pd.DataFrame, summary: dict, path: Path) -> Path:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    ax.plot(curve.share, curve.profit_model, color=SERIES[0], lw=2, label="top scores")
    ax.plot(curve.share, curve.profit_random, color=SERIES[1], lw=2, label="random customers")
    ax.axhline(0, color=TEXT_SECONDARY, lw=1)
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"R$ {v:,.0f}"))
    ax.set_xlabel("Share of test customers who get a coupon")
    ax.set_ylabel("Expected profit (BRL)")
    ax.legend(fontsize=9)
    a = summary["assumptions"]
    ax.set_title(f"Profit at the assumed uplift of {a['uplift']:.0%}", fontsize=10.5)

    ax = axes[1]
    ax.plot(curve.share, curve.break_even_uplift_model, color=SERIES[0], lw=2, label="top scores")
    ax.plot(curve.share, curve.break_even_uplift_random, color=SERIES[1], lw=2,
            label="random customers")
    ax.axhline(a["uplift"], color=TEXT_SECONDARY, lw=1)
    ax.text(1.0, a["uplift"], " assumed", va="center", fontsize=8.5, color=TEXT_SECONDARY)
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"+{v:.0%}"))
    ax.set_ylim(0, max(curve.break_even_uplift_random.max(), a["uplift"]) * 1.2)
    ax.set_xlabel("Share of test customers who get a coupon")
    ax.set_ylabel("Uplift needed to break even")
    ax.set_title("How much the coupon must raise returns to pay", fontsize=10.5)

    t10 = summary["top10"]
    profitable = summary["profitable_shares"] is not None
    title = (f"A coupon pays only if it raises returns by +{t10['break_even_uplift_model']:.0%} "
             f"(top 10% by score) or +{t10['break_even_uplift_random']:.0%} (random)"
             if not profitable else
             f"Coupons pay between {summary['profitable_shares'][0]:.0%} and "
             f"{summary['profitable_shares'][1]:.0%} of customers")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.885, f"ASSUMPTIONS: discount {a['discount_rate']:.0%} for everyone who uses "
             f"it, margin {a['margin_rate']:.0%}, R$ {a['send_cost']:.2f} per coupon, second "
             f"purchase R$ {a['second_purchase_value']:.0f}", color=TEXT_SECONDARY, fontsize=9)
    fig.subplots_adjust(top=0.78, wspace=0.28)
    return _save(fig, path)
