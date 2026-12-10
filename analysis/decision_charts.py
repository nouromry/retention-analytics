"""Charts of Phase 6 (causal effects, levers, experiments). Same style and palette as
analysis/charts.py, saved at 100 dpi to keep files small."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from analysis.charts import GRID, PCT, SERIES, SURFACE, TEXT, TEXT_SECONDARY, _note, _style, plt
from analysis.charts import _save as _save_any

DPI = 100
MUTED = "#b4b2aa"


def _save(fig, path: Path) -> Path:
    return _save_any(fig, path, dpi=DPI)


def _money(v: float) -> str:
    return f"R$ {v:,.0f}"


# ---------- causal

def dag(path: Path, confounders: list[str]) -> Path:
    """The assumed causal structure. Solid = adjusted for / estimated; gray = not adjusted for."""
    _style()
    fig, ax = plt.subplots(figsize=(11, 6.3))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6.9)
    ax.axis("off")

    def box(x, y, w, h, text, fill, edge, color=TEXT, size=10, weight="normal"):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=fill, edgecolor=edge, linewidth=1.4))
        ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color,
                fontweight=weight, wrap=True)
        return (x, y, w, h)

    def arrow(a, b, color=TEXT_SECONDARY, style="-", rad=0.0):
        (x1, y1, w1, _), (x2, y2, w2, _) = a, b
        start = (x1 + w1 / 2 if x2 > x1 else x1 - w1 / 2, y1)
        end = (x2 - w2 / 2 if x2 > x1 else x2 + w2 / 2, y2)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                                     color=color, linewidth=1.4, linestyle=style,
                                     connectionstyle=f"arc3,rad={rad}"))

    conf_text = "Known at checkout\n(adjusted for)\n\n" + "\n".join(
        c.replace("_", " ") for c in confounders)
    conf = box(1.45, 3.0, 2.5, 4.9, conf_text, "#eef4fc", SERIES[0], size=9)
    late = box(4.6, 4.2, 2.1, 0.9, "Late first\ndelivery", SERIES[0], SERIES[0],
               color=SURFACE, weight="bold")
    review = box(7.0, 2.4, 2.1, 0.9, "Review score\n(mediator)", "#fdf0ea", SERIES[1])
    ret = box(9.6, 4.2, 2.1, 0.9, "Second purchase\nwithin 180 days", "#fdf0ea", SERIES[1])
    timing = box(4.6, 5.55, 2.6, 0.6, "days to deliver, days late\n(define the treatment)",
                 SURFACE, MUTED, color=TEXT_SECONDARY, size=8.5)
    hidden = box(7.0, 0.7, 3.6, 0.8, "Not in the data: seller and product quality,\n"
                 "customer expectations  -> E-value", SURFACE, MUTED, color=TEXT_SECONDARY,
                 size=8.5)

    for target in (late, review, ret):
        arrow(conf, target)
    arrow(late, review, SERIES[0])
    arrow(review, ret, SERIES[1])
    arrow(late, ret, SERIES[0])
    for target in (late, ret):
        arrow(hidden, target, MUTED, "--", rad=0.25 if target is ret else -0.25)
    arrow(timing, late, MUTED)

    ax.text(0.2, 6.65, "Assumed causal structure", fontsize=12, fontweight="bold", color=TEXT)
    ax.text(0.2, 6.35, "Effect on returning: adjusted for checkout facts only, NOT for the review "
            "(it carries part of the effect)", fontsize=9, color=TEXT_SECONDARY)
    return _save(fig, path)


def overlap(e: np.ndarray, t: np.ndarray, trim: list[float], path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    bins = np.linspace(0, max(e.max(), trim[1] if trim[1] < 1 else e.max()), 60)
    for group, color, label in ((0, SERIES[0], "on time"), (1, SERIES[1], "late")):
        ax.hist(e[t == group], bins=bins, density=True, histtype="step", lw=2, color=color,
                label=f"{label} ({(t == group).sum():,})")
    for v in trim:
        if 0 < v < bins[-1]:
            ax.axvline(v, color=TEXT_SECONDARY, lw=1)
    kept = ((e >= trim[0]) & (e <= trim[1])).mean()
    ax.set_xlabel("Propensity score: predicted chance of a late delivery, from checkout facts")
    ax.set_ylabel("Density")
    ax.xaxis.set_major_formatter(PCT)
    ax.legend(fontsize=9)
    ax.set_title(f"Late and on-time orders overlap; {kept:.1%} are kept after trimming",
                 pad=22, fontsize=11.5)
    _note(ax, f"Vertical line: trimming at {trim[0]:.0%} (scores above {trim[1]:.0%} do not occur)")
    return _save(fig, path)


def love_plot(balance: pd.DataFrame, path: Path) -> Path:
    _style()
    b = balance.sort_values("before")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = np.arange(len(b))
    ax.hlines(y, b.after, b.before, color=GRID, lw=2)
    ax.scatter(b.before, y, color=SERIES[1], s=40, zorder=3, label="before weighting")
    ax.scatter(b.after, y, color=SERIES[0], s=40, zorder=3, label="after weighting (IPW)")
    ax.axvline(0.1, color=TEXT_SECONDARY, lw=1)
    ax.text(0.1, -0.45, " 0.1 = balanced", fontsize=8.5, color=TEXT_SECONDARY, va="top")
    ax.set_yticks(y, [v.replace("_", " ") for v in b.index])
    ax.set_xlabel("|Standardized mean difference|, late vs on time (largest level for categories)")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Weighting balances the confounders: largest difference "
                 f"{b.before.max():.2f} -> {b.after.max():.2f}", pad=22, fontsize=11.5)
    _note(ax, "Late and on-time customers before and after inverse probability weighting")
    return _save(fig, path)


def effects(eff: dict, path: Path) -> Path:
    """Naive vs adjusted estimates, with 95% intervals, for both outcomes."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    rows = [("naive", "Naive difference"), ("ipw_ate", "IPW"), ("aipw_ate", "AIPW (main)"),
            ("aipw_att", "AIPW, on the late (ATT)")]
    specs = (("review_score", "Review score (points)", 1.0, "{:+.2f}"),
             ("label", "Return within 180 days (percentage points)", 100.0, "{:+.2f}"))
    for ax, (key, title, scale, fmt) in zip(axes, specs, strict=True):
        e = eff[key]
        for i, (k, _label) in enumerate(rows):
            v, (lo, hi) = e[k] * scale, (x * scale for x in e["ci"][k])
            color = SERIES[0] if k == "aipw_ate" else TEXT_SECONDARY
            ax.hlines(i, lo, hi, color=color, lw=2)
            ax.scatter([v], [i], color=color, s=45, zorder=3)
            ax.text(hi, i + 0.22, " " + fmt.format(v), fontsize=9, color=TEXT, va="bottom")
        ax.axvline(0, color=TEXT_SECONDARY, lw=1)
        ax.set_yticks(range(len(rows)), [r[1] for r in rows])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=10.5)
    axes[1].set_yticklabels([])
    r, l_ = eff["review_score"], eff["label"]
    fig.suptitle(f"A late first delivery costs {abs(r['aipw_ate']):.1f} review points; its effect "
                 f"on returning ({l_['aipw_ate'] * 100:+.2f} points) is not distinguishable from 0",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.text(0.01, 0.885, "Effect of being late vs on time, 95% bootstrap intervals",
             color=TEXT_SECONDARY, fontsize=9)
    fig.subplots_adjust(top=0.78, wspace=0.08)
    return _save(fig, path)


# ---------- levers

def tornado(t: pd.DataFrame, baseline: float, path: Path) -> Path:
    _style()
    d = t.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    y = np.arange(len(d))
    ax.barh(y, d.high - d.low, left=d.low, color="#cde2fb", height=0.55, label="low to high")
    ax.scatter(d.plausible, y, color=SERIES[0], s=55, zorder=3, label="plausible")
    for i, r in d.iterrows():
        ax.text(r.high, i, f"  {_money(r.plausible)} ({r.plausible / baseline:.1%})",
                va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, d.label)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, d.high.max() * 1.45)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"R$ {v / 1e6:.1f}M"))
    ax.set_xlabel("Extra revenue over 12 months (BRL)")
    ax.legend(fontsize=9, loc="lower right")
    top = t.iloc[0]
    ax.set_title(f"{top.label} moves revenue most: about {_money(top.plausible)} a year",
                 pad=22, fontsize=11.5)
    _note(ax, f"Baseline {_money(baseline)} (Aug 2017 - Jul 2018). Improvement sizes are "
              "assumptions in config/models.yml")
    return _save(fig, path)


# ---------- experiments

def sample_size(curve: pd.DataFrame, marks: dict[float, dict], per_month: float,
                path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(curve.relative_uplift, curve.n_per_arm, color=SERIES[0], lw=2)
    for u, m in marks.items():
        ax.scatter([u], [m["n_per_arm"]], color=SERIES[0], s=45, zorder=3)
        ax.annotate(f"+{u:.0%}: {m['n_per_arm']:,} per arm, about "
                    f"{m['total_months']:.0f} months", (u, m["n_per_arm"]), xytext=(8, 6),
                    textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"+{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Smallest relative uplift the test must detect")
    ax.set_ylabel("Customers per arm (log scale)")
    u30 = marks[min(marks)]
    ax.set_title(f"Detecting +{min(marks):.0%} takes {2 * u30['n_per_arm']:,} customers and "
                 f"{u30['total_months']:.0f} months", pad=22, fontsize=11.5)
    _note(ax, f"80% power, 5% two-sided; {per_month:,.0f} new customers a month; months include "
              "the 180-day wait for the outcome")
    return _save(fig, path)


def peeking(sim: dict, path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    looks = np.arange(1, sim["weeks"] + 1)
    ax.plot(looks, sim["naive_by_looks"], color=SERIES[1], lw=2, marker="o", ms=4,
            label="significant at any weekly look (naive)")
    ax.axhline(sim["fixed_horizon"], color=SERIES[0], lw=2,
               label=f"one look at the end: {sim['fixed_horizon']:.1%}")
    ax.axhline(sim["alpha_spending"], color=SERIES[2], lw=2,
               label=f"weekly looks, each at alpha / {sim['weeks']}: {sim['alpha_spending']:.1%}")
    ax.axhline(sim["alpha"], color=TEXT_SECONDARY, lw=1)
    ax.text(looks[-1], sim["alpha"], " 5% promised", va="bottom", fontsize=8.5,
            color=TEXT_SECONDARY)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylim(0, max(sim["naive_by_looks"]) * 1.25)
    ax.set_xticks(looks)
    ax.set_xlabel("Weeks checked so far")
    ax.set_ylabel("A/A tests declared 'significant'")
    ax.legend(fontsize=9, loc="upper left")
    ax.set_title(f"Checking every week turns a 5% error rate into "
                 f"{sim['naive_every_week']:.0%}", pad=22, fontsize=11.5)
    _note(ax, f"{sim['simulations']:,} simulated A/A tests, {sim['per_arm_per_week']:,} customers "
              f"per arm per week, base rate {sim['base_rate']:.0%}")
    return _save(fig, path)


def coupon_test(posterior: np.ndarray, ci: tuple, designs: list[dict], true_uplift: float,
                path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.hist(posterior, bins=80, density=True, color="#cde2fb", edgecolor="none")
    ax.axvspan(ci[0], ci[1], color=SERIES[0], alpha=0.12, label="95% interval (z-test)")
    ax.axvline(true_uplift, color=SERIES[0], lw=2, label=f"simulated truth: +{true_uplift:.0%}")
    for d, color in zip(designs, [TEXT, TEXT_SECONDARY, MUTED], strict=False):
        ax.axvline(d["break_even_uplift"], color=color, lw=1.5)
        ax.text(d["break_even_uplift"], ax.get_ylim()[1] * 0.92,
                f" break-even\n {d['design']}\n +{d['break_even_uplift']:.0%}",
                fontsize=8, color=TEXT, va="top")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.0%}"))
    ax.set_xlabel("Relative uplift of the coupon on the 180-day return rate")
    ax.set_ylabel("Posterior density")
    ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.8))
    ax.set_xlim(min(-0.2, posterior.min()), max(designs[0]["break_even_uplift"] * 1.25,
                                                 np.percentile(posterior, 99.9)))
    ax.set_title("SIMULATED test: the coupon works, but only the cheapest design could pay",
                 pad=22, fontsize=11.5)
    _note(ax, "Simulated data with an assumed true uplift; launch only if the whole interval "
              "is above break-even")
    return _save(fig, path)
