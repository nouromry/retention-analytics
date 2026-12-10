"""The PNG charts of the retention analysis. One message per chart, stated in the title.

Colors are the validated default palette of the dataviz method: the first three categorical slots
(checked for color-blind separation on every pair) and a one-hue blue ramp for magnitudes.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window: works in Dagster, tests and CI

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from analysis import survival  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # blue, orange, aqua
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
# the light half of the ramp: for tables of counts where the numbers are written in the cells
SEQUENTIAL_LIGHT = LinearSegmentedColormap.from_list("blue_light", BLUE_RAMP[:4])

PCT = FuncFormatter(lambda v, _: f"{v:.0%}" if v >= 0.1 or v == 0 else f"{v:.1%}")
PCT1 = FuncFormatter(lambda v, _: f"{v:.1%}")


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": TEXT_SECONDARY,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8, "text.color": TEXT,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "axes.axisbelow": True,
        # "R$ 10 ... R$ 20" would otherwise be read as a math formula between the two $
        "text.parse_math": False,
    })


def _spread_labels(ys: list[float], min_gap: float) -> list[float]:
    """Move end-of-line labels apart so they don't overlap, keeping their order."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    placed = list(ys)
    for a, b in zip(order, order[1:], strict=False):
        placed[b] = max(placed[b], placed[a] + min_gap)
    return placed


def _save(fig: plt.Figure, path: Path, dpi: int = 150) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _note(ax: plt.Axes, text: str) -> None:
    """A secondary line under the title: what is plotted and how to read it."""
    ax.text(0, 1.02, text, transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=9, va="bottom")


def cohort_heatmap(matrix: pd.DataFrame, path: Path) -> Path:
    """Retention per cohort and month since the first purchase. Censored cells stay blank."""
    _style()
    fig, ax = plt.subplots(figsize=(10, 6.2))
    values = matrix.to_numpy(dtype=float)
    vmax = np.nanmax(values) if np.isfinite(values).any() else 0.01
    im = ax.imshow(np.ma.masked_invalid(values), cmap=SEQUENTIAL, vmin=0, vmax=vmax,
                   aspect="auto", interpolation="nearest")
    ax.grid(False)
    ax.set_xticks(range(matrix.shape[1]), [str(c) for c in matrix.columns])
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    ax.set_xlabel("Months since the first purchase (0 = same month, another day)")
    ax.set_ylabel("Cohort (month of the first purchase)")
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    bar = fig.colorbar(im, ax=ax, format=PCT1, fraction=0.035, pad=0.02)
    bar.outline.set_visible(False)
    bar.set_label("Customers who bought again that month", color=TEXT_SECONDARY)
    ax.set_title(f"No cohort ever had more than {vmax:.1%} of its customers buy again in a month",
                 pad=22)
    _note(ax, "Blank cells: months after the end of the analysis window (not observed yet)")
    return _save(fig, path)


def repeat_curve(curve: pd.DataFrame, path: Path, min_cohorts: int = 6) -> Path:
    """Average cumulative repeat rate, weighted by cohort size, with the thin tail shown apart."""
    _style()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    min_cohorts = min(min_cohorts, int(curve.n_cohorts.max()))
    solid = curve[curve.n_cohorts >= min_cohorts]
    tail = curve[curve.months_since_first >= solid.months_since_first.max()]
    ax.plot(solid.months_since_first, solid.cumulative_repeat_rate, color=SERIES[0], lw=2,
            marker="o", ms=4)
    if len(tail) > 1:
        ax.plot(tail.months_since_first, tail.cumulative_repeat_rate, color=SERIES[0], lw=1.2,
                alpha=0.45, marker="o", ms=3)
        last = tail.iloc[-1]
        left = int(last.n_cohorts)
        ax.annotate(f"only {left} cohort{'s' if left > 1 else ''} left", (last.months_since_first,
                    last.cumulative_repeat_rate), xytext=(-4, 10), textcoords="offset points",
                    ha="right", color=TEXT_SECONDARY, fontsize=8.5)
    at12 = curve[curve.months_since_first == 12]
    point = at12.iloc[0] if len(at12) else solid.iloc[-1]
    ax.annotate(f"{point.cumulative_repeat_rate:.1%} after {int(point.months_since_first)} months",
                (point.months_since_first, point.cumulative_repeat_rate), xytext=(0, 12),
                textcoords="offset points", ha="center", color=TEXT, fontsize=9.5)
    ax.set_ylim(0, max(curve.cumulative_repeat_rate.max() * 1.3, 0.01))
    ax.set_xticks(range(0, int(curve.months_since_first.max()) + 1, 3))
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Months since the first purchase")
    ax.set_ylabel("Customers who have bought again")
    ax.set_title(f"Only {point.cumulative_repeat_rate:.1%} of customers buy again within "
                 f"{int(point.months_since_first)} months of their first purchase", pad=22)
    _note(ax, f"Average of all cohorts, weighted by size. Faded: fewer than {min_cohorts} cohorts")
    return _save(fig, path)


def km_by_factor(df: pd.DataFrame, factors: list[str], tables: pd.DataFrame,
                 summary: pd.DataFrame, path: Path, days: int = 365) -> Path:
    """Kaplan-Meier: share with a second purchase over time, one panel per factor."""
    _style()
    fig, axes = plt.subplots(1, len(factors), figsize=(6.2 * len(factors), 4.8), sharey=True,
                             squeeze=False)
    top = max(
        1 - float(survival.fit(df[df[survival.group_column(f)] == g]).survival_function_
                  .loc[:days].iloc[-1, 0])
        for f in factors for g in df[survival.group_column(f)].unique()
    )
    ylim = max(top * 1.25, 0.01)
    for ax, factor in zip(axes[0], factors, strict=True):
        col = survival.group_column(factor)
        t = tables[tables.factor == factor]
        t = t[~t.too_small] if (~t.too_small).any() else t
        # at most 3 groups (all-pairs color-safe), the biggest ones
        groups = t.sort_values("customers", ascending=False).group.head(3).tolist()
        groups.sort(key=lambda g: -float(t.loc[t.group == g, "km_repeat_180d"].iloc[0]))
        ends, labels = [], []
        for color, group in zip(SERIES, groups, strict=False):
            sub = df[df[col] == group]
            sf = survival.fit(sub, str(group)).survival_function_.loc[:days]
            ax.step(sf.index, 1 - sf.iloc[:, 0], where="post", color=color, lw=2,
                    label=str(group))
            ends.append((sf.index[-1], 1 - float(sf.iloc[-1, 0])))
            labels.append(f"{group} ({len(sub):,})")
        placed = _spread_labels([y for _, y in ends], min_gap=ylim * 0.055)
        for (x, y), y_text, label in zip(ends, placed, labels, strict=True):
            ax.annotate(label, (x, y), xytext=(x + days * 0.02, y_text), va="center",
                        color=TEXT, fontsize=9)
        ax.legend(loc="upper left", fontsize=8.5, handlelength=1.5)
        row = summary[summary.factor == factor].iloc[0]
        p = "n/a" if pd.isna(row.p_value) else f"{row.p_value:.4f}"
        ax.set_title(f"{survival.FACTORS[factor]} (log-rank p = {p})",
                     fontsize=10.5, pad=6)
        ax.set_xlim(0, days * 1.32)
        ax.set_xticks(range(0, days + 1, 90))
        ax.set_xlabel("Days since the first purchase")
    axes[0][0].set_ylabel("Customers who have bought again")
    axes[0][0].yaxis.set_major_formatter(PCT)
    axes[0][0].set_ylim(0, ylim)

    lead = summary[summary.factor == factors[0]].iloc[0]
    fig.suptitle(f"{survival.FACTORS[factors[0]]}: '{lead.best_group}' came back "
                 f"{lead.ratio:.2f}x as often as '{lead.worst_group}' within 180 days "
                 f"({lead.best_rate:.1%} vs {lead.worst_rate:.1%})",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.9, "Kaplan-Meier, customers not yet back are counted for as long as we "
             "could watch them. Associations, not causes. (n) = customers",
             color=TEXT_SECONDARY, fontsize=9)
    fig.subplots_adjust(top=0.82, wspace=0.08)
    return _save(fig, path)


def segment_shares(segments: pd.DataFrame, path: Path) -> Path:
    """Share of customers and share of revenue per segment, side by side."""
    _style()
    s = segments.iloc[::-1]  # first segment on top
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, col, title, color in ((axes[0], "pct_customers", "Share of customers", SERIES[0]),
                                  (axes[1], "pct_revenue", "Share of revenue", SERIES[1])):
        ax.barh(s.segment, s[col], color=color, height=0.62)
        for y, v in enumerate(s[col]):
            ax.text(v + 0.006, y, f"{v:.1%}", va="center", fontsize=9, color=TEXT)
        ax.set_title(title, fontsize=10.5)
        ax.xaxis.set_major_formatter(PCT)
        ax.set_xlim(0, s[["pct_customers", "pct_revenue"]].to_numpy().max() * 1.22)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
    gap = segments.assign(gap=segments.pct_revenue - segments.pct_customers)
    best = gap.loc[gap.gap.idxmax()]
    fig.suptitle(f"{best.segment}: {best.pct_customers:.0%} of customers bring "
                 f"{best.pct_revenue:.0%} of the revenue", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.subplots_adjust(top=0.84, wspace=0.08)
    return _save(fig, path)


def recency_monetary_grid(grid: pd.DataFrame, path: Path) -> Path:
    """Customers per recency score (rows) and monetary score (columns)."""
    _style()
    fig, ax = plt.subplots(figsize=(7, 5.4))
    values = grid.to_numpy(dtype=float)
    im = ax.imshow(values, cmap=SEQUENTIAL_LIGHT, vmin=0, vmax=max(values.max(), 1),
                   aspect="auto")
    ax.grid(False)
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, f"{int(v):,}", ha="center", va="center", fontsize=9.5, color=TEXT)
    ax.set_xticks(range(grid.shape[1]), [f"M{c}" for c in grid.columns])
    ax.set_yticks(range(grid.shape[0]), [f"R{r}" for r in grid.index])
    ax.set_xlabel("Spend score (M5 = highest 20%)")
    ax.set_ylabel("Recency score (R5 = most recent 20%)")
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).outline.set_visible(False)
    spread = values.max() / max(values.min(), 1)
    if spread < 1.5:
        title = "Recency and spend are unrelated: every cell holds about the same customers"
    else:
        r, m = np.unravel_index(values.argmax(), values.shape)
        title = f"The biggest group is R{grid.index[r]} x M{grid.columns[m]}"
    ax.set_title(title, pad=22)
    _note(ax, f"Customers per cell; the largest cell is {spread:.2f}x the smallest")
    return _save(fig, path)
