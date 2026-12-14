"""Colours, number formats and the Plotly look of the dashboard: one place for all of them.

Palette (colour-blind checked, the same as the PNG charts of the analysis):
- ACCENT: the series that carries the message;
- CONTEXT: grey for everything shown only for comparison;
- GOOD / BAD: only for good vs bad, and never alone (always with a sign or a word);
- SERIES: up to three categories that need their own colour;
- RAMP: one blue, light to dark, for magnitudes (heatmaps).
"""
import math

import pandas as pd
import plotly.graph_objects as go

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
ACCENT = "#2a78d6"
ACCENT_LIGHT = "#cde2fb"
CONTEXT = "#a9a79f"
GOOD = "#0ca30c"
BAD = "#d03b3b"
SERIES = [ACCENT, "#eb6834", "#1baf7a"]
RAMP = ["#f3f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


# ---------- formats

def _missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def money(x: float, decimals: int = 0) -> str:
    """R$ 1,234,567 (Brazilian reais, thousands separated)."""
    if _missing(x):
        return "–"
    sign = "-" if x < 0 else ""
    return f"{sign}R$ {abs(x):,.{decimals}f}"


def money_short(x: float) -> str:
    """R$ 14.7M, R$ 206k, R$ 950."""
    if _missing(x):
        return "–"
    sign, v = ("-" if x < 0 else ""), abs(x)
    if v >= 1e6:
        return f"{sign}R$ {v / 1e6:.1f}M"
    if v >= 1e4:
        return f"{sign}R$ {v / 1e3:.0f}k"
    return f"{sign}R$ {v:,.0f}"


def pct(x: float, decimals: int | None = None) -> str:
    """12%, 2.0%, 0.35%: fewer decimals for bigger numbers unless asked."""
    if _missing(x):
        return "–"
    if decimals is None:
        decimals = 0 if abs(x) >= 0.1 else (1 if abs(x) >= 0.01 else 2)
    return f"{x:.{decimals}%}"


def points(x: float, decimals: int = 2) -> str:
    """A difference between two percentages, in percentage points: +0.50 pts."""
    return "–" if _missing(x) else f"{x * 100:+.{decimals}f} pts"


def number(x: float) -> str:
    return "–" if _missing(x) else f"{x:,.0f}"


def month(x) -> str:
    """Jan 2018."""
    return pd.Timestamp(x).strftime("%b %Y")


# ---------- Plotly

def style(fig: go.Figure, height: int = 360, legend: bool = True) -> go.Figure:
    """The common look: light surface, recessive grid, no chart title (the page says it)."""
    fig.update_layout(
        height=height, margin={"l": 10, "r": 20, "t": 30, "b": 10},
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font={"family": "Source Sans Pro, sans-serif", "size": 13, "color": TEXT},
        hoverlabel={"bgcolor": "white", "font_size": 13},
        showlegend=legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0, "title": None},
    )
    axes = {"gridcolor": GRID, "linecolor": GRID, "zeroline": False,
            "title_font_color": TEXT_SECONDARY, "tickfont_color": TEXT_SECONDARY}
    fig.update_xaxes(**axes)
    fig.update_yaxes(**axes)
    return fig
