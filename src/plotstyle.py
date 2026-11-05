"""
Shared matplotlib style for the project's notebooks.

Design rules (see the dataviz method the project follows):
- categorical colours are assigned to ENTITIES in a fixed order and never cycled:
  the three information products keep their colours in every chart
  (q=25 blue, q=50 orange, q=75 aqua);
- ordered levels (band width delta, number of bidders n) use ONE hue, light -> dark;
- reference lines (exact results, unconstrained benchmarks) are primary ink, thin;
- 2px lines, >= 8px markers with a surface ring, hairline grid, left/bottom spines only;
- labels and values use text tokens (never the series colour); identity comes from the
  coloured mark beside the text;
- a legend is present for >= 2 series; direct end labels only where they do not collide.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# categorical slots (fixed order)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
Q_COLORS = {25: SERIES[0], 50: SERIES[1], 75: SERIES[2]}
Q_LABELS = {25: "q = 25 (low-rival signal)", 50: "q = 50 (median-rival signal)", 75: "q = 75 (strong-rival signal)"}

# one-hue ordinal ramps (light -> dark); start no lighter than step 250 on the light surface
BLUE_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
ORANGE_RAMP = ["#f6b89c", "#f2946c", "#eb6834", "#c84f20", "#9a3a14", "#6f290d"]
AQUA_RAMP = ["#8fdcc0", "#54c79b", "#1baf7a", "#128c60", "#0b6a48", "#064a32"]

STATUS_GOOD = "#0ca30c"
STATUS_CRITICAL = "#d03b3b"


def ramp(name: str, n: int):
    """n ordered colours from one hue, darkest for the largest level."""
    base = {"blue": BLUE_RAMP, "orange": ORANGE_RAMP, "aqua": AQUA_RAMP}[name]
    if n <= 1:
        return [base[2]]
    idx = np.linspace(0, len(base) - 1, n).round().astype(int)
    return [base[i] for i in idx]


def apply_style():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10.5,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "semibold",
        "axes.titlesize": 12,
        "axes.titlepad": 14,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "lines.linewidth": 2.0,
        "lines.solid_joinstyle": "round",
        "lines.solid_capstyle": "round",
        "lines.markersize": 6,
        "lines.markeredgewidth": 1.5,
        "lines.markeredgecolor": SURFACE,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.labelcolor": INK_2,
        "figure.dpi": 110,
        "figure.constrained_layout.use": True,
    })


def titles(ax, title: str, subtitle: str | None = None):
    """Left-aligned title with an optional secondary-ink subtitle underneath."""
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="semibold", pad=22 if subtitle else 12)
    if subtitle:
        ax.text(0.0, 1.03, subtitle, transform=ax.transAxes, ha="left", va="bottom", color=INK_2, fontsize=9.5)


def end_label(ax, x, y, text, color=INK_2, dx=0.01, **kw):
    """Direct label at the end of a line, in text ink (identity comes from the line)."""
    ax.annotate(text, xy=(x, y), xytext=(dx, 0), textcoords="offset fontsize", ha="left", va="center",
                color=color, fontsize=9.5, annotation_clip=False, **kw)


def note(ax, x, y, text, dx=0, dy=1.2, ha="left", color=INK_2):
    """Small annotation near a point, offset in font-size units."""
    ax.annotate(text, xy=(x, y), xytext=(dx, dy), textcoords="offset fontsize", ha=ha, va="bottom",
                color=color, fontsize=9, arrowprops=None)


def reference_line(ax, y=None, x=None, label=None, color=INK):
    """Thin primary-ink reference line (an exact result or a benchmark)."""
    if y is not None:
        ax.axhline(y, color=color, lw=1.0, zorder=1, label=label)
    if x is not None:
        ax.axvline(x, color=color, lw=1.0, zorder=1, label=label)


def clean_axes(ax, xlabel=None, ylabel=None, zero_line=True):
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.spines["left"].set_visible(False)
    if zero_line:
        ax.axhline(0, color=AXIS, lw=1.0, zorder=0)
    ax.margins(x=0.02)


def pct_axis(ax, axis="y", decimals=0):
    fmt = mpl.ticker.PercentFormatter(xmax=1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def legend_outside(ax, **kw):
    return ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0, **kw)
