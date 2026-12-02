"""Main and supplementary publication figures.

Every figure is drawn at its printed width with one house style, so the PDFs
enter the manuscript without rescaling. Run `python figures.py --all`
to write every PDF to figures/, or `python figures.py --figure main_03` for one.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h3
import matplotlib as mpl

if __name__ == "__main__":
    mpl.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, NullLocator
from pyproj import Transformer
from scipy.stats import gaussian_kde, rankdata

from pipeline import DATA, ROOT, read_values

# ----------------------------------------------------------------------------
# House style
# ----------------------------------------------------------------------------

# printed text width in inches
TEXTW = 7.0

SERIF = ["Liberation Serif", "Times New Roman", "TeX Gyre Termes", "DejaVu Serif"]

STYLE = {
    "font.family": "serif",
    "font.serif": SERIF,
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "legend.title_fontsize": 8,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#222222",
    "axes.labelcolor": "#222222",
    "text.color": "#222222",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "xtick.bottom": True,
    "ytick.left": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "xtick.major.pad": 3,
    "ytick.major.pad": 3,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "lines.markeredgewidth": 0.45,
    "lines.markeredgecolor": "#222222",
    "lines.solid_joinstyle": "round",
    "lines.solid_capstyle": "round",
    "lines.dash_joinstyle": "round",
    "lines.dash_capstyle": "round",
    "errorbar.capsize": 2,
    "legend.frameon": True,
    "legend.fancybox": False,
    "legend.edgecolor": "k",
    "legend.facecolor": "white",
    "legend.framealpha": 1.0,
    "legend.borderpad": 0.4,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.3,
    "legend.borderaxespad": 0.5,
    "patch.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "axes.unicode_minus": True,
}

# Dark2, in its published order
DARK2 = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a",
         "#66a61e", "#e6ab02", "#a6761d", "#666666"]
INK = "#222222"
GREY = "#8c8c8c"
LIGHT = "#d9d9d9"
HIGHLIGHT = "#fbd679"

# world regions, with Australia and New Zealand last and drawn in grey
REGIONS = [
    "Central and Southern Asia",
    "Eastern and South-Eastern Asia",
    "Europe",
    "Latin America and the Caribbean",
    "Northern Africa and Western Asia",
    "Northern America",
    "Sub-Saharan Africa",
    "Australia and New Zealand",
]
REGION_COLORS = dict(zip(REGIONS, DARK2))

# one colour per category, shared by every figure
COLORS = {
    **REGION_COLORS,
    # link types and outcome sources
    "direct": DARK2[0],
    "component": DARK2[2],
    "io": DARK2[0],
    "open_buildings": DARK2[2],
    # before and after the origin year
    "before": DARK2[6],
    "after": DARK2[1],
    "adjusted": DARK2[0],
    # distance models
    "power": DARK2[0],
    "exponential": DARK2[1],
    # persistence
    "persistent": DARK2[0],
    "transient": DARK2[1],
    # network measures
    "reach": DARK2[0],
    "empty": DARK2[1],
    # city size terciles and periods
    "small": DARK2[0],
    "medium": DARK2[1],
    "large": DARK2[2],
    "2012-2018": DARK2[3],
    "2016-2022": DARK2[4],
    "2020-2025": DARK2[6],
}


def configure():
    """apply the house style"""
    mpl.rcdefaults()
    mpl.rcParams.update(STYLE)


def panel_label(ax, label, dx=-11, dy=7, **kw):
    """panel label in parentheses outside the axes, offset in points"""
    ax.annotate(f"({label})", (0, 1), xycoords="axes fraction", xytext=(dx, dy),
                textcoords="offset points", ha="right", va="bottom",
                fontsize=10, annotation_clip=False, **kw)


def smooth_line(ax, x, y, *, logx=False, logy=False, n=200, **kw):
    """monotone cubic (PCHIP) curve through measured points"""
    from scipy.interpolate import PchipInterpolator

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    good = np.isfinite(x) & np.isfinite(y)
    if logy:
        good &= y > 0
    if logx:
        good &= x > 0
    lines = []
    breaks = np.flatnonzero(~good)
    for seg in np.split(np.arange(len(x)), breaks):
        seg = seg[good[seg]]
        if len(seg) < 2:
            continue
        xs = np.log10(x[seg]) if logx else x[seg]
        ys = np.log10(y[seg]) if logy else y[seg]
        grid = np.linspace(xs[0], xs[-1], n)
        fit = PchipInterpolator(xs, ys)(grid) if len(seg) > 2 else np.interp(grid, xs, ys)
        gx = 10 ** grid if logx else grid
        gy = 10 ** fit if logy else fit
        lines += ax.plot(gx, gy, marker="", **kw)
        kw.pop("label", None)
    return lines


def reference_line(ax, value, axis="y", **kw):
    """thin grey dotted reference line"""
    style = dict(color=GREY, lw=0.7, ls=":", zorder=0)
    style.update(kw)
    return (ax.axhline if axis == "y" else ax.axvline)(value, **style)


def dodge(x, k, n, *, logx=False, width=0.12):
    """offset series k of n sideways so markers and error bars do not overlap"""
    x = np.asarray(x, float)
    shift = (k - (n - 1) / 2) * width / max(n - 1, 1)
    return x * 10 ** shift if logx else x + shift


PREPARED = DATA / "prepared"
FIGURES = ROOT / "figures"
NETWORKS = DATA / "global_networks"
RESULTS = ROOT / "results"
PLOT_JITTER_SEED = 20260925

# sequential maps: radiance under the networks and RMI percentile of each link
NTL_CMAP = mpl.colormaps["cividis"]
EDGE_CMAP = LinearSegmentedColormap.from_list(
    "rmi", ["#fbe3ef", "#f4a6c9", "#e7298a", "#8e0f52"])
RADIANCE_LABEL = r"Mean radiance (nW cm$^{-2}$ sr$^{-1}$)"


def save_publication(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    return fig


def no_minor(ax, axis="both"):
    """remove minor ticks on categorical or image axes"""
    if axis in ("x", "both"):
        ax.xaxis.set_minor_locator(NullLocator())
    if axis in ("y", "both"):
        ax.yaxis.set_minor_locator(NullLocator())


def violin(ax, values, position, color, *, width=0.6, alpha=0.35):
    """horizontal KDE violin with country points, median and IQR"""
    raw = np.asarray(values, dtype=float)
    raw = raw[np.isfinite(raw)]
    if not len(raw):
        return
    q = np.quantile(raw, [0.25, 0.5, 0.75])
    if len(np.unique(raw)) > 2 and np.std(raw) > 1e-10:
        grid = np.linspace(raw.min(), raw.max(), 240)
        kde = gaussian_kde(raw, bw_method="scott")
        density = kde(grid)
        spread = density / density.max() * width / 2
        ax.fill_between(grid, position - spread, position + spread, facecolor=color,
                        edgecolor=color, lw=0.6, alpha=alpha, zorder=2)
    offsets = ((np.arange(len(raw)) * 0.618033988749895) % 1 - 0.5) * width * 0.6
    ax.scatter(raw, position + offsets, s=3, c=color, alpha=0.45, lw=0,
               rasterized=True, zorder=3)
    ax.plot(q[[0, 2]], [position, position], color=INK, lw=1.8, zorder=4)
    ax.plot(q[1], position, "o", ms=3.5, mfc="white", mec=INK, mew=0.7, zorder=5)


# ----------------------------------------------------------------------------
# maps
# ----------------------------------------------------------------------------

def _footprints(nodes):
    """planar coordinates and H3 hexagon outlines for every analysed cell"""
    coords = nodes[["x_km", "y_km"]].to_numpy(float)
    ll = np.asarray([h3.cell_to_latlng(str(c)) for c in nodes.cell_id])
    lat0, lon0 = ll.mean(axis=0)
    xscale = 111.320 * np.cos(np.radians(lat0))
    computed = np.column_stack(((ll[:, 1] - lon0) * xscale, (ll[:, 0] - lat0) * 110.574))
    shift = np.mean(coords - computed, axis=0)
    polygons = []
    for cell in nodes.cell_id:
        boundary = np.asarray(h3.cell_to_boundary(str(cell)))
        polygons.append(np.column_stack(((boundary[:, 1] - lon0) * xscale,
                                         (boundary[:, 0] - lat0) * 110.574)) + shift)
    return coords, polygons


def network(ax, nodes, edges, norm):
    """draw links over the analysed H3 cells, coloured by mean radiance"""
    coords, polygons = _footprints(nodes)
    lookup = {str(c): i for i, c in enumerate(nodes.cell_id)}
    values = nodes["mean_ntl"].to_numpy(float)
    observed = np.isfinite(values) & (values > 0)
    facecolors = NTL_CMAP(norm(np.where(observed, values, 1.0)))
    facecolors[~observed] = mpl.colors.to_rgba("#e4e4e4")
    ax.add_collection(PolyCollection(polygons, facecolors=facecolors, edgecolors=facecolors,
                                     linewidths=0.2, zorder=0, clip_on=False))
    if len(edges):
        ia = edges.source.astype(str).map(lookup).to_numpy()
        ib = edges.target.astype(str).map(lookup).to_numpy()
        segments = np.stack([coords[ia.astype(int)], coords[ib.astype(int)]], axis=1)
        weights = edges.weight.to_numpy(float)
        percentile = (rankdata(weights, method="average") - 0.5) / len(weights)
        order = np.argsort(percentile, kind="stable")
        p = percentile[order]
        colors = EDGE_CMAP(p)
        colors[:, 3] = 0.55 + 0.45 * p
        ax.add_collection(LineCollection(segments[order], colors=colors,
                                         linewidths=0.3 + 0.7 * p ** 2,
                                         capstyle="round", zorder=2))
    active = nodes.degree.to_numpy() > 0
    ax.scatter(*coords[active].T, s=2.0, color="white", lw=0, alpha=0.85, zorder=5)
    vertices = np.concatenate(polygons)
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    span = upper - lower
    pad = 0.005 * span.max()
    ax.set(xlim=(lower[0] - pad, upper[0] + pad), ylim=(lower[1], upper[1]), aspect="equal")
    ax.axis("off")
    length = max(v for v in [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200]
                 if v <= max(span) * 0.25)
    x0, y0 = lower[0] + 0.03 * span[0], lower[1] + 0.7 * span[1]
    ax.plot([x0, x0 + length], [y0, y0], color=INK, lw=1.2, solid_capstyle="butt")
    ax.annotate(f"{length:g} km", (x0 + length / 2, y0), xytext=(0, 2),
                textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax.annotate("", xy=(0.08, 0.95), xytext=(0.08, 0.85), xycoords="axes fraction",
                textcoords="axes fraction",
                arrowprops={"arrowstyle": "-|>", "lw": 0.7, "color": INK,
                            "mutation_scale": 7, "shrinkA": 0, "shrinkB": 0})
    ax.text(0.08, 0.965, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8)


def radiance_norm(nodes):
    """logarithmic scale of the mean radiance of the cells"""
    values = nodes["mean_ntl"].to_numpy(float)
    values = values[np.isfinite(values) & (values > 0)]
    return mpl.colors.LogNorm(max(values.min(), 1e-2), values.max())


def radiance_bar(cax, norm):
    cb = plt.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=NTL_CMAP), cax=cax)
    cb.ax.tick_params(labelsize=8, which="both", direction="out")
    cb.set_label(RADIANCE_LABEL.replace(" (", "\n("), fontsize=8, labelpad=2)
    cb.outline.set_linewidth(0.5)
    return cb


def rmi_bar(cax):
    cb = plt.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 100),
                                            cmap=EDGE_CMAP), cax=cax,
                      orientation="horizontal")
    cb.set_ticks([0, 50, 100])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=8, direction="out")
    cb.set_label("RMI percentile of link", fontsize=8, labelpad=2)
    cb.outline.set_linewidth(0.5)
    return cb


# ----------------------------------------------------------------------------
# Fig. 1 (framework)
# ----------------------------------------------------------------------------

# months of anomalous brightening in the three illustrative districts of each city
HISTORY_PEAKS = {"A": [[6, 17, 28], [6, 17, 28], [6, 17, 28]],
                 "B": [[4, 22], [11, 30], [16, 26]]}
# linked groups of the illustrative grid in axial hexagon coordinates, and the
# links between groups that are present in City A only
HEX_GROUPS = [[(-2, 1), (-2, 2), (-1, 1)],
              [(0, -2), (1, -2), (1, -1)],
              [(1, 1), (2, 0), (2, 1), (1, 2)]]
HEX_BRIDGES = [((-2, 2), (0, -2)), ((1, -2), (2, 0)), ((2, 1), (-1, 1))]
SCHEMATIC_SEED = 20261125


def illustrative_histories(ax, peaks, color, title, rng):
    """three district histories with brightening in the given months"""
    months = np.arange(36)
    for row, active in enumerate(peaks):
        noise = np.convolve(rng.normal(0, 0.3, len(months) + 4), np.ones(5) / 5, mode="valid")
        series = noise - 1.7 * row
        series[active] += 1.0
        ax.plot(months, series, color=color, lw=1.0)
        ax.plot(months[active], series[active], "o", ms=3, color=color, mec=INK, mew=0.5)
    for month in np.unique(np.concatenate(peaks)):
        ax.axvline(month, color=GREY, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.set(xlim=(-1, 36), ylim=(-4.2, 1.5), xticks=[], yticks=[])
    for side in ["left", "right", "top"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#a9adad")
    ax.set_xlabel("Month", labelpad=2)
    ax.set_title(title, color=color, fontweight="bold", fontsize=10, pad=1)


def illustrative_network(ax, color, bridges=()):
    """hexagonal grid with three linked groups and optional links between them"""
    from itertools import combinations

    def centre(q, r):
        return 1.5 * q, -np.sqrt(3) * (r + q / 2)

    cells = [(q, r) for q in range(-3, 4) for r in range(-3, 4) if abs(q + r) <= 3]
    linked = {cell for group in HEX_GROUPS for cell in group}
    angles = np.arange(6) * np.pi / 3
    corners = np.column_stack([np.cos(angles), np.sin(angles)])
    ax.add_collection(PolyCollection(
        [corners + centre(*cell) for cell in cells],
        facecolors=[color if cell in linked else "#b7bfbb" for cell in cells],
        edgecolors="white", linewidths=0.8))
    pairs = [pair for group in HEX_GROUPS for pair in combinations(group, 2)]
    # links in a dark shade of the city's colour
    shade = 0.45 * np.asarray(mpl.colors.to_rgb(color))
    ax.add_collection(LineCollection(
        [[centre(*a), centre(*b)] for a, b in pairs + list(bridges)],
        colors=[shade], linewidths=0.84, capstyle="round"))
    ax.plot(*np.array([centre(*cell) for cell in sorted(linked)]).T, "o", ms=2.3,
            color=shade, mec="none")
    ax.set(xlim=(-5.6, 5.6), ylim=(-6.2, 6.2), aspect="equal")
    ax.axis("off")


def plot_main_01(construction, nodes, edges):
    """Fig. 1: two illustrative cities and the construction of the Nagpur network"""
    configure()
    z = construction
    months = pd.to_datetime(z["months"])
    residual = z["residual"].T
    scale = max(float(residual.std()), 1e-9)
    activation = z["activation"].T
    cell_ids = list(z["cell_ids"])
    order = nodes.sort_values(["degree", "cell_id"], ascending=[False, True])["cell_id"].tolist()
    keep = [c for c in order if c in cell_ids][:46]
    columns = [cell_ids.index(c) for c in keep]
    dates = months[1:]

    fig = plt.figure(figsize=(TEXTW, 5.7))
    top = fig.add_gridspec(1, 5, width_ratios=[1.3, 1.3, 0.1, 1, 1], left=0.03, right=0.97,
                           bottom=0.755, top=0.955, wspace=0.12)
    grid = fig.add_gridspec(2, 2, left=0.075, right=0.598, bottom=0.08, top=0.655,
                            hspace=0.55, wspace=0.36)

    rng = np.random.default_rng(SCHEMATIC_SEED)
    for column, (city, color) in enumerate([("A", DARK2[2]), ("B", DARK2[0])]):
        ax = fig.add_subplot(top[0, column])
        illustrative_histories(ax, HISTORY_PEAKS[city], color, f"City {city}", rng)
        if city == "A":
            panel_label(ax, "a", dx=8, dy=14)
            ax.annotate("Anomalous brightening", (0, 1), xycoords="axes fraction",
                        xytext=(11, 14), textcoords="offset points", ha="left", va="bottom",
                        fontsize=10)
        ax = fig.add_subplot(top[0, column + 3])
        illustrative_network(ax, color, HEX_BRIDGES if city == "A" else ())
        if city == "A":
            ax.annotate("Coactivation links", (0, 1), xycoords="axes fraction",
                        xytext=(-4, 14), textcoords="offset points", ha="left", va="bottom",
                        fontsize=10)

    ax = fig.add_subplot(grid[0, 0])
    for column in columns[1:8]:
        ax.plot(dates, residual[:, column], lw=0.45, color="#b5b5b5", zorder=1)
    lead = columns[0]
    ax.plot(dates, residual[:, lead], lw=0.8, color=INK, zorder=2)
    on = activation[:, lead].astype(bool)
    ax.plot(dates[on], residual[on, lead], "o", ms=3.2, color=DARK2[2], mec=INK, mew=0.4,
            zorder=4, label="Activation")
    ax.axhline(scale, color=DARK2[3], lw=1.0, ls="--", zorder=3, label="Activation\nthreshold $\\sigma_c$")
    ax.set_xlim(pd.Timestamp("2022-01-01"), pd.Timestamp("2025-12-31"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    ax.set_xlabel("Year")
    ax.set_ylabel(r"Residual $r_{ci}(t)$")
    ymax = np.nanmax(np.abs(residual[:, columns[:8]]))
    ax.set_ylim(-1.05 * ymax, 1.75 * ymax)
    ax.legend(loc="upper right", ncol=2, columnspacing=0.6, handlelength=1.1,
              handletextpad=0.35, markerscale=0.85, fontsize=6.4, labelspacing=0.1,
              borderpad=0.2, borderaxespad=0.3)
    panel_label(ax, "b", dx=-30)

    # the cell of panel (b) as a highlighted strip above the others
    spec = grid[0, 1].subgridspec(2, 1, height_ratios=[3, len(columns) - 1], hspace=0.05)
    span = [mdates.date2num(dates[0]), mdates.date2num(dates[-1])]
    strip = fig.add_subplot(spec[0])
    strip.imshow(activation[:, columns[:1]].T, aspect="auto", interpolation="nearest",
                 cmap=mpl.colors.ListedColormap([HIGHLIGHT, DARK2[2]]), vmin=0, vmax=1,
                 extent=span + [0.5, -0.5])
    strip.set(xticks=[], yticks=[])
    no_minor(strip)
    for spine in strip.spines.values():
        spine.set_linewidth(1.0)
    strip.annotate("", (0, 0.5), xycoords="axes fraction", xytext=(-13, 0),
                   textcoords="offset points", annotation_clip=False,
                   arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2, mutation_scale=10,
                                   shrinkA=0, shrinkB=0))
    panel_label(strip, "c", dx=-14)
    ax = fig.add_subplot(spec[1])
    ax.imshow(activation[:, columns[1:]].T, aspect="auto",
              cmap=mpl.colors.ListedColormap(["#f2f2f2", DARK2[2]]), vmin=0, vmax=1,
              interpolation="nearest", extent=span + [len(columns) - 1.5, -0.5])
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    ax.set_yticks([])
    no_minor(ax, "y")
    ax.set_xlabel("Year")
    ax.set_ylabel("Cell, by number of links", fontsize=8.6)
    ax.yaxis.set_label_coords(-0.06, 0.5)

    ax = curve_ax = fig.add_subplot(grid[1, :])
    curve = np.asarray(z["dl_curve"], float)
    star = int(np.argmin(curve))
    ax.plot(np.arange(len(curve)), curve, lw=2.0, color=DARK2[2])
    reference_line(ax, star, axis="x")
    ax.plot([star], [curve[star]], "o", color=DARK2[3], ms=4.5, zorder=4)
    ax.annotate(rf"$E_c^{{*}}={star}$", (star, curve[star]), xytext=(7, -7),
                textcoords="offset points", ha="left", va="top", fontsize=9)
    ax.set_xlim(0, 720)
    shown = curve[:721]
    ax.set_ylim(shown.min() * 1.75, shown.max() + 0.45 * abs(shown.min()))
    reference_line(ax, 0)
    ax.set_xlabel(r"Number of links $E$")
    ax.set_ylabel(r"$\mathcal{L}_c(E)$ (nats)")
    panel_label(ax, "d", dx=-30)

    # map from the top of (b) and (c) to the axis of (d), colour bars in its empty corner
    ax = fig.add_axes([0, 0, 1, 1])
    norm = radiance_norm(nodes)
    network(ax, nodes, edges, norm)
    top, bottom = 0.655, 0.08
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    width, height = fig.get_size_inches()
    ax.set_position([0.623, bottom, (top - bottom) * height / width * (x1 - x0) / (y1 - y0),
                     top - bottom])
    panel_label(ax, "e", dx=-4, dy=7)
    cb = rmi_bar(ax.inset_axes([0.6, 0, 0.32, 0.02]))
    cb.ax.tick_params(length=2, pad=1)
    radiance_bar(ax.inset_axes([0.765, 0.12, 0.04, 0.29]), norm)
    fig.canvas.draw()
    label = curve_ax.xaxis.label.get_window_extent().transformed(fig.transFigure.inverted())
    cb.ax.xaxis.set_label_coords(0.5, (label.y0 + label.y1) / 2, transform=mpl.transforms.
                                 blended_transform_factory(cb.ax.transAxes, fig.transFigure))
    cb.ax.xaxis.label.set_va("center")
    return save_publication(fig, "main_01")


# ----------------------------------------------------------------------------
# Fig. 2 (functions and later development)
# ----------------------------------------------------------------------------

PREORIGIN_SOURCES = [
    ("io_lulc_built_capped", "IO built area"),
    ("open_buildings_adjusted_count", "Open Buildings building count"),
    ("glcfcs_impervious", "GLC-FCS impervious area"),
]


PREORIGIN_ARMS = [
    ("preorigin", "Prior coherence (before origin year)", COLORS["before"], "s"),
    ("unadjusted", "After origin year", COLORS["after"], "o"),
    ("adjusted", "After, adjusted for prior coherence", COLORS["adjusted"], "^"),
]

# vertical distance between the rows of Fig. 2, in data units
ROW_STEP = 1.45


def row_label(ax, y, text):
    """row name inside the axes at its right edge, above the row's data"""
    ax.text(0.975, y, text, transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=8.5, zorder=9, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))


def categorical_axis(ax, xlabel):
    """hide the y axis of a panel whose rows are named inside it"""
    ax.set_yticks([])
    no_minor(ax, "y")
    ax.tick_params(axis="y", which="both", right=False, left=False)
    reference_line(ax, 0, axis="x")
    ax.set_xlabel(xlabel)


def contrast_panel(ax, rows, xlabel):
    """country violins with the median contrast and its 95% interval above each"""
    for j, (vals, r, color, label) in enumerate(rows):
        y = j * ROW_STEP
        violin(ax, vals, y, color, width=0.62)
        v = r["estimate"]
        ax.plot(v, y - 0.42, "D", ms=3.4, mfc=color, mec=INK, mew=0.5, zorder=7)
        ax.errorbar(v, y - 0.42, xerr=[[v - r["ci_low"]], [r["ci_high"] - v]], fmt="none",
                    ecolor=INK, elinewidth=1.0, capsize=3, capthick=1.0, zorder=8)
        row_label(ax, y - 0.74, label)
    ax.set_ylim((len(rows) - 1) * ROW_STEP + 0.5, -0.98)
    categorical_axis(ax, xlabel)


def preorigin_panel(ax, contrasts):
    """prior, unadjusted and adjusted country contrasts by outcome source"""
    order = [(key, label) for key, label in PREORIGIN_SOURCES if key in contrasts]
    offsets = [-0.12, 0.17, 0.46]
    for (arm, name, colour, marker), dy in zip(PREORIGIN_ARMS, offsets):
        for g, (key, _) in enumerate(order):
            e = contrasts[key if arm == "unadjusted" else f"{key}__{arm}"]
            v = e["estimate"]
            y = g * ROW_STEP + dy
            ax.errorbar(v, y, xerr=[[max(v - e["ci_low"], 0)], [max(e["ci_high"] - v, 0)]],
                        fmt=marker, color=colour, mec=INK, mew=0.45, ms=4, lw=1.1,
                        capsize=2.5, zorder=3, label=name if g == 0 else None)
    for g, (_, label) in enumerate(order):
        row_label(ax, g * ROW_STEP - 0.42, label)
        if g:
            ax.axhline(g * ROW_STEP - 0.74, color=LIGHT, lw=0.6, zorder=0)
    ax.set_xlim(-0.02, 0.36)
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_ylim((len(order) - 1) * ROW_STEP + 2.05, -0.62)
    categorical_axis(ax, "Excess coherence")
    ax.legend(loc="lower right", fontsize=7, handlelength=1.2, handletextpad=0.4,
              labelspacing=0.15, borderpad=0.35, borderaxespad=0.35)


def plot_main_02(countries, physical_countries, contrasts):
    """Fig. 2: shared functions, later co-development and prior coherence"""
    configure()
    height = 2.7
    fig = plt.figure(figsize=(TEXTW, height))
    grid = fig.add_gridspec(1, 3, left=0.035, right=0.985, bottom=0.51 / height,
                            top=1 - 0.18 / height, wspace=0.12)
    ax = fig.add_subplot(grid[0, 0])
    rows = []
    for key, color, label in [("edge", COLORS["direct"], "Linked pairs"),
                              ("component", COLORS["component"], "Pairs in the same group")]:
        vals = countries.loc[countries.relation_type.eq(key), "difference"]
        rows.append((vals, contrasts["osm_" + key], color, label))
    contrast_panel(ax, rows, "Excess functional similarity")
    panel_label(ax, "a", dx=-2, dy=4)

    ax = fig.add_subplot(grid[0, 1])
    rows = []
    for key, color, label in [("io_lulc_built_capped", COLORS["io"], "IO built area"),
                              ("open_buildings_adjusted_count", COLORS["open_buildings"],
                               "Open Buildings building count")]:
        vals = physical_countries[key].country_repeated_origin_effect
        rows.append((vals, contrasts[key], color, label))
    contrast_panel(ax, rows, r"Excess coherence")
    panel_label(ax, "b", dx=-2, dy=4)

    ax = fig.add_subplot(grid[0, 2])
    preorigin_panel(ax, contrasts)
    panel_label(ax, "c", dx=-2, dy=4)
    return save_publication(fig, "main_02")


# ----------------------------------------------------------------------------
# Fig. 3 (common form)
# ----------------------------------------------------------------------------

def _trimmed(curve, n):
    """keep a survival curve only where at least 20 cells lie above the threshold"""
    y = np.array(curve, float)
    return np.where(y * n >= 20, y, np.nan)


def plot_main_03(degree, distance):
    """Fig. 3: rescaled degree distributions and distance profiles across cities"""
    configure()
    fig, axes = plt.subplots(2, 2, figsize=(TEXTW, 5.2))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.085, top=0.965, wspace=0.28,
                        hspace=0.36)
    grid = np.array(degree["grid"])
    null = np.array(degree["ccdf_null"])

    ax = axes[0, 0]
    for r in REGIONS:
        if r in degree["ccdf_region"]:
            ax.plot(grid, _trimmed(degree["ccdf_region"][r], degree["n_region"][r]),
                    color=REGION_COLORS[r], lw=1.2, label=r)
    ax.plot(grid, _trimmed(null, degree["n_cells"]), color=INK, lw=1.1, ls="--",
            label="Random graph")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlim=(0.1, 10), ylim=(1e-4, 1.5), xlabel=r"Rescaled degree $k/\langle k\rangle$",
           ylabel=r"Fraction of linked cells above")
    ax.legend(loc="lower left", fontsize=7.5)
    panel_label(ax, "a", dx=-30)

    ax = axes[0, 1]
    for g in ["small", "medium", "large"]:
        ax.plot(grid, _trimmed(degree["ccdf_size"][g], degree["n_size"][g]), color=COLORS[g],
                lw=1.2, label=f"{g.capitalize()} cities")
    for g in ["2012-2018", "2016-2022", "2020-2025"]:
        ax.plot(grid, _trimmed(degree["ccdf_period"][g], degree["n_period"][g]),
                color=COLORS[g], lw=1.2, ls=":", label=g.replace("-", "–"))
    ax.plot(grid, _trimmed(null, degree["n_cells"]), color=INK, lw=1.1, ls="--",
            label="Random graph")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlim=(0.1, 10), ylim=(1e-4, 1.5), xlabel=r"Rescaled degree $k/\langle k\rangle$",
           ylabel=r"Fraction of linked cells above")
    ax.legend(loc="lower left", fontsize=7.5)
    panel_label(ax, "b", dx=-30)

    for ax, key, letter, xlabel, ylabel in [
        (axes[1, 0], "km", "c", r"Separation, $d$ (km)",
         r"Relative connection probability, $\gamma_c(d)$"),
        (axes[1, 1], "scaled", "d", r"Scaled separation, $s$",
         r"Relative connection probability, $\gamma_c(s)$"),
    ]:
        d = distance[key]
        x = np.array(d["centres"])
        m = np.array(d["master"])
        ok = np.isfinite(m)
        if key == "scaled":
            ok[-1] = False
        shown = [r for r in REGIONS if r in d["region_medians"]]
        for k, r in enumerate(shown):
            y = 10 ** np.array(d["region_medians"][r], float)
            xr = dodge(x, k + 1, len(shown) + 2, logx=True, width=0.22)
            ax.plot(xr[ok], y[ok], "o", ms=2.8, color=REGION_COLORS[r], mec="none",
                    alpha=0.9, zorder=2)
        lo = 10 ** np.array(d["q25"])
        hi = 10 ** np.array(d["q75"])
        mid = 10 ** m
        ax.errorbar(x[ok], mid[ok], yerr=[(mid - lo)[ok], (hi - mid)[ok]], fmt="o", color=INK,
                    mfc="white", mec=INK, ms=4, mew=0.8, lw=0.9, capsize=2.5, zorder=4,
                    label="Common profile\n(median and IQR)")
        ax.plot([], [], "o", ms=2.8, color="#999999", mec="none", label="World region medians")
        reference_line(ax, 1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.text(0.96, 0.95, f"$R^2={d['R2']:.2f}$", transform=ax.transAxes, ha="right",
                va="top", fontsize=9)
        panel_label(ax, letter, dx=-30)
    axes[1, 0].set_ylim(0.1, 30)
    axes[1, 1].set_ylim(0.1, 30)
    axes[1, 0].legend(loc="lower left", fontsize=7.5)
    return save_publication(fig, "main_03")


# ----------------------------------------------------------------------------
# Fig. 4 (persistence)
# ----------------------------------------------------------------------------

def plot_main_04(persistence):
    """Fig. 4: recurrence of links between windows against the distance-matched baseline"""
    configure()
    pers = persistence
    fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 2.45))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19, top=0.93, wspace=0.36)
    lag = np.array(pers["lag"])

    ax = axes[0]
    ax.axvspan(0.5, 3.5, color=LIGHT, alpha=0.5, lw=0, zorder=0)
    med = np.array(pers["jac_med"])
    ax.errorbar(lag, med, yerr=[med - np.array(pers["jac_q25"]), np.array(pers["jac_q75"]) - med],
                fmt="o", color=COLORS["persistent"], mec=INK, ms=4, lw=0.9, capsize=2.5,
                zorder=3, label="Observed")
    ax.plot(lag, pers["null_dist_med"], color=INK, lw=1.0, ls="--",
            label="Distance-matched baseline")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper right", fontsize=7.5)
    ax.text(2.05, 0.0026, "overlapping\nmonths", ha="center", va="bottom", fontsize=6.2)
    ax.set_yscale("log")
    ax.set(xlim=(0.5, 10.5), ylim=(2e-3, 0.6), xlabel="Years between windows",
           ylabel=r"Overlap, Jaccard index $J$")
    ax.set_xticks([1, 4, 7, 10])
    panel_label(ax, "a", dx=-30)

    ax = axes[1]
    ax.axvspan(0.5, 3.5, color=LIGHT, alpha=0.5, lw=0, zorder=0)
    shown = [r for r in REGIONS if r in pers["norm_region"]]
    for k, r in enumerate(shown):
        ax.plot(dodge(lag, k + 1, len(shown) + 2, width=0.6), pers["norm_region"][r], "o",
                ms=2.8, color=REGION_COLORS[r], mec="none", alpha=0.9, zorder=2)
    nm = np.array(pers["norm_med"])
    ax.errorbar(lag, nm, yerr=[nm - np.array(pers["norm_q25"]), np.array(pers["norm_q75"]) - nm],
                fmt="o", color=INK, mfc="white", mec=INK, ms=4, mew=0.8, lw=0.9, capsize=2.5,
                zorder=4)
    ax.set(xlim=(0.5, 10.5), ylim=(0, 1.35), xlabel="Years between windows",
           ylabel="Overlap relative to windows 1 year apart")
    ax.yaxis.label.set_size(8.1)
    ax.set_xticks([1, 4, 7, 10])
    panel_label(ax, "b", dx=-30)

    ax = axes[2]
    b = np.array(pers["Lbins"])
    for key, label in [("transient", "Transient"), ("persistent", "Persistent")]:
        h = pers["L_tr_hist" if key == "transient" else "L_pers_hist"]
        if key == "persistent":
            ax.stairs(h, b, fill=True, color=COLORS[key], alpha=0.3, lw=0)
        ax.stairs(h, b, color=COLORS[key], lw=2.0, label=label, zorder=3)
    top = 1.18 * max(max(pers["L_tr_hist"]), max(pers["L_pers_hist"]))
    for key, value in [("persistent", pers["Lp_med"]), ("transient", pers["Lt_med"])]:
        ax.axvline(value, color=COLORS[key], lw=0.9, ls=":", zorder=2)
    ax.set_xscale("log")
    ax.set(xlim=(b[1], b[-1]), ylim=(0, top), xlabel=r"Scaled separation of link, $s$",
           ylabel="Density")
    ax.legend(loc="upper right", fontsize=7.5)
    panel_label(ax, "c", dx=-30)
    return save_publication(fig, "main_04")


# ----------------------------------------------------------------------------
# Supplementary Fig. S1 (geography)
# ----------------------------------------------------------------------------

def plot_supp_01(data):
    """Supplementary Fig. S1: geography of the 2022 to 2025 networks, sized by reach"""
    configure()
    data = data.loc[data.status.isin(["valid_nonempty", "valid_empty"])
                    & data.window_index.eq(10)].sort_values("reach")
    import geopandas as gpd
    projection = "ESRI:54030"
    land = gpd.read_parquet(DATA / "spatial/natural_earth_land.parquet").to_crs(projection)
    transform = Transformer.from_crs("EPSG:4326", projection, always_xy=True)
    x, y = transform.transform(data.longitude, data.latitude)
    fig, ax = plt.subplots(figsize=(TEXTW, 3.65))
    fig.subplots_adjust(left=0.008, right=0.992, bottom=0.015, top=0.985)
    ax.set_facecolor("#e4e6e8")
    land.plot(ax=ax, facecolor="white", edgecolor="none", zorder=1)
    palette = LinearSegmentedColormap.from_list("reach", ["#a4e3ef", "#239dc4", "#083d59"])
    ax.scatter(x, y, s=3 + 27*data.reach**1.4, c=data.reach, cmap=palette, vmin=0, vmax=1,
               edgecolors="#286177", linewidths=0.23, zorder=2)
    ax.set_xlim(-17.05e6, 17.05e6)
    ax.set_ylim(-6.3e6, 8.6e6)
    ax.set_aspect("equal")
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [ax.scatter([], [], s=3 + 27*r**1.4, color=palette(r), linewidths=0.23,
                          edgecolors="#286177", label=f"{r:g}") for r in (0., 0.25, 0.5, 0.75, 1.)]
    ax.legend(handles=handles, title=r"Reach, $\lambda_c$", loc="lower left", ncol=5,
              columnspacing=0.55, handlelength=0.7, handletextpad=0.25, fontsize=7,
              frameon=False, bbox_to_anchor=(0.012, 0.02))
    return save_publication(fig, "supp_01")


# ----------------------------------------------------------------------------
# Supplementary Fig. S2 (participation and reach)
# ----------------------------------------------------------------------------

def plot_supp_02(df):
    """Supplementary Fig. S2: participation and reach, and reach against brightness"""
    configure()
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.9))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.95, bottom=0.17, wspace=0.32)
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.7, ls=":", zorder=1)
    ax.scatter(df.participation, df.reach, s=3, c=COLORS["reach"], alpha=0.25, lw=0,
               rasterized=True, zorder=2)
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel="Participation (fraction of cells with a link)",
           ylabel=r"Reach, $\lambda_c$", aspect="equal")
    ax.xaxis.label.set_size(9)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    panel_label(ax, "a", dx=-30)

    ax = axes[1]
    edges = np.quantile(df.median_ntl, np.linspace(0, 1, 9))
    edges[-1] *= 1.001
    d = df.assign(bin=pd.cut(df.median_ntl, edges, include_lowest=True),
                  is_empty=df.n_edges.eq(0).astype(float))
    grouped = d.groupby("bin", observed=True)
    g = pd.DataFrame({"x": grouped.median_ntl.median(), "reach": grouped.reach.median(),
                      "lo": grouped.reach.quantile(0.25), "hi": grouped.reach.quantile(0.75),
                      "empty_share": grouped.is_empty.mean()}).reset_index(drop=True)
    ax.errorbar(g.x, g.reach, yerr=[g.reach - g.lo, g.hi - g.reach], fmt="s",
                color=COLORS["reach"], mec=INK, ms=4, lw=0.9, label=r"Median reach, $\lambda_c$",
                zorder=4)
    ax.plot(g.x, g["empty_share"], "o", color=COLORS["empty"], mec=INK, ms=4, ls="none",
            label="Fraction of empty networks", zorder=4)
    ax.set_xscale("log")
    ax.set_xlabel(RADIANCE_LABEL.replace("Mean", "Median cell"))
    ax.set_ylabel("Fraction")
    ax.set_ylim(0, 0.52)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper right")
    panel_label(ax, "b", dx=-30)
    return save_publication(fig, "supp_02")


# ----------------------------------------------------------------------------
# Supplementary Fig. S3 (distance decay)
# ----------------------------------------------------------------------------

SCALED_X = np.array([0.0625, 0.1875, 0.375, 0.625, 0.875, 1.25, 1.75, 2.5])


KM_X = np.array([1.25, 3.75, 7.5, 12.5, 17.5, 25, 35, 50])


def distance_regional_curve(ax, groups, unit):
    """regional median relative connection probability against separation

    Open markers are bins with fewer than five cities or a fifth of the region.
    """
    x0 = SCALED_X if unit == "scaled" else KM_X
    shown = [r for r in REGIONS if not groups[groups.group.eq(r) & groups.unit.eq(unit)].empty]
    for k, region in enumerate(shown):
        color = REGION_COLORS[region]
        v = groups[groups.group.eq(region) & groups.unit.eq(unit)].sort_values("bin_index")
        x = dodge(x0, k, len(shown), logx=True, width=0.16)
        good = np.array(v.n >= np.maximum(5, np.ceil(0.2 * v.group_cities)), dtype=bool)
        if v.group_cities.iloc[0] < 5:
            good[:] = False
        y = np.array(v["median"], dtype=float)
        ok = good & (y > 0)
        ax.plot(x[ok], y[ok], "o", ms=3.4, color=color, mec=INK, mew=0.35, zorder=4)
        thin = ~good & (y > 0)
        ax.plot(x[thin], y[thin], "o", ms=3.2, mfc="white", mec=color, mew=0.7, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.03, 40)
    reference_line(ax, 1)
    ax.set_ylabel(r"Relative connection probability, $\gamma_c$")
    if unit == "scaled":
        ax.set_xlim(0.045, 3.4)
        ax.set_xticks([0.1, 0.3, 1, 3], labels=["0.1", "0.3", "1", "3"])
        ax.set_xlabel(r"Scaled separation, $s$")
    else:
        ax.set_xlim(0.9, 70)
        ax.set_xticks([1, 3, 10, 30], labels=["1", "3", "10", "30"])
        ax.set_xlabel(r"Separation, $d$ (km)")
    ax.xaxis.set_minor_formatter(NullFormatter())


def plot_supp_03(groups, curve, cities, regions):
    """Supplementary Fig. S3: regional distance profiles, decay fits and doubling ratios"""
    configure()
    groups = groups.query('cohort=="city_median" and grouping=="world_region" and bin_index<8')
    curve = curve.query("display")
    regions = regions.set_index("world_region")
    fig = plt.figure(figsize=(TEXTW, 5.9))
    grid = fig.add_gridspec(3, 2, left=0.085, right=0.985, bottom=0.08, top=0.97,
                            height_ratios=[1, 0.26, 1], hspace=0.3, wspace=0.3,
                            width_ratios=[1, 1.08])
    a = fig.add_subplot(grid[0, 0])
    b = fig.add_subplot(grid[0, 1])
    key = fig.add_subplot(grid[1, :])
    key.axis("off")
    bottom = grid[2, :].subgridspec(1, 3, width_ratios=[1, 1.0, 0.95], wspace=0)
    c = fig.add_subplot(bottom[0, 0])
    d = fig.add_subplot(bottom[0, 2])
    distance_regional_curve(a, groups, "scaled")
    distance_regional_curve(b, groups, "km")
    panel_label(a, "a", dx=-36)
    panel_label(b, "b", dx=-36)
    counts = groups.drop_duplicates("group").set_index("group").group_cities
    handles = [Line2D([], [], color=REGION_COLORS[r], marker="o", ms=3.4, mec=INK, mew=0.35,
                      lw=0, label=f"{r} ({counts.get(r, 0)})")
               for r in REGIONS if r in counts]
    key.legend(handles=handles, loc="center", ncol=3, columnspacing=1.4,
               bbox_to_anchor=(0.5, 0.3))

    for field, ls in [("power", "--"), ("exponential", "-.")]:
        smooth_line(c, curve.x, curve[field], logx=True, logy=True, color=COLORS[field],
                    lw=1.4, ls=ls, label="Power law" if field == "power" else "Exponential",
                    zorder=3)
    y = curve.observed.to_numpy()
    c.errorbar(curve.x, y, yerr=[y - curve.observed_low, curve.observed_high - y], fmt="o",
               color=INK, mfc="white", mec=INK, ms=3.8, mew=0.7, lw=0.8, zorder=4,
               label="Observed")
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlim(0.175, 4.1)
    c.set_ylim(0.025, 9)
    c.set_xticks([0.2, 0.5, 1, 2], labels=["0.2", "0.5", "1", "2"])
    c.xaxis.set_minor_formatter(NullFormatter())
    c.set_xlabel(r"Scaled separation, $s$")
    c.set_ylabel(r"Relative connection probability, $\gamma_c$")
    handles, labels = c.get_legend_handles_labels()
    order = [labels.index(k) for k in ["Observed", "Power law", "Exponential"]]
    c.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower left")
    panel_label(c, "c", dx=-36)

    rng = np.random.default_rng(PLOT_JITTER_SEED)
    shown = [r for r in REGIONS if r in regions.index]
    for j, region in enumerate(shown):
        color = REGION_COLORS[region]
        values = cities.loc[cities.world_region.eq(region), "doubling_ratio"].to_numpy()
        r = regions.loc[region]
        d.scatter(values, j + rng.uniform(-0.18, 0.18, len(values)), s=5, color=color,
                  alpha=0.35 if len(values) >= 5 else 0.9, lw=0, zorder=2, rasterized=True)
        if len(values) >= 5:
            d.errorbar(r["median"], j, xerr=[[r["median"] - r.q25], [r.q75 - r["median"]]],
                       fmt="o", color=color, mec=INK, mew=0.45, ms=4.5, lw=1.3, capsize=2.5,
                       zorder=4)
    d.set_yticks(range(len(shown)), [f"{r} ({int(regions.loc[r, 'n'])})"
                                      for r in shown], fontsize=8)
    no_minor(d, "y")
    d.tick_params(axis="y", which="both", right=False)
    d.set_ylim(len(shown) - 0.45, -0.55)
    d.set_xlim(0, 1)
    reference_line(d, cities.doubling_ratio.median(), axis="x")
    d.set_xlabel(r"Ratio $p(2d)/p(d)$")
    panel_label(d, "d", dx=-160)
    return save_publication(fig, "supp_03")


# ----------------------------------------------------------------------------
# Registry and command line
# ----------------------------------------------------------------------------

PUBLICATION_FIGURES = {
    "main_01": plot_main_01,
    "main_02": plot_main_02,
    "main_03": plot_main_03,
    "main_04": plot_main_04,
    "supp_01": plot_supp_01,
    "supp_02": plot_supp_02,
    "supp_03": plot_supp_03,
}


MANUSCRIPT_FILES = {
    "main_01": "periodic_framework_concept.pdf",
    "main_02": "periodic_validation.pdf",
    "main_03": "periodic_universality.pdf",
    "main_04": "periodic_persistence.pdf",
    "supp_01": "ed_focused_geography.pdf",
    "supp_02": "periodic_states.pdf",
    "supp_03": "periodic_distance.pdf",
}


def load_figure_inputs(name):
    """Load the inputs of one figure."""
    from pipeline import load_network
    import analysis

    def csv(name):
        return pd.read_csv(PREPARED / name)

    def parquet(name):
        return pd.read_parquet(PREPARED / name)

    if name == "main_01":
        nodes, edges = load_network("hdntl_21347", 10, directory=NETWORKS)
        construction = NETWORKS / "example_construction.npz"
        if (
            not construction.is_file()
            and NETWORKS.resolve() == (DATA / "global_networks").resolve()
        ):
            construction = DATA / "example_city/reference_construction.npz"
        return dict(
            construction=np.load(construction),
            nodes=nodes,
            edges=edges,
        )
    if name == "main_02":
        return dict(
            countries=analysis.functional_country_effects(
                parquet("functional_city_effects.parquet"),
                pd.read_parquet(NETWORKS / "networks.parquet").drop_duplicates(
                    "city_id"
                ),
            ),
            physical_countries={
                k: analysis.physical_country_effects(
                    parquet(k + "_city_origin_effects.parquet")
                )
                for k in ["io_lulc_built_capped", "open_buildings_adjusted_count"]
            },
            contrasts=analysis.reproduce_external_summaries(),
        )
    if name == "main_03":
        return dict(
            degree=read_values(RESULTS / "common_form/degree.csv"),
            distance=read_values(RESULTS / "common_form/distance.csv"),
        )
    if name == "main_04":
        return dict(
            persistence=read_values(RESULTS / "persistence/persistence.csv")
        )
    if name == "supp_01":
        return dict(data=pd.read_parquet(NETWORKS / "networks.parquet"))
    if name == "supp_02":
        return dict(
            df=analysis.radiance_states(
                pd.read_parquet(NETWORKS / "networks.parquet"),
                pd.read_parquet(
                    NETWORKS / "nodes.parquet", columns=["network_id", "mean_ntl"]
                ),
            )
        )
    if name == "supp_03":
        cities, regions = analysis.distance_penalties(csv("city_covariate_panel.csv"))
        return dict(
            groups=csv("distance_group_curves.csv"),
            curve=csv("model_display_summary.csv"),
            cities=cities,
            regions=regions,
        )
    raise KeyError(name)


def main():
    global PREPARED, FIGURES, NETWORKS, RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manuscript",
        action="store_true",
        help="write the figures to manuscript/figure/ under the file names of the paper source",
    )
    parser.add_argument("--all", action="store_true", help="write every figure to figures/")
    parser.add_argument(
        "--prepared", type=Path, help="numerical plotting inputs"
    )
    parser.add_argument(
        "--networks", type=Path, help="three reconstructed global Parquet tables"
    )
    parser.add_argument(
        "--output", type=Path, help="destination for generated publication PDFs"
    )
    parser.add_argument(
        "--results", type=Path, help="common form and persistence results"
    )
    parser.add_argument("--figure", choices=list(PUBLICATION_FIGURES))
    args = parser.parse_args()
    if args.prepared:
        import analysis

        PREPARED = analysis.PREPARED = args.prepared
    if args.networks:
        NETWORKS = args.networks
    if args.results:
        RESULTS = args.results
    if args.output:
        FIGURES = args.output
        FIGURES.mkdir(parents=True, exist_ok=True)
    if args.manuscript:
        from tempfile import TemporaryDirectory
        from shutil import copyfile
        destination = args.output or ROOT / "manuscript/figure"
        destination.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as temporary:
            FIGURES = Path(temporary)
            for key, filename in MANUSCRIPT_FILES.items():
                PUBLICATION_FIGURES[key](**load_figure_inputs(key))
                copyfile(FIGURES / f"{key}.pdf", destination / filename)
                plt.close("all")
        return
    if args.all:
        for name, plot in PUBLICATION_FIGURES.items():
            plot(**load_figure_inputs(name))
            plt.close("all")
            print(name, flush=True)
    elif args.figure:
        PUBLICATION_FIGURES[args.figure](**load_figure_inputs(args.figure))
        plt.close("all")
    if not (args.all or args.figure):
        parser.print_help()


if __name__ == "__main__":
    main()
