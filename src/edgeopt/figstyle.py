"""Publication figure style shared by the figure scripts of the report.

The house style is minimalist and high-contrast: top/right spines off, frameless legends,
Arial/Helvetica-class sans fonts, vector PDF with embedded TrueType fonts (Type 42) so that
text stays selectable.

``FigureStyle`` holds the sizes; its default (16 pt text, 2.5 pt axes) suits a figure shown on
its own.  The report uses a small variant (``font_size=7.5``, ``axes_linewidth=0.7``, set in
experiments/figcommon.py) and draws every figure in inches at final print size, at the 5.5 in
text width of the NeurIPS style, so the text of a figure keeps its size on paper.
"""
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "gray_1": "#767676",
    "gray_2": "#4D4D4D",
    "gray_3": "#272727",
}
DEFAULT_COLORS = [PALETTE["blue_main"], PALETTE["green_3"], PALETTE["red_strong"], PALETTE["teal"],
                  PALETTE["violet"], PALETTE["neutral"]]
COLUMN_WIDTH = 3.25  # inches, NeurIPS single column
TEXT_WIDTH = 5.5  # inches, NeurIPS 2025 single-column text width (the style file is one-column)


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 16
    axes_linewidth: float = 2.5
    use_tex: bool = False
    font_family: tuple[str, ...] = ("Arial", "Helvetica", "DejaVu Sans", "sans-serif")


def apply_publication_style(style: FigureStyle | None = None):
    """Configure matplotlib rcParams: spines, frameless legend, fonts, vector export options."""
    style = style or FigureStyle()
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = [f for f in style.font_family if f in available or f == "sans-serif"]
    matplotlib.rcParams.update({
        "font.family": family,
        "font.size": style.font_size,
        "axes.titlesize": style.font_size,
        "axes.labelsize": style.font_size,
        "xtick.labelsize": style.font_size,
        "ytick.labelsize": style.font_size,
        "legend.fontsize": style.font_size,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": style.axes_linewidth,
        "xtick.major.width": style.axes_linewidth,
        "ytick.major.width": style.axes_linewidth,
        "xtick.major.size": 2.5 * style.axes_linewidth,
        "ytick.major.size": 2.5 * style.axes_linewidth,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "lines.linewidth": 1.4 * style.axes_linewidth,
        "lines.markersize": 2.0 * style.axes_linewidth,
        "patch.linewidth": 0.6 * style.axes_linewidth,
        "text.usetex": style.use_tex,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "figure.dpi": 110,
        "axes.unicode_minus": False,
    })
    return style


def create_subplots(nrows=1, ncols=1, figsize=None, flatten=True, **kwargs):
    """Returns (fig, axes) with ``axes`` a flattened 1D array (unless ``flatten=False``)."""
    import matplotlib.pyplot as plt
    kwargs.setdefault("layout", "constrained")
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
    if flatten and nrows * ncols > 1:
        axes = np.asarray(axes).ravel()
    return fig, axes


def finalize_figure(fig, out_path, formats=None, dpi=300, close=True, pad=0.05, tight_layout_pad=None, **kwargs):
    """Save the figure to one or more formats.  Returns the list of written Paths."""
    import matplotlib.pyplot as plt
    out_path = Path(out_path)
    formats = formats or [out_path.suffix.lstrip(".") or "pdf"]
    if tight_layout_pad is not None:
        fig.tight_layout(pad=tight_layout_pad)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        if fmt not in ("pdf", "svg", "eps", "png", "jpg", "jpeg", "tif", "tiff"):
            raise ValueError(f"unsupported format {fmt}")
        target = out_path.with_suffix("." + fmt)
        metadata = {"Creator": "edge-split-opt"} if fmt == "pdf" else None
        fig.savefig(target, dpi=dpi, bbox_inches="tight", pad_inches=pad, metadata=metadata, **kwargs)
        written.append(target)
    if close:
        plt.close(fig)
    return written


def _as_arrays(categories, series, labels):
    categories = list(categories)
    series = [np.asarray(s, dtype=float).ravel() for s in series]
    if len(series) != len(labels):
        raise ValueError("one label per series")
    for s in series:
        if len(s) != len(categories):
            raise ValueError("each series must match the number of categories")
    return categories, series


def make_grouped_bar(ax, categories, series, labels, ylabel="Value", colors=None, annotate=False, width=0.8,
                     edgecolor="black", hatch=None):
    """Grouped bars: several series compared on the same categorical x-axis."""
    categories, series = _as_arrays(categories, series, labels)
    colors = colors or DEFAULT_COLORS
    hatch = hatch or [None] * len(series)
    k, x = len(series), np.arange(len(categories))
    w = width / k
    bars = None
    for j, (s, lab) in enumerate(zip(series, labels)):
        bars = ax.bar(x + (j - (k - 1) / 2) * w, s, width=w * 0.92, label=lab, color=colors[j % len(colors)],
                      edgecolor=edgecolor, linewidth=0.8, hatch=hatch[j])
        if annotate:
            annotate_bars(ax, bars)
    ax.set_xticks(x, categories)
    ax.set_ylabel(ylabel)
    return bars


def annotate_bars(ax, bars, fmt="{:.2f}", fontsize=7, padding=3, color=None):
    """Value labels above each bar of a BarContainer."""
    for rect in bars:
        h = rect.get_height()
        ax.annotate(fmt.format(h), (rect.get_x() + rect.get_width() / 2, h), xytext=(0, padding),
                    textcoords="offset points", ha="center", va="bottom", fontsize=fontsize, color=color)


def make_trend(ax, x, y_series, labels, colors=None, ylabel=None, xlabel=None, show_shadow=True, styles=None,
               markers=None, **kwargs):
    """Multiple lines with optional soft shadow under each line (keeps crossings readable)."""
    x = np.asarray(x)
    colors = colors or DEFAULT_COLORS
    styles = styles or ["-"] * len(y_series)
    markers = markers or ["None"] * len(y_series)
    for y, lab, c, ls, mk in zip(y_series, labels, colors, styles, markers):
        y = np.asarray(y, dtype=float)
        if len(y) != len(x):
            raise ValueError("each series must have the same length as x")
        if show_shadow:
            ax.plot(x, y, color="white", linewidth=2.6 * matplotlib.rcParams["lines.linewidth"], alpha=0.9,
                    solid_capstyle="round", zorder=2)
        ax.plot(x, y, label=lab, color=c, linestyle=ls, marker=mk, markeredgewidth=0.8, zorder=3, **kwargs)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)


def make_heatmap(ax, matrix, x_labels=None, y_labels=None, cmap="magma", cbar_label=None, annotate=False,
                 vmin=None, vmax=None, fontsize=6, cbar_kw=None, **kwargs):
    """2D heatmap with optional colorbar label and cell annotations."""
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2:
        raise ValueError("matrix must be 2D")
    im = ax.imshow(m, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax, interpolation="nearest", **kwargs)
    ax.spines[:].set_visible(False)
    if x_labels is not None:
        ax.set_xticks(range(len(x_labels)), x_labels)
    if y_labels is not None:
        ax.set_yticks(range(len(y_labels)), y_labels)
    ax.tick_params(length=0)
    if cbar_label:
        cb = ax.figure.colorbar(im, ax=ax, pad=0.02, **(cbar_kw or {}))
        cb.outline.set_visible(False)
        cb.set_label(cbar_label)
    if annotate:
        cmap_obj = matplotlib.colormaps.get_cmap(cmap) if hasattr(matplotlib, "colormaps") else None
        norm = matplotlib.colors.Normalize(vmin if vmin is not None else np.nanmin(m),
                                           vmax if vmax is not None else np.nanmax(m))
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                rgb = (cmap_obj(norm(m[i, j])) if cmap_obj is not None else (0.5, 0.5, 0.5))[:3]
                lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
                ax.text(j, i, f"{m[i, j]:.2g}", ha="center", va="center", fontsize=fontsize,
                        color="white" if lum < 0.5 else "black")
    return im


def darker(color, factor=0.65):
    """Shade a palette colour towards black (keeps the hue, raises contrast for thin lines)."""
    rgb = matplotlib.colors.to_rgb(color)
    return tuple(c * factor for c in rgb)


def make_scatter(ax, x, y, label=None, color=None, size=50, alpha=0.7, marker="o", zorder=3, **kwargs):
    """Single-series scatter."""
    x, y = np.asarray(x).ravel(), np.asarray(y).ravel()
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    return ax.scatter(x, y, s=size, label=label, color=color or PALETTE["blue_main"], alpha=alpha, marker=marker,
                      edgecolor="white", linewidth=0.8, zorder=zorder, **kwargs)


def make_sphere_illustration(ax, center=(0.0, 0.0), radius=1.0, light_dir=(-0.5, 0.5, 0.8), resolution=128, alpha=0.6):
    """Shaded disk standing in for a sphere in conceptual diagrams."""
    light = np.asarray(light_dir, dtype=float)
    light /= np.linalg.norm(light)
    theta, phi = np.meshgrid(np.linspace(0, np.pi, resolution), np.linspace(0, 2 * np.pi, resolution))
    x = radius * np.sin(theta) * np.cos(phi)
    y = radius * np.sin(theta) * np.sin(phi)
    z = radius * np.cos(theta)
    shade = np.clip(x * light[0] + y * light[1] + z * light[2], 0, 1) / radius
    ax.pcolormesh(x + center[0], y + center[1], shade, cmap="Blues_r", shading="auto", alpha=alpha)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)


def panel_label(ax, text, dx=-0.16, dy=1.04):
    """Bold (a), (b), ... tag at the top-left of a panel."""
    ax.text(dx, dy, text, transform=ax.transAxes, fontsize=matplotlib.rcParams["font.size"], fontweight="bold",
            va="bottom", ha="left")
