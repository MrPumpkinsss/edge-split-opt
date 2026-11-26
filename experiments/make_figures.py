"""Make every figure of the report from results/*.json into paper/figures/ (vector PDF + PNG preview).

    python -I experiments/make_figures.py [fig1 fig2 ...]      (default: all)

Style: ``edgeopt.figstyle``, a minimalist publication style.  Sizes are in inches at final
print size (the 5.5 in text width of the NeurIPS 2025 style).  Labels are written in plain
words and use the same terms as the text of the report.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))  # runs with python -I
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # for experiments/common.py
import matplotlib  # noqa: E402
from common import load_measurement  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from edgeopt import figstyle as fs  # noqa: E402

from figcommon import (BLUE, BLUE2, DKGRAY, GRAY, GREEN, OUT, P, PREVIEW, RED, RESULTS, STYLE, TEAL, VIOLET,  # noqa: E402,F401
                  load, save_both)  # noqa: E402

SMALL = 6.8  # size of the text inside the plotting area (tick labels and axis labels use the style size, 7.5 pt)


# ---------------------------------------------------------------------------------------------- Fig 1
def fig1_measurement():
    e2 = load("e2_structure.json")
    pl = e2["per_layer"]
    L = len(pl["edge"])
    fs.apply_publication_style(STYLE)
    fig, axes = fs.create_subplots(1, 3, figsize=(fs.TEXT_WIDTH, 1.58), width_ratios=[1.42, 0.92, 1.13])

    # (a) time per layer; the curves are labelled at their right end instead of a legend
    ax = axes[0]
    x = np.arange(1, L + 1)
    spec = (("edge256", "cloud256", 256, "-"), ("edge", "cloud", 512, "--"), ("edge1024", "cloud1024", 1024, ":"))
    for ek, ck, m, ls in spec:
        ax.plot(x, np.array(pl[ek]) * 1e3, color=BLUE, linestyle=ls, linewidth=1.0, marker="o", markersize=1.7,
                markeredgewidth=0)
        ax.plot(x, np.array(pl[ck]) * 1e3, color=RED, linestyle=ls, linewidth=1.0, marker="s" if m == 256 else "None",
                markersize=1.5, markeredgewidth=0)
    xl = L + 1.2
    ax.text(xl, 300, "device (CPU)", color=BLUE, fontsize=SMALL, va="center", ha="left")
    for ek, m in (("edge1024", "1024 tokens"), ("edge", "512 tokens"), ("edge256", "256 tokens")):
        ax.text(xl, float(np.mean(pl[ek])) * 1e3, m, color=BLUE, fontsize=SMALL, va="center", ha="left")
    ax.text(xl, 2.0, "cloud (GPU)", color=RED, fontsize=SMALL, va="center", ha="left")
    ax.set_yscale("log")
    ax.set_ylim(0.8, 400)
    ax.set_yticks([1, 10, 100], ["1", "10", "100"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([5, 10, 15, 20, 25])
    ax.set_xlim(0, L + 13.5)
    ax.set_xlabel("layer")
    ax.set_ylabel("time per layer (ms)")
    fs.panel_label(ax, "(a)", dx=-0.2)

    # (b) timeline of one pipelined request: device stage, upload and cloud stage per chunk
    ax = axes[1]
    row = next((p for p in e2["prototype"] if p.get("timeline") and p["streams"] == 9 and p["s"] == 19),
               next(p for p in e2["prototype"] if p.get("timeline")))
    lanes = {"edge": (2, BLUE), "link": (1, P["neutral"]), "cloud": (0, RED)}
    for stage, c, a, b in row["timeline"]:
        y, col = lanes[stage]
        ax.barh(y, b - a, left=a, height=0.72, color=col, edgecolor="white", linewidth=0.4)
        if stage == "edge":  # the cloud blocks are too narrow for a number
            ax.text(a + (b - a) / 2, y, f"{c + 1}", ha="center", va="center", fontsize=5.8, color="white")
    ax.set_yticks([2, 1, 0], ["device\n(CPU)", "upload", "cloud\n(GPU)"])
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlim(0, 3.5)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("time (s)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    total = max(b for _, _, _, b in row["timeline"])
    ax.annotate("", xy=(total, 2.5), xytext=(0, 2.5), arrowprops=dict(arrowstyle="<->", color=DKGRAY, lw=0.7))
    ax.text(total / 2, 2.6, f"latency $T$ = {total:.2f} s", ha="center", va="bottom", fontsize=SMALL, color=DKGRAY)
    fs.panel_label(ax, "(b)", dx=-0.2)

    # (c) measured latency against the latency predicted by the model
    ax = axes[2]
    proto = e2["prototype"]
    groups = (("pipelined, dedicated cloud", lambda p: p["mode"] == "pipe" and p["streams"] == 1 and p["s"] < L, BLUE, "o", True),
              ("not pipelined, dedicated cloud", lambda p: p["mode"] == "seq" and p["streams"] == 1 and p["s"] < L, BLUE, "s",
               False),
              ("pipelined, shared cloud", lambda p: p["mode"] == "pipe" and p["streams"] == 9 and p["s"] < L, RED, "o", True),
              ("not pipelined, shared cloud", lambda p: p["mode"] == "seq" and p["streams"] == 9 and p["s"] < L, RED, "s",
               False),
              ("whole model on the device", lambda p: p["s"] == L, VIOLET, "D", True))
    for _, sel, col, mk, filled in groups:
        pts = [p for p in proto if sel(p)]
        if not pts:
            continue
        meas, mod = np.array([p["measured"] for p in pts]), np.array([p["model"] for p in pts])
        if filled:
            ax.scatter(meas, mod, s=18, color=col, edgecolor="white", linewidth=0.8, marker=mk, zorder=3)
        else:
            ax.scatter(meas, mod, s=20, facecolor="white", edgecolor=col, linewidth=0.8, marker=mk, zorder=3)
    lo, hi = 1.6, 11.5
    ax.plot([lo, hi], [lo, hi], color=GRAY, linewidth=0.7, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xticks([2, 3, 5, 10], ["2", "3", "5", "10"])
    ax.set_yticks([2, 3, 5, 10], ["2", "3", "5", "10"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("measured latency (s)")
    ax.set_ylabel("predicted latency (s)")
    me = e2["model_error"]
    # the points lie on the diagonal, so the free corners are the upper left and the lower right
    ax.text(0.03, 0.97, f"{me['n']} runs\nmedian error {me['median'] * 100:+.1f}%\nlargest error {me['max_abs'] * 100:.1f}%",
            transform=ax.transAxes, va="top", ha="left", fontsize=SMALL, color=DKGRAY, linespacing=1.15)
    # three compact entries: a fourth row would put the top marker next to the measured points (the colours are
    # explained in the caption)
    handles = [plt.Line2D([], [], marker="o", linestyle="None", color=BLUE, markersize=3.5, label="pipelined"),
               plt.Line2D([], [], marker="s", linestyle="None", markerfacecolor="white", markeredgecolor=BLUE,
                          markersize=3.5, label="not pipelined"),
               plt.Line2D([], [], marker="D", linestyle="None", color=VIOLET, markersize=3.5, label="whole model")]
    ax.legend(handles=handles, loc="lower right", handletextpad=0.3, borderaxespad=0.0, labelspacing=0.0, fontsize=SMALL)
    fs.panel_label(ax, "(c)", dx=-0.24)
    return save_both(fig, "fig1_measurement")


# ---------------------------------------------------------------------------------------------- Fig 2
def fig2_structure():
    e2 = load("e2_structure.json")
    from common import profile_of, real_instance  # noqa: E402
    prof256 = profile_of(load_measurement(), "m256_P0")
    L = len(prof256["edge"]["layers"])
    fs.apply_publication_style(STYLE)
    fig, axes = fs.create_subplots(1, 3, figsize=(fs.TEXT_WIDTH, 1.67), width_ratios=[1.42, 0.98, 0.98])

    # (a) latency of one request against the split point: model and measurements
    ax = axes[0]
    s_grid = np.arange(L + 1)
    for streams, col, lab in ((1.0, BLUE, "dedicated cloud"), (9.0, RED, "cloud shared by 9 requests")):
        inst = real_instance(prof256, [6.0], 20.0, cloud_streams=streams)
        T = np.array([inst.latency([s], [inst.B])[0][0] for s in s_grid])
        ax.plot(s_grid[s_grid < L], T[s_grid < L], color=col, label=lab)
        pts = [p for p in e2["prototype"] if p["streams"] == streams and p["mode"] == "pipe" and p["s"] < L and p["mbps"] == 20]
        ax.scatter([p["s"] for p in pts], [p["measured"] for p in pts], s=16, color=col, edgecolor="white", linewidth=0.5,
                   zorder=4)
    ax.scatter([L], [3.63], s=20, marker="D", color=VIOLET, edgecolor="white", linewidth=0.5, zorder=5)
    ax.set_xlabel("layers computed on the device, $s$")
    ax.set_ylabel("latency (s)")
    ax.set_xlim(-0.5, L + 0.5)
    ax.set_ylim(1.9, 6.6)
    ax.set_yticks([2, 3, 4, 5])  # no tick at 6: the legend sits there
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="D", linestyle="None", color=VIOLET, markersize=3.5))
    labels.append("whole model on the device")
    ax.legend(handles, labels, loc="upper center", handlelength=1.2, handletextpad=0.4, labelspacing=0.15,
              borderaxespad=0.0, borderpad=0.1, fontsize=SMALL)
    fs.panel_label(ax, "(a)", dx=-0.16)

    ph = e2["phase"]
    fs_log, ns = np.array(ph["edge_scale"]), ph["chunks"]
    yticks = [1, 2, 5, 10, 20, 50, 100]
    ypos = [np.argmin(np.abs(fs_log - v)) for v in yticks]
    keep = [0, 2, 4, 6, 8, 11]  # label every other tick position
    slow_label = "device slowed down\nby a factor $f$"
    thr = np.array(ns) * (26.9 / 45.7)  # e = n c : device time per layer equals n times the cloud time per layer
    yline = np.log(thr / fs_log[0]) / np.log(fs_log[1] / fs_log[0])

    # (b) best split point; (c) latency saved against the better simple choice
    ax = axes[1]
    s_star = np.array(ph["16"]["s_star"])
    cmap = plt.get_cmap("Blues")
    norm = BoundaryNorm(np.linspace(0, L + 1, L + 2), cmap.N)
    im = ax.imshow(s_star, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(ns)), [str(ns[i]) if i in keep else "" for i in range(len(ns))])
    ax.set_yticks(ypos, [str(v) for v in yticks])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.plot(np.arange(len(ns)), yline, color=RED, linewidth=1.1, linestyle="--")
    ax.text(len(ns) - 1.6, yline[-1] - 5.5, "$e = n\\,c$", color=RED, fontsize=SMALL, ha="center", va="bottom")
    ax.set_xlabel("chunks per request $n$")
    ax.set_ylabel(slow_label, fontsize=SMALL)
    cb = fig.colorbar(im, ax=ax, pad=0.02, ticks=[0, 14, 28])
    cb.outline.set_visible(False)
    cb.set_label("layers on the device", fontsize=SMALL, labelpad=2)
    cb.ax.minorticks_off()
    fs.panel_label(ax, "(b)", dx=-0.26)

    ax = axes[2]
    gain = np.array(ph["16"]["gain"]) * 100
    im = ax.imshow(gain, cmap="Greens", aspect="auto", interpolation="nearest", vmin=0, vmax=33)
    ax.set_xticks(range(len(ns)), [str(ns[i]) if i in keep else "" for i in range(len(ns))])
    ax.set_yticks(ypos, [str(v) for v in yticks])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.plot(np.arange(len(ns)), yline, color=RED, linewidth=1.1, linestyle="--")
    ax.set_xlabel("chunks per request $n$")
    ax.set_ylabel(slow_label, fontsize=SMALL)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("latency saved (%)", fontsize=SMALL, labelpad=2)
    fs.panel_label(ax, "(c)", dx=-0.26)
    return save_both(fig, "fig2_structure")


FIGS = {"fig1": fig1_measurement, "fig2": fig2_structure}


def _register_more():
    """Figures that need the experiment results are imported lazily."""
    try:
        import figures_more
    except Exception as e:  # pragma: no cover - only when optional dependencies are missing
        print("figures_more not available:", e)
        return
    FIGS.update(fig3=figures_more.fig3_algorithms, fig5=figures_more.fig5_decisions, fig6=figures_more.fig6_online)


_register_more()

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    fs.apply_publication_style(STYLE)
    for name in names:
        FIGS[name]()
