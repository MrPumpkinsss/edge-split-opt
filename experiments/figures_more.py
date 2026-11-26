"""Figures 3, 5 and 6 (algorithms, workload decisions, online).  Called from make_figures.py.

All distances to the optimum are relative to the true optimum $F^\\star$ of the problem that is solved
($|F-F^\\star|/F^\\star$), the same measure as Table 1.
"""
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from figcommon import (BLUE, BLUE2, DKGRAY, GRAY, GREEN, OUT, P, PREVIEW, RED, RESULTS, STYLE, TEAL, VIOLET,  # noqa: E402,F401
                  load, save_both)  # noqa: E402
from edgeopt import figstyle as fs  # noqa: E402

ORANGE = fs.darker(P["red_2"], 0.72)
SMALL = 6.8  # size of the text inside the figures (the style size, 7.5 pt, is used where there is room)


# ---------------------------------------------------------------------------------------------- Fig 3 (algorithms)
ORDER = ["gd", "gd-beta", "gd-ls", "gd-bb", "sgd-m", "hb", "nag", "adagrad", "rmsprop", "adam"]  # as in Table 1
LABEL = dict(gd="GD", **{"gd-beta": "GD (bandwidth shares)", "gd-ls": "GD (backtracking)", "gd-bb": "GD (Barzilai-Borwein)",
                         "sgd-m": "SGD-momentum"}, hb="heavy ball", nag="Nesterov", adagrad="Adagrad", rmsprop="RMSProp",
             adam="Adam")
# (method key, colour, linestyle): one line style per family
STYLE9 = (("gd", BLUE, "-"), ("gd-beta", BLUE, "--"), ("gd-ls", BLUE, ":"), ("sgd-m", RED, "--"), ("hb", RED, "-"),
          ("nag", RED, ":"), ("adagrad", VIOLET, "--"), ("rmsprop", VIOLET, ":"), ("adam", VIOLET, "-"))
# the seven methods drawn in the convergence panels (a), (b), (e): key, label, colour, linestyle, linewidth
SPEC = (("newton", "Newton's method", DKGRAY, "-", 1.9), ("dual", "dual ascent", GREEN, "-", 1.2),
        ("admm", "ADMM", GRAY, "-", 1.5), ("adam", "Adam", VIOLET, "-", 1.2), ("adagrad", "Adagrad", VIOLET, "--", 1.1),
        ("gd", "GD", BLUE, "-", 1.2), ("gd-beta", "GD (bandwidth shares)", BLUE, "--", 1.2))
# the noise panel (d): the methods of Table 1 that it shows, with the styles of the family
NOISE = tuple((k, LABEL[k], col, ls) for k, col, ls in STYLE9 if k in ("gd", "sgd-m", "hb", "nag", "adam", "rmsprop"))
RECORD_EVERY = 10  # first-order methods and ADMM store every 10th iteration
# dual ascent and ADMM solve the true problem and are run once (moderate level): panel (b) drops them
SPEC_B = tuple(sp for sp in SPEC if sp[0] not in ("dual", "admm"))


def _legend_handles():
    """Proxies for the figure legend: eleven entries, column-major for six columns (two rows)."""
    entries = [SPEC[0], SPEC[1], SPEC[2], SPEC[5], SPEC[6], SPEC[3], SPEC[4]]
    entries += [(k, lab, col, ls, 1.2) for k, lab, col, ls in NOISE if k not in ("gd", "adam")]
    return [plt.Line2D([], [], color=col, linestyle=ls, linewidth=lw, label=lab) for _, lab, col, ls, lw in entries]


def _rel(F, F_star):
    return np.maximum(np.abs(np.asarray(F, dtype=float) - F_star) / abs(F_star), 1e-7)


def _trajectory(m, key):
    """(iterations, objective values) of a method; the first-order methods record the common start as index 0.

    The recording scheme is documented in make_tables.tab_algorithms.
    """
    F = np.asarray(m["F"], dtype=float)
    if key in ("newton", "dual", "admm"):
        return np.arange(1, len(F) + 1) if key != "admm" else np.arange(len(F)) * RECORD_EVERY + 1, F
    return np.arange(1, len(F)) * RECORD_EVERY, F[1:]


def _convergence_panel(ax, level, F_star, spec, ylim, ticks, xlabel=True):
    """Distance |F - F*| / F* of the current point against the iteration count (``ticks``: labelled values in percent)."""
    for key, lab, col, ls, lw in spec:
        x, F = _trajectory(level["methods"][key], key)
        ax.plot(x, _rel(F, F_star), color=col, linestyle=ls, linewidth=lw, label=lab, clip_on=True)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 4000)
    ax.set_ylim(*ylim)
    ax.set_yticks(ticks, [f"{100 * v:g}\\%" for v in ticks])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.axhline(1e-2, color=GRAY, linewidth=0.5, linestyle=(0, (1, 2)), zorder=0)
    if xlabel:
        ax.set_xlabel("iteration")
    ax.tick_params(labelsize=SMALL)


def fig3_algorithms():
    e4 = load("e4_algorithms.json")
    fs.apply_publication_style(STYLE)
    S1, S2 = e4["settings"]["fixed"], e4["settings"]["relax"]
    lv1, lv2 = S1["levels"]["0.01"], S1["levels"]["0.0001"]
    # (a), (b) over (d), (e) in the first two columns; the step-size heatmap (c) spans both rows of the third
    fig = plt.figure(figsize=(fs.TEXT_WIDTH, 2.10), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 0.95])
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_d, ax_e = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    ax_c = fig.add_subplot(gs[:, 2])

    letters = iter("abcde")

    def panel_title(ax, text):
        ax.set_title(f"({next(letters)}) {text}", fontsize=SMALL, color=DKGRAY, pad=3, loc="left")

    gap_label = "distance to\nthe optimum"

    # (a) fixed split points, moderate smoothing
    _convergence_panel(ax_a, lv1, S1["F_star"], SPEC, (3e-4, 5e0), (1, 1e-2, 1e-4), xlabel=False)
    panel_title(ax_a, "moderate smoothing")
    ax_a.set_ylabel(gap_label, fontsize=SMALL, labelpad=2)

    # (b) fixed split points, strong smoothing
    _convergence_panel(ax_b, lv2, S1["F_star"], SPEC_B, (3e-6, 5e0), (1, 1e-3, 1e-6), xlabel=False)
    panel_title(ax_b, "strong smoothing")

    # (c) step size: distance after 4000 iterations at moderate smoothing; colour = distance
    ax = ax_c
    grid = lv1["grid"]
    cmap = plt.get_cmap("Reds")
    norm = matplotlib.colors.Normalize(-5.0, 0.0)  # log10 of the distance to the optimum

    def face_of(val):
        if not np.isfinite(val) or val <= 0:
            return "0.86"  # non-finite iterates
        return cmap(norm(np.clip(np.log10(val), -5.0, 0.0)))

    for r, key in enumerate(ORDER):
        runs = grid[key]
        xs_lr = np.array([np.log10(g["lr"]) for g in runs])
        vals = np.array([g["final_rel_F"] for g in runs])
        best = int(np.argmin(np.where(np.isfinite(vals), vals, np.inf)))
        edges = np.concatenate([[xs_lr[0] - 0.22], (xs_lr[:-1] + xs_lr[1:]) / 2, [xs_lr[-1] + 0.22]])
        for c in range(len(xs_lr)):
            ax.add_patch(Rectangle((edges[c], r - 0.5), edges[c + 1] - edges[c], 1.0, facecolor=face_of(vals[c]),
                                   edgecolor="white", linewidth=0.8))
            if c == best:
                ax.add_patch(Rectangle((edges[c] + 0.02, r - 0.5 + 0.05), edges[c + 1] - edges[c] - 0.04, 0.9, fill=False,
                                       edgecolor=BLUE, linewidth=1.1))
    ax.set_xlim(-4.6, 0.6)
    ax.set_ylim(len(ORDER) - 0.4, -0.6)  # first row of ORDER at the top, as in Table 1
    ax.set_yticks(range(len(ORDER)), [LABEL[k] for k in ORDER], fontsize=SMALL)
    ax.set_xticks([-4, -2, 0], ["$10^{-4}$", "$10^{-2}$", "$1$"])
    ax.tick_params(axis="x", labelsize=SMALL)
    ax.set_xlabel("step size", fontsize=SMALL)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02, ticks=[0, -2, -4],
                      values=np.linspace(-5, 0, 256), shrink=0.85)
    cb.ax.set_yticklabels(["100%", "1%", "0.01%"], fontsize=SMALL)
    cb.outline.set_visible(False)
    cb.ax.minorticks_off()
    cb.ax.tick_params(length=2)
    cb.set_label("distance after\n4000 iterations", fontsize=SMALL, labelpad=2)
    panel_title(ax, "effect of the step size")

    # (d) measurement noise (median and quartiles over three seeds)
    ax = ax_d
    noise = S1["noise"]
    for key, lab, col, ls in NOISE:
        run = noise["runs"][key]
        x = np.arange(1, len(run["median"])) * RECORD_EVERY  # index 0 is the common start
        med, q1, q3 = (np.asarray(run[k])[1:] for k in ("median", "q1", "q3"))
        med, q1, q3 = _rel(med, S1["F_star"]), _rel(q1, S1["F_star"]), _rel(q3, S1["F_star"])
        ax.fill_between(x, q1, q3, color=col, alpha=0.16, linewidth=0)
        ax.plot(x, med, color=col, linestyle=ls, linewidth=1.2, label=lab)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 4000)
    ax.set_ylim(3e-3, 5e0)
    ax.set_yticks([1, 1e-1, 1e-2], ["100%", "10%", "1%"])
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.axhline(1e-2, color=GRAY, linewidth=0.5, linestyle=(0, (1, 2)), zorder=0)
    ax.set_xlabel("iteration")
    ax.tick_params(labelsize=SMALL)
    ax.set_ylabel(gap_label, fontsize=SMALL, labelpad=2)
    panel_title(ax, "30% noise on layer times")

    # (e) the convex relaxation (free split points, no cloud limit), moderate smoothing
    _convergence_panel(ax_e, S2["levels"]["0.01"], S2["F_star"], SPEC, (3e-4, 5e0), (1, 1e-2, 1e-4))
    panel_title(ax_e, "no cloud limit")

    fig.legend(handles=_legend_handles(), loc="outside upper center", ncol=6, fontsize=SMALL, handlelength=1.6,
               columnspacing=0.9, labelspacing=0.3, handletextpad=0.5, borderaxespad=0.0)
    return save_both(fig, "fig3_algorithms")


# ---------------------------------------------------------------------------------------------- Fig 5
def fig5_decisions():
    e6 = load("e6_decisions.json")
    rows = e6["rows"]
    fs.apply_publication_style(STYLE)
    fig, axes = fs.create_subplots(1, 2, figsize=(fs.TEXT_WIDTH, 1.80), width_ratios=[1.95, 1.0])
    ax = axes[0]
    order = ["conversation,\n256-token chunks", "code,\n256-token chunks", "conversation,\n512-token chunks"]
    groups = [(w, st) for w in ["conv, 256-token chunks", "code, 256-token chunks", "conv, 512-token chunks"]
              for st in (1.0, 4.0, 16.0)]
    sel = {(r["workload"], r["B_mbps"], r["streams"]): r for r in rows}
    pol = (("offload", "offload everything", RED), ("half", "half the layers on the device", ORANGE),
           ("local", "whole model on the device", VIOLET), ("sequential", "no pipelining", TEAL))
    xs = np.arange(len(groups))
    k = len(pol)
    wbar = 0.8 / k
    handles = []
    for j, (key, lab, col) in enumerate(pol):
        vals = np.array([100 * (sel[(g[0], 80.0, g[1])][key] / sel[(g[0], 80.0, g[1])]["joint"] - 1) for g in groups])
        handles.append(ax.bar(xs + (j - (k - 1) / 2) * wbar, vals, width=wbar * 0.92, color=col, label=lab,
                              edgecolor="white", linewidth=0.4))
    ax.axhline(0, color=DKGRAY, linewidth=0.6)
    ax.set_xticks(xs, ["1", "4", "16"] * 3)
    for c, w in enumerate(order):
        ax.text(c * 3 + 1, -0.2, w, ha="center", va="top", fontsize=SMALL, transform=ax.get_xaxis_transform(), linespacing=1.1)
    ax.set_xlabel("requests sharing the cloud", labelpad=20)
    ax.set_ylabel("extra latency vs.\nthe joint optimum (%)", fontsize=SMALL)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    fig.legend(handles=handles, loc="outside upper center", fontsize=SMALL, ncol=4, handlelength=1.1, columnspacing=1.2,
               labelspacing=0.2, borderaxespad=0.0, handletextpad=0.5)
    fs.panel_label(ax, "(a)", dx=-0.11, dy=1.05)

    ax = axes[1]
    row = sel[("conv, 512-token chunks", 80.0, 4.0)]
    o = np.argsort(row["n"], kind="stable")
    n, s_, sh = (np.array(row["n"])[o], np.array(row["s"])[o], np.array(row["shares"])[o])
    ax.bar(np.arange(len(n)), s_, color=BLUE, width=0.72)
    ax.set_ylim(0, 29)
    ax.set_yticks([0, 10, 20])
    ax.set_xticks(np.arange(len(n)), [f"{int(v)}" for v in n])
    ax.set_xlabel("devices, ordered by prompt length\n(the number is the chunk count)", fontsize=SMALL)
    ax.set_ylabel("layers computed\non the device", fontsize=SMALL)
    ax2 = ax.twinx()
    ax2.scatter(np.arange(len(n)), sh * 100, color=RED, s=15, zorder=4)
    ax2.set_ylim(0, 100)
    ax2.set_yticks([0, 50, 100])
    ax2.set_ylabel("share of the\nupload link (%)", color=RED, fontsize=SMALL)
    ax2.tick_params(axis="y", colors=RED, labelsize=SMALL)
    ax2.spines["top"].set_visible(False)
    fs.panel_label(ax, "(b)", dx=-0.27, dy=1.04)
    return save_both(fig, "fig5_decisions")


# ---------------------------------------------------------------------------------------------- Fig 6
def fig6_online():
    e7 = load("e7_online.json")
    res = e7["results"]
    fs.apply_publication_style(STYLE)
    fig = plt.figure(figsize=(fs.TEXT_WIDTH, 2.04), layout="constrained")
    # a thin capacity strip above and tall lanes below, so that the six lane labels have room
    gs = fig.add_gridspec(2, 3, width_ratios=[1.45, 1.0, 1.0], height_ratios=[0.8, 1.95])
    ax_cap = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[1, 0], sharex=ax_cap)
    ax_b, ax_c = fig.add_subplot(gs[:, 1]), fig.add_subplot(gs[:, 2])
    kappas = sorted({r["kappa"] for r in res})
    rows = [r for r in res if r["N"] == 1]
    mid = e7["picks"][len(e7["picks"]) // 2]
    row = next(r for r in rows if r["trace"] == mid and r["kappa"] == kappas[1])
    W = 150  # seconds shown
    t = np.arange(W)
    mbps = np.array(row["B"])[:W] * 8 / 1e6
    ax_cap.fill_between(t, 0, mbps, color=P["neutral"], alpha=0.9, linewidth=0)
    ax_cap.set_ylim(0, 260)
    ax_cap.set_yticks([0, 150], ["0", "150"])
    ax_cap.set_ylabel("upload\n(Mbit/s)", fontsize=SMALL, labelpad=2)
    ax_cap.tick_params(labelbottom=False, labelsize=SMALL)
    lanes = (("static", "never change"), ("myopic", "every second"), ("hysteresis (theta=0.5)", "hysteresis (0.5)"),
             ("hysteresis (theta=2)", "hysteresis (2)"), ("lookahead", "look 8 s ahead"))
    mat = np.array([row["policies"][k]["splits"][:W] for k, _ in lanes] + [row["offline_splits"][:W]], dtype=float)
    cmap = plt.get_cmap("Blues")
    ax_r.pcolormesh(np.arange(W + 1), np.arange(len(mat) + 1), mat, cmap=cmap, vmin=-6, vmax=30, linewidth=0,
                    rasterized=False)
    ax_r.invert_yaxis()
    ax_r.set_yticks(np.arange(len(mat)) + 0.5, [lab for _, lab in lanes] + ["best possible"], fontsize=SMALL)
    ax_r.tick_params(length=0, labelsize=SMALL)
    ax_r.set_xlim(0, W)
    ax_r.set_xlabel("time (s)")
    ax_r.set_xticks([0, 50, 100, 150])
    for sp in ax_r.spines.values():
        sp.set_visible(False)
    fs.panel_label(ax_cap, "(a)", dx=-0.3, dy=1.22)  # above the two-line y-label of the capacity strip

    bars = (("static", "never change", GRAY), ("myopic", "re-optimise every second", RED),
            ("hysteresis (theta=0.5)", "hysteresis ($\\theta=0.5$)", ORANGE),
            ("hysteresis (theta=2)", "hysteresis ($\\theta=2$)", fs.darker(P["red_2"], 0.55)),
            ("lookahead", "look 8 s ahead", GREEN))
    xs = np.arange(len(kappas))
    wbar = 0.8 / len(bars)
    handles = []
    for j, (pk, lab, col) in enumerate(bars):
        reg = [np.mean([100 * r["policies"][pk]["regret"] for r in rows if r["kappa"] == kp]) for kp in kappas]
        mv = [np.mean([max(r["policies"][pk]["moved"], 0.5) for r in rows if r["kappa"] == kp]) for kp in kappas]
        handles.append(ax_b.bar(xs + (j - (len(bars) - 1) / 2) * wbar, reg, width=wbar * 0.92, color=col, label=lab,
                                edgecolor="white", linewidth=0.4))
        ax_c.bar(xs + (j - (len(bars) - 1) / 2) * wbar, mv, width=wbar * 0.92, color=col, edgecolor="white", linewidth=0.4)
    ax_b.set_yscale("log")
    ax_b.set_ylim(0.4, 2500)
    ax_b.set_yticks([1, 10, 100], ["1", "10", "100"])
    ax_b.set_ylabel("extra cost above\nthe best possible (%)", fontsize=SMALL)
    ax_c.set_yscale("log")
    ax_c.set_ylim(0.3, 30000)
    ax_c.set_yticks([1, 100, 10000], ["1", "100", "10000"])
    ax_c.set_ylabel("layers moved", fontsize=SMALL)
    for ax in (ax_b, ax_c):
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks(xs, [f"{k:g}" for k in kappas])
        ax.tick_params(labelsize=SMALL)
        ax.set_xlabel("cost of moving one\nlayer, $\\kappa$ (s)", fontsize=SMALL)
    fig.legend(handles=handles, loc="outside upper center", ncol=5, fontsize=SMALL, handlelength=1.1, labelspacing=0.2,
               columnspacing=0.9, borderaxespad=0.0, handletextpad=0.5)
    fs.panel_label(ax_b, "(b)", dx=-0.42, dy=1.06)
    fs.panel_label(ax_c, "(c)", dx=-0.42, dy=1.06)
    return save_both(fig, "fig6_online")
