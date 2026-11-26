"""Shared settings for the figure scripts (so that they do not import each other)."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))  # runs with python -I
from edgeopt import figstyle as fs  # noqa: E402

P = fs.PALETTE
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper", "figures")
PREVIEW = os.path.join(ROOT, "_scratch", "previews")
STYLE = fs.FigureStyle(font_size=7.5, axes_linewidth=0.7)
BLUE, BLUE2, RED, GREEN, TEAL, VIOLET, GRAY, DKGRAY = (P["blue_main"], P["blue_secondary"], P["red_strong"],
                                                         fs.darker(P["green_3"], 0.55), P["teal"], P["violet"],
                                                         P["gray_1"], P["gray_2"])


def load(name):
    return json.load(open(os.path.join(RESULTS, name)))


def save_both(fig, name):
    """Vector PDF for the paper and a PNG preview (same figure object, same layout)."""
    paths = fs.finalize_figure(fig, os.path.join(OUT, name), formats=["pdf"], close=False)
    fs.finalize_figure(fig, os.path.join(PREVIEW, name), formats=["png"], dpi=220, close=True)
    print("wrote", paths[0])
    return paths[0]
