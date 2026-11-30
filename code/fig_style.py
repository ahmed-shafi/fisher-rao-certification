"""Shared style of the article's figures.

One palette for the whole paper, Okabe-Ito (colour-blind safe, prints in grayscale through line style and marker):
the same colour means the same certificate in every figure.
  Le Cam route        vermillion  #D55E00   solid
  exact conversion    green       #009E73   solid, thicker
  logistic bound      blue        #0072B2   dashed
  realized change     near-black  #222222   thin
Outcomes in the geometry schematic use the remaining hues: certified = dark blue #1F5FA8, refused = orange #E69F00,
flipped = reddish purple #CC79A7 (sky blue #56B4E9 is too light in print).
Text: DejaVu Sans, 7.5-8.5 pt at printed size, never below 7 pt.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"lecam": "#D55E00", "exact": "#009E73", "logistic": "#0072B2", "realized": "#222222",
       "certified": "#1F5FA8", "refused": "#E69F00", "flipped": "#CC79A7", "tie": "#6E6E6E",
       "cells": ["#EEF3F9", "#EEF6F0", "#FBF0EC"], "guide": "#7A7A7A"}
TEXT_PT, SMALL_PT = 8.0, 7.5


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": TEXT_PT, "axes.labelsize": TEXT_PT,
        "xtick.labelsize": SMALL_PT, "ytick.labelsize": SMALL_PT, "legend.fontsize": SMALL_PT,
        "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "mathtext.fontset": "dejavusans",
    })


def panel_letter(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=TEXT_PT + 0.5, fontweight="bold",
            ha="left", va="bottom")
