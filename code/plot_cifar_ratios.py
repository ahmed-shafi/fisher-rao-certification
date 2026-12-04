"""Figure 2 of the article: what converting a Fisher--Rao radius into a probability
bound loses on real outputs, image by image, for the pretrained CIFAR-10 and CIFAR-100 networks at the +-15 degree
rotation budget.

Data: the result file run/cifar_nodes_exact.json. For each
node-certified image (cert = True) at the low budget:
  u          = u0, the mass outside the predicted class at the identity
  Le Cam     = lecam_ratio = sin(R) / T   (R = largest node displacement R_acc, T = largest node total variation)
  exact      = C / T                      (C = Theorem 3(i) with p = p0 = p_x and radius R)
Per image the Le Cam / exact ratio is the closed form 1 / sin(2 arcsin sqrt(u) + R), so no guide curve at a single R
is drawn (confident images also move less). Binned medians (equal-count bins in log u) summarize each cloud.
Every property the caption and text state is ASSERTED: the per-image Le Cam ratio equals sin(R)/T; the exact ratio is
>= 1 (a sound bound) and below the Le Cam ratio on every image; the medians equal the values the article quotes
(the summary block's lecam_over_T_cert / C_over_T_cert medians); counts equal the node-certified counts.
N_BINS is quoted in the caption.
Sidecar: exactly what is plotted, recomputable from the result file.
Run:  python plot_cifar_ratios.py   ->  ../figure_cifar_ratios.pdf + ../figure_cifar_ratios.data.json
"""
import json
import math
import os
import statistics
import sys

import numpy as np

sys.dont_write_bytecode = True          # never leave a cache in the paper's code folder
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig_style as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

RUN = os.path.join(HERE, "run", "cifar_nodes_exact.json")
BUDGET = "15"           # the registered budget of the comparison (H2/H3 of cifar_nodes_exact.py at 15 degrees)
N_BINS = 12             # equal-count bins in log u for the medians
NAMES = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}


def per_image(d, ds, b):
    U, LE, EX, R = [], [], [], []
    for k, u in sorted(d["units"].items()):
        if not k.startswith(f"{ds}_b{b}_"):
            continue
        le_it = iter(u["lecam_ratio"])
        for i, c in enumerate(u["cert"]):
            if not c:
                continue
            le = next(le_it)
            t, cc, r = u["T"][i], u["C"][i], u["R_acc"][i]
            assert abs(math.sin(r) / t / le - 1) < 1e-12, "lecam_ratio = sin(R)/T"
            assert cc >= t * (1 - 1e-12) and cc / t < le, "exact conversion: sound, below Le Cam"
            U.append(u["u0"][i]); LE.append(le); EX.append(cc / t); R.append(r)
    s = d["summary"][ds][b]
    assert len(U) == s["node_cert"], "plotted images = node-certified images"
    assert statistics.median(LE) == s["lecam_over_T_cert"]["median"]
    assert math.isclose(statistics.median(EX), s["C_over_T_cert"]["median"], rel_tol=1e-12)
    return np.array(U), np.array(LE), np.array(EX), np.array(R)


def binned_median(u, y, n_bins):
    order = np.argsort(u)
    chunks = np.array_split(order, n_bins)
    return (np.array([float(np.exp(np.median(np.log(u[c])))) for c in chunks]),
            np.array([float(np.median(y[c])) for c in chunks]))


def main():
    d = json.load(open(RUN, encoding="utf-8"))
    assert not d["config"]["smoke"]
    fs.setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True, sharey=True)
    side = {"budget_deg": float(BUDGET), "n_bins": N_BINS, "datasets": {}}
    for ax, ds, letter in zip(axes, ("cifar10", "cifar100"), "ab"):
        u, le, ex, r = per_image(d, ds, BUDGET)
        r_med = float(np.median(r))  # recorded in the sidecar (the text quotes the median displacement)
        # The clouds establish the image-by-image result; the binned medians carry
        # the visual hierarchy. Keep thousands of points visible without letting
        # them compete with the two summary curves.
        ax.axhline(1.0, color=fs.COL["realized"], lw=1.0, ls=":", zorder=1)
        ax.scatter(u, le, s=1.5, color=fs.COL["lecam"], alpha=0.14, linewidths=0, zorder=2)
        ax.scatter(u, ex, s=1.5, color=fs.COL["exact"], alpha=0.16, linewidths=0, zorder=2)
        bu, ble = binned_median(u, le, N_BINS)
        _, bex = binned_median(u, ex, N_BINS)
        ax.plot(bu, ble, color=fs.COL["lecam"], lw=2.0, marker="o", ms=3.0,
                markeredgecolor="white", markeredgewidth=0.35, zorder=4)
        ax.plot(bu, bex, color=fs.COL["exact"], lw=2.2, marker="o", ms=3.0,
                markeredgecolor="white", markeredgewidth=0.35, zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("mass outside the predicted class, $u$\n"
                      r"more confident $\longleftarrow$     $\longrightarrow$ less confident")
        ax.set_title(f"{NAMES[ds]}: {len(u)} node-certified images", fontsize=fs.TEXT_PT, pad=4)
        fs.panel_letter(ax, letter, x=-0.02, y=1.0)
        side["datasets"][ds] = {"u": u.tolist(), "lecam": le.tolist(), "exact": ex.tolist(), "R_median": r_med,
                                "bin_u": bu.tolist(), "bin_lecam": ble.tolist(), "bin_exact": bex.tolist()}
    axes[0].set_ylabel("bound / realized change")
    axes[0].set_ylim(0.75, 5e4)
    axes[0].set_yticks([1, 10, 100, 1000, 10000])
    # journal style: a thousands comma for five or more digits, none for four
    axes[0].set_yticklabels(["1", "10", "100", "1000", "10,000"])
    axes[0].set_xlim(5e-12, 0.5)
    axes[0].set_xticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2])
    # direct labels (panel a only; the colours are the same in panel b and in Figure 1b)
    ax = axes[0]
    ax.text(1e-11, 4e3, "Le Cam route\n(bin medians)", color=fs.COL["lecam"],
            fontsize=fs.SMALL_PT, ha="left", linespacing=0.95)
    ax.text(1e-11, 4.5, "exact conversion\n(bin medians)", color=fs.COL["exact"],
            fontsize=fs.SMALL_PT, ha="left", linespacing=0.95)
    ax.text(1e-11, 1.10, "ideal = realized change", color=fs.COL["realized"],
            fontsize=fs.SMALL_PT, ha="left", va="bottom")
    fig.tight_layout(w_pad=1.2)
    json.dump(side, open(os.path.join(HERE, "..", "figure_cifar_ratios.data.json"), "w"))
    fig.savefig(os.path.join(HERE, "..", "figure_cifar_ratios.pdf"), metadata={"CreationDate": None})
    fig.savefig(os.path.join(os.environ.get("TEMP", HERE), "figure_cifar_ratios_preview.png"), dpi=250)
    for ds, v in side["datasets"].items():
        print(ds, "n", len(v["u"]), "R_med", round(v["R_median"], 4), "bin medians Le Cam",
              [round(x, 1) for x in v["bin_lecam"]])


if __name__ == "__main__":
    main()
