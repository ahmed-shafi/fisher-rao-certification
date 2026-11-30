"""Figure S1 of the article's Supplementary Materials (operating characteristic), drawn from the result file only.

Reads run/operating_curve.json (no retraining) and writes ../figure_operating_curve.pdf (vector)
plus a PNG preview next to it. Three panels share the budget axis theta_max:
  (a) certified pass rate with Wilson 95% intervals (n = n_eval, fixed across budgets);
  (b) the uncertified share decomposed into empirical flips and conservative refusals
      (certified + flipped + refused = n_eval exactly; refusals are R >= delta without a flip);
  (c) mean Fisher-Rao displacement R against the mean boundary distance delta (headroom).
The released pilot's operating point (15 deg) is marked in every panel.

Run:  python plot_operating_curve.py
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figure_operating_curve")
Z95 = 1.959963984540054
# the article's shared palette (fig_style.py) -- certified, flipped
# and refused take their colours from Figure 1(a); data, panels and sidecar unchanged
PALETTE = {"blue_main": "#1F5FA8", "red_strong": "#CC79A7", "neutral": "#E69F00",
           "teal": "#0072B2", "violet": "#7A7A7A"}


def wilson(k, n, z=Z95):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def main():
    oc = json.load(open(os.path.join(HERE, "run", "operating_curve.json")))
    th = np.array(oc["theta_max_deg"])
    n = oc["n_eval"]
    k_pass = np.rint(np.array(oc["cert_pass_rate"]) * n).astype(int)
    k_flip = np.rint(np.array(oc["empirical_flip_rate"]) * n).astype(int)
    k_ref = np.array(oc["notcert_noflip"])
    assert np.all(k_pass + k_flip + k_ref == n), "outcome counts do not partition n_eval"
    assert all(v == 0 for v in oc["cert_but_flipped"]), "soundness violated in the released JSON"
    op = 15.0

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.8,
        "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7, "legend.frameon": False, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
    })
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.15), constrained_layout=True)

    # (a) certified pass rate + Wilson band
    ax = axes[0]
    lo, hi = zip(*(wilson(k, n) for k in k_pass))
    ax.fill_between(th, lo, hi, color=PALETTE["blue_main"], alpha=0.15, lw=0, label="Wilson 95%")
    ax.plot(th, 100 * k_pass / n, "-o", color=PALETTE["blue_main"], ms=3.2, lw=1.4, label="certified")
    ax.set_ylim(86, 100.5)
    ax.set_ylabel("certified pass rate (%)")
    ax.set_title("(a) certified", loc="left")
    ax.legend(loc="lower left")

    # (b) uncertified share = flips + conservative refusals (stacked bars, counts annotated)
    ax = axes[1]
    w = 1.7
    fl = 100 * k_flip / n
    rf = 100 * k_ref / n
    ax.bar(th, fl, width=w, color=PALETTE["red_strong"], label="flipped on the grid")
    ax.bar(th, rf, width=w, bottom=fl, color=PALETTE["neutral"], label="refused, no flip")
    flo, fhi = zip(*(wilson(k, n) for k in k_flip))
    ax.errorbar(th, fl, yerr=[fl - np.array(flo), np.array(fhi) - fl], fmt="none",
                ecolor="black", elinewidth=0.6, capsize=1.5)
    nudge = {2.0: -0.9, 5.0: 0.9}  # the two closest budgets: keep their labels apart
    for x, a, b, top in zip(th, k_flip, k_ref, fhi):
        ax.text(x + nudge.get(float(x), 0.0), max(top, 100 * (a + b) / n) + 0.3, f"{a}+{b}",
                ha="center", va="bottom", fontsize=6.5)
    ax.set_ylim(0, 13.5)
    ax.set_xlim(-1.8, 32.0)  # room for the nudged "2+0" label left of the first bar
    ax.set_ylabel(f"share of the {n} points (%)")
    ax.set_title("(b) not certified (flips + refusals)", loc="left")
    leg = ax.legend(loc="upper left", frameon=True, framealpha=1.0, edgecolor="none")
    leg.set_zorder(5)

    # (c) mean displacement vs mean boundary distance (Fisher-Rao units)
    ax = axes[2]
    ax.plot(th, oc["mean_R"], "-s", color=PALETTE["teal"], ms=3, lw=1.4, label=r"mean $R$")
    ax.axhline(float(np.mean(oc["mean_delta"])), color=PALETTE["violet"], lw=1.1, ls="--",
               label=r"mean $\delta$")
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("Fisher–Rao units")
    ax.set_title("(c) displacement vs. margin", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.52))

    for ax in axes:
        ax.axvline(op, color="0.35", lw=0.7, ls=":", zorder=0)
        ax.set_xticks(th)
        ax.set_xticklabels([f"{t:g}" for t in th])
        ax.set_xlabel(r"family budget $\theta_{\max}$ (deg)")
    axes[2].text(op + 0.8, 0.30, "benchmark\n" + r"($\theta_{\max}=15$°)", fontsize=7.4,
                 color="0.3", va="center")

    fig.savefig(OUT + ".pdf", metadata={"CreationDate": None})
    fig.savefig(OUT + ".png", dpi=300)
    # sidecar: the plotted series
    import json as _json
    _json.dump({"theta": th.tolist(), "n": n, "k_pass": k_pass.tolist(), "k_flip": k_flip.tolist(),
                "k_ref": k_ref.tolist(), "wilson_lo": list(lo), "wilson_hi": list(hi),
                "mean_R": oc["mean_R"], "mean_delta_mean": float(np.mean(oc["mean_delta"]))},
               open(os.path.join(HERE, "..", "figure_operating_curve.data.json"), "w"), indent=1)
    print("wrote", OUT + ".pdf")


if __name__ == "__main__":
    main()
