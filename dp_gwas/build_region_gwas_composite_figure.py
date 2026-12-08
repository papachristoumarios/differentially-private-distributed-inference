"""Assemble gwas.pdf (region-level composite: heritability / #centers / cohort) from region_composite.json.
Twin-axis styling matched to the NYC figure (EC.5): power on the left (blue), FDR on the right (red),
inline text labels instead of a legend, coloured spines, dotted non-private power and FDR=0.05 lines."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
# Overleaf project root (two levels up from dp_gwas/): figures are written
# straight into its log-linear/figures/.
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the code/ repo root
import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--json", default=os.path.join(CODE, "results", "region_composite.json"))
ap.add_argument("--out_dir", default=os.path.join(CODE, "figures"))
args = ap.parse_args(); os.makedirs(args.out_dir, exist_ok=True)
S = json.load(open(args.json))   # written by run_region_gwas_composite.py
g = S["grids"]

PCOL, FCOL = "#2166ac", "#b2182b"

def letter(ax, s):   # panel letter, same placement as in the NYC figures
    ax.text(-0.18, 1.04, s, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom", ha="left")

def series(block, xs, tag, field):
    return ([S[block]["%s|%s" % (x, tag)][field] for x in xs],
            [S[block]["%s|%s" % (x, tag)][field + "_se"] for x in xs])

def _common(ax, xs, pw, pwse, npw, xlabel, title, np_pos):
    ax.errorbar(xs, pw, yerr=pwse, marker="o", lw=2.2, capsize=3, color=PCOL)   # power (DP)
    ax.plot(xs, npw, color=PCOL, ls=":", lw=1.4)                               # non-private power
    if np_pos == "left":
        ax.text(0.03, npw[0], "non-private", transform=ax.get_yaxis_transform(),
                ha="left", va="bottom", color=PCOL, fontsize=10)
    else:
        ax.text(0.97, npw[-1], "non-private", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", color=PCOL, fontsize=10)
    ax.set_ylim(-0.03, 1.08)
    ax.set_xlabel(xlabel); ax.set_ylabel("Power", color=PCOL)
    ax.tick_params(axis="y", colors=PCOL); ax.spines["left"].set_color(PCOL)
    ax.spines["top"].set_visible(False)
    ax.set_title(title); ax.grid(False)

def twin_panel(ax, xs, pw, pwse, fd, fdse, npw, xlabel, title, np_pos="left"):
    axr = ax.twinx()   # power on the left, FDR on the right
    _common(ax, xs, pw, pwse, npw, xlabel, title, np_pos)
    axr.errorbar(xs, fd, yerr=fdse, marker="s", lw=2.2, ls="--", capsize=3, color=FCOL)   # FDR (DP)
    axr.axhline(0.05, color=FCOL, ls=(0, (1, 2)), lw=1.2)                                 # FDR = 0.05
    axr.text(0.03, 0.05, r"$\mathrm{FDR}=0.05$", transform=axr.get_yaxis_transform(),
             ha="left", va="bottom", color=FCOL, fontsize=10)
    axr.set_ylim(-0.004, 0.075); axr.set_ylabel("FDR", color=FCOL)
    axr.tick_params(axis="y", colors=FCOL); axr.spines["right"].set_color(FCOL)
    axr.spines["top"].set_visible(False)

def power_panel(ax, xs, pw, pwse, npw, xlabel, title, np_pos="right"):
    _common(ax, xs, pw, pwse, npw, xlabel, title, np_pos)
    ax.spines["right"].set_visible(False)   # no FDR on this sweep -> single (power) axis

plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12})
fig, ax = plt.subplots(1, 3, figsize=(14, 4.1))

# (A) heritability -- power + FDR
h2 = g["h2"]
pw, pwse = series("heritability", h2, "dp", "power"); fd, fdse = series("heritability", h2, "dp", "fdr")
npw, _ = series("heritability", h2, "nodp", "power")
twin_panel(ax[0], h2, pw, pwse, fd, fdse, npw, r"Top per-region heritability $h^2_{\max}$", "Heritability", "left"); letter(ax[0], "A")

# (B) number of centers -- power only
nc = g["ncent"]
pw, pwse = series("centers", nc, "dp", "power"); npw, _ = series("centers", nc, "nodp", "power")
power_panel(ax[1], nc, pw, pwse, npw, "Number of centers $n$", "Federation size", "right"); letter(ax[1], "B")

# (C) cohort size -- power + FDR
nn = g["ncoh"]
pw, pwse = series("cohort", nn, "dp", "power"); fd, fdse = series("cohort", nn, "dp", "fdr")
npw, _ = series("cohort", nn, "nodp", "power")
twin_panel(ax[2], nn, pw, pwse, fd, fdse, npw, "Cohort size $N$", "Cohort size", "left"); letter(ax[2], "C")

fig.tight_layout()
out = os.path.join(args.out_dir, "gwas.pdf")
fig.savefig(out, bbox_inches="tight"); print("saved", out)
