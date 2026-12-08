"""Assemble gwas_hospitals_1.pdf (main), gwas_hospitals_2.pdf (appendix robustness) and
gwas_hospitals_knn.pdf (appendix kNN sweep) from nyc_region.json (region-level SKAT, NYC topologies).
Error bars are 95% confidence intervals (normal approximation, 1.96 s.e.) over the replicates.

Usage: python build_nyc_region_figure.py [--json results/nyc_region.json] [--out_dir <figures dir>]"""
import os, json, argparse
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Repo root (one level up from dp_gwas/); the repo may be checked out under any directory name.
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--json", default=os.path.join(CODE, "results", "nyc_region.json"))   # written by run_nyc_region_experiment.py
ap.add_argument("--out_dir", default=os.path.join(CODE, "figures"))   # reproduce.sh paper copies the figures into the manuscript
args = ap.parse_args(); os.makedirs(args.out_dir, exist_ok=True)
S = json.load(open(args.json))
summ, cfg = S["summary"], S["config"]
EPS = cfg["eps"]
QF = cfg.get("q_fdr", 0.15)   # Benjamini-Hochberg target FDR level
N_REPS = cfg.get("n_reps")
CI = 1.96   # error bars: 95% confidence interval = CI * standard error
h = pd.read_csv(os.path.join(CODE, "datasets", "nyc_hospitals_w_organizations.csv")).sort_values("BEDS", ascending=False)
org = h.groupby("ORGANIZATION")["BEDS"].sum().sort_values(ascending=False)

PCOL, FCOL = "#2166ac", "#b2182b"

def letter(ax, s):
    ax.text(-0.18, 1.04, s, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom", ha="left")

def panel(ax, key, title, loc, label=None):
    d = summ[key]
    pw = [d[str(e)]["power"] for e in EPS]; pwse = [CI * d[str(e)]["power_se"] for e in EPS]
    fd = [d[str(e)]["fdr"] for e in EPS];   fdse = [CI * d[str(e)]["fdr_se"] for e in EPS]
    axr = ax.twinx()   # power on the left y-axis, FDR on the right y-axis
    if label: letter(ax, label)
    ax.errorbar(EPS, pw, yerr=pwse, marker="o", lw=2.2, capsize=3, color=PCOL)
    ax.axhline(d["inf"]["power"], color=PCOL, ls=":", lw=1.4)   # non-private power baseline (power/left color)
    ax.text(0.03, d["inf"]["power"], "non-private", transform=ax.get_yaxis_transform(),
            ha="left", va="bottom", color=PCOL, fontsize=11)
    axr.errorbar(EPS, fd, yerr=fdse, marker="s", lw=2.2, ls="--", capsize=3, color=FCOL)
    axr.axhline(0.05, color=FCOL, ls=(0, (1, 2)), lw=1.2)       # FDR = 0.05 reference (FDR/right color)
    axr.text(0.03, 0.05, r"$\mathrm{FDR}=0.05$", transform=axr.get_yaxis_transform(),
             ha="left", va="bottom", color=FCOL, fontsize=11)
    ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.08); axr.set_ylim(-0.012, 0.3)
    ax.set_xlabel(r"Privacy budget $\varepsilon$")
    ax.set_ylabel("Power", color=PCOL); axr.set_ylabel("FDR", color=FCOL)
    ax.tick_params(axis="y", colors=PCOL); axr.tick_params(axis="y", colors=FCOL)
    ax.spines["left"].set_color(PCOL); axr.spines["right"].set_color(FCOL)
    ax.spines["top"].set_visible(False); axr.spines["top"].set_visible(False)
    ax.set_title(title); ax.grid(False)   # no legend: axis colors identify power (blue) / FDR (red)

def bed_panels(axc0, axc1):
    letter(axc0, "C")
    axc0.barh(np.arange(len(org)), org.values, color="gray"); axc0.set_yticks([])
    axc0.set_xlabel("# Beds"); axc0.set_ylabel("Org."); axc0.set_title("Bed distribution", fontsize=13)
    axc1.barh(np.arange(len(h)), h["BEDS"].values, color="gray"); axc1.set_yticks([])
    axc1.set_xlabel("# Beds"); axc1.set_ylabel("Hospital")
    for a in (axc0, axc1):
        a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)

def make_fig(keyA, titleA, locA, keyB, titleB, locB, out, with_beds):
    if with_beds:
        fig = plt.figure(figsize=(14, 4.1))
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.6])
        axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1])
        gsC = gs[0, 2].subgridspec(2, 1, hspace=0.6)
        bed_panels(fig.add_subplot(gsC[0, 0]), fig.add_subplot(gsC[1, 0]))
    else:
        fig, (axA, axB) = plt.subplots(1, 2, figsize=(10, 4.1))
    panel(axA, keyA, titleA, locA, "A"); panel(axB, keyB, titleB, locB, "B")
    fig.tight_layout()   # despine handled per-panel (twin axes keep their right spine)
    fig.savefig(out, bbox_inches="tight"); print("saved", out)

def make_knn_fig(out):
    """Neighborhood-size sweep (response to R2-3), PER-CENTER read-out: what each hospital holds after
    T iterations, tested against its own permutation null. Hospital-level network (n=84) with k=3, 6,
    16 nearest neighbors and fully connected, against the organization-level complete network (n=16).
    (The consensus statistic of Fig. 3 is graph-invariant, so the sweep is only informative here.)"""
    series = [("hosp_knn",      "Hospital-level, $k=3$",         "#c6dbef", "o", "-"),
              ("hosp_knn6",     "Hospital-level, $k=6$",         "#6baed6", "s", "-"),
              ("hosp_knn16",    "Hospital-level, $k=16$",        "#2171b5", "^", "-"),
              ("hosp_complete", "Hospital-level, complete",      "#08306b", "v", "-"),
              ("org_complete",  "Organization-level, complete",  "#4d4d4d", "D", "--")]
    series = [t for t in series if t[0] in summ]
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(10, 4.1))
    for key, lab, col, mk, ls in series:
        d = summ[key]
        for ax, stat in ((axA, "power_center"), (axB, "fdr_center")):
            y = [d[str(e)][stat] for e in EPS]; ye = [CI * d[str(e)][stat + "_se"] for e in EPS]
            ax.errorbar(EPS, y, yerr=ye, marker=mk, ls=ls, lw=2.0, capsize=3, color=col, label=lab)
        axA.axhline(d["inf"]["power_center"], color=col, ls=":", lw=1.0)   # non-private per-center ceiling
    axB.axhline(QF, color=FCOL, ls=(0, (1, 2)), lw=1.2)
    axB.text(0.03, QF, r"$\mathrm{FDR}=%g$" % QF, transform=axB.get_yaxis_transform(), ha="left", va="bottom", color=FCOL, fontsize=11)
    letter(axA, "A"); letter(axB, "B")
    axA.set_ylabel("Power (per center)"); axB.set_ylabel("FDR (per center)")
    axA.set_ylim(-0.03, 1.08); axB.set_ylim(-0.012, 0.3)
    axA.set_title("Power vs. neighborhood size"); axB.set_title("FDR vs. neighborhood size")
    for ax in (axA, axB):
        ax.set_xscale("log"); ax.set_xlabel(r"Privacy budget $\varepsilon$"); ax.grid(False)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axB.legend(loc="upper left", frameon=False, fontsize=9)   # legend in the FDR panel, whose upper half is empty
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight"); print("saved", out)

plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11})
ORG_N, HOSP_N = S["org_n"], S["hosp_n"]
OUT = args.out_dir
make_fig("org_complete", "Organization-level (complete, $n=%d$)" % ORG_N, "center right",
         "hosp_knn",     "Hospital-level (kNN, $n=%d$)" % HOSP_N, "upper left",
         OUT + "/gwas_hospitals_1.pdf", with_beds=True)
make_fig("org_star",      "Organization-level (star, $n=%d$)" % ORG_N, "center right",
         "hosp_complete", "Hospital-level (complete, $n=%d$)" % HOSP_N, "upper left",
         OUT + "/gwas_hospitals_2.pdf", with_beds=False)
if "hosp_knn16" in summ and "power_center" in summ["hosp_knn16"]["1.0"]:
    make_knn_fig(OUT + "/gwas_hospitals_knn.pdf")

print("replicates:", N_REPS, "| error bars: %.2f s.e. (95%% CI)" % CI)
for name in summ:
    d = summ[name]
    print("%-14s consensus nonpriv=%.2f | eps1 pw=%.2f±%.2f fdr=%.2f | eps3 pw=%.2f±%.2f | eps10 pw=%.2f±%.2f fdr=%.2f" %
          (name, d["inf"]["power"], d["1.0"]["power"], CI*d["1.0"]["power_se"], d["1.0"]["fdr"],
           d["3.0"]["power"], CI*d["3.0"]["power_se"], d["10.0"]["power"], CI*d["10.0"]["power_se"], d["10.0"]["fdr"]))
    if "power_center" in d["1.0"]:
        print("%-14s per-center nonpriv=%.2f | eps1 pw=%.2f | eps3 pw=%.2f | eps10 pw=%.2f±%.2f fdr=%.2f | eps100 pw=%.2f" %
              ("", d["inf"]["power_center"], d["1.0"]["power_center"], d["3.0"]["power_center"],
               d["10.0"]["power_center"], CI*d["10.0"]["power_center_se"], d["10.0"]["fdr_center"], d["100.0"]["power_center"]))
