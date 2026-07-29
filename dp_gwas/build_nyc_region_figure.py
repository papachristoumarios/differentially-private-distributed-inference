"""Assemble gwas_hospitals_1.pdf (main) and gwas_hospitals_2.pdf (appendix) from
nyc_region.json (region-level SKAT, four NYC topologies)."""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Overleaf project root (two levels up from dp_gwas/): figures are written
# straight into its log-linear/figures/.
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S = json.load(open("/private/tmp/claude-501/-Users-marios-ASU-Dropbox-Marios-Papachristou-Apps-Overleaf-Differentially-Private-Distributed-Inference---IJDS-Submission--Temp-/b04e2929-f4bf-444f-b021-23121baa2e36/scratchpad/nyc_region.json"))
summ, cfg = S["summary"], S["config"]
EPS = cfg["eps"]
QF = cfg.get("q_fdr", 0.15)   # Benjamini-Hochberg target FDR level
h = pd.read_csv(BASE + "/code/datasets/nyc_hospitals_w_organizations.csv").sort_values("BEDS", ascending=False)
org = h.groupby("ORGANIZATION")["BEDS"].sum().sort_values(ascending=False)

PCOL, FCOL = "#2166ac", "#b2182b"

def panel(ax, key, title, loc):
    d = summ[key]
    pw = [d[str(e)]["power"] for e in EPS]; pwse = [d[str(e)]["power_se"] for e in EPS]
    fd = [d[str(e)]["fdr"] for e in EPS];   fdse = [d[str(e)]["fdr_se"] for e in EPS]
    axr = ax.twinx()   # power on the left y-axis, FDR on the right y-axis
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
    panel(axA, keyA, titleA, locA); panel(axB, keyB, titleB, locB)
    fig.tight_layout()   # despine handled per-panel (twin axes keep their right spine)
    fig.savefig(out, bbox_inches="tight"); print("saved", out)

plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11})
ORG_N, HOSP_N = S["org_n"], S["hosp_n"]
make_fig("org_complete", "Organization-level (complete, $n=%d$)" % ORG_N, "center right",
         "hosp_knn",     "Hospital-level (kNN, $n=%d$)" % HOSP_N, "upper left",
         BASE + "/log-linear/figures/gwas_hospitals_1.pdf", with_beds=True)
make_fig("org_star",      "Organization-level (star, $n=%d$)" % ORG_N, "center right",
         "hosp_complete", "Hospital-level (complete, $n=%d$)" % HOSP_N, "upper left",
         BASE + "/log-linear/figures/gwas_hospitals_2.pdf", with_beds=False)

for name in ["org_complete", "hosp_knn", "org_star", "hosp_complete"]:
    d = summ[name]
    print("%-14s nonpriv=%.2f | eps1 pw=%.2f fdr=%.2f | eps10 pw=%.2f fdr=%.2f" %
          (name, d["inf"]["power"], d["1.0"]["power"], d["1.0"]["fdr"], d["10.0"]["power"], d["10.0"]["fdr"]))
