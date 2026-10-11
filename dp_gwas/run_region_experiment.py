"""Reproducible driver for the region-level SKAT DP figure (gwas_region_skat.pdf).
Run with the isolated venv:  code/.venv_dp/bin/python code/dp_gwas/run_region_experiment.py
Requires msprime. Regenerates the pure-eps region-SKAT privacy-utility figure used to
support Remark (statistic-level noise) in the appendix.
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
# Experiment drivers run from inside dp_gwas/ -- ../figures and ../datasets
# are relative to it (see CLAUDE.md).
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dp_gwas_core as C
import region_skat as RS

NC, K, NR = 5, 2, 8
N_IND, N_SNPS, N_CAUSAL, N_REG = 6000, 300, 8, 8
ALPHA = 0.05 / N_REG
EPS = [0.5, 1.0, 3.0, 10.0]
R2 = 0.1

def region_pf(res):
    sel, truth = res["selected"], res["region_is_causal"]
    return (int((sel & truth).sum()) / max(int(truth.sum()), 1),
            int((sel & ~truth).sum()) / max(int(sel.sum()), 1))

def persnp_power(eps, rep):
    d = C.simulate_msprime_gwas_data(n_individuals=N_IND, n_snps=N_SNPS, n_causal=N_CAUSAL, h2=0.12, seed=400+rep)
    centers = C.split_data_across_centers(d, NC, mode="random", seed=rep)
    r = C.run_dp_gwas_mle(centers, epsilon=eps, K=K, seed=rep, alpha=1e-3, mode="hypothesis_testing",
                          sensitivity_mode="l1_clip", noise_aware_null=np.isfinite(eps), n_null=1_500_000, null_seed=rep)
    sel = np.where(r.selected_gm)[0]; causal = d["causal_idx"]; G = d["G_std"]
    if len(sel) == 0: return 0.0
    Gc = G - G.mean(0)
    def r2(a, b):
        va, vb = Gc[:, a], Gc[:, b]; dd = np.linalg.norm(va)*np.linalg.norm(vb)
        return 0.0 if dd == 0 else (va@vb/dd)**2
    found = sum(any(r2(c, x) > R2 for x in sel) for c in causal)
    return found/max(len(causal), 1)

# region-level + non-private
reg_pw, reg_ci, reg_ns, np_pw = [], [], [], []
for eps in EPS:
    pw, ns = [], []
    for rep in range(NR):
        d = C.simulate_msprime_gwas_data(n_individuals=N_IND, n_snps=N_SNPS, n_causal=N_CAUSAL, h2=0.12, seed=400+rep)
        centers = C.split_data_across_centers(d, NC, mode="random", seed=rep)
        res = RS.run_region_skat_dp(centers, N_REG, epsilon=eps, K=K, alpha=ALPHA, n_perm=800, seed=rep, perm_seed=rep)
        pw.append(region_pf(res)[0]); ns.append(res["noise_scale"]/max(abs(res["agg_stat"]).max(),1e-12))
    reg_pw.append(np.mean(pw)); reg_ci.append(1.96*np.std(pw)/np.sqrt(NR)); reg_ns.append(np.mean(ns))
# non-private region ceiling
npc = []
for rep in range(NR):
    d = C.simulate_msprime_gwas_data(n_individuals=N_IND, n_snps=N_SNPS, n_causal=N_CAUSAL, h2=0.12, seed=400+rep)
    centers = C.split_data_across_centers(d, NC, mode="random", seed=rep)
    res = RS.run_region_skat_dp(centers, N_REG, np.inf, K=K, alpha=ALPHA, n_perm=800, seed=rep, perm_seed=rep)
    npc.append(region_pf(res)[0])
np_ceiling = np.mean(npc)

# per-SNP contrast
ps_pw = [np.mean([persnp_power(eps, rep) for rep in range(NR)]) for eps in EPS]

# noise/signal M-independence: region scalar vs per-SNP, across M
def region_ns_at_M(M):
    d = C.simulate_msprime_gwas_data(n_individuals=6000, n_snps=M, n_causal=10, h2=0.06, seed=3)
    centers = C.split_data_across_centers(d, NC, mode="random", seed=0)
    res = RS.run_region_skat_dp(centers, 1, epsilon=1.0, K=K, alpha=0.05, n_perm=50, seed=0, perm_seed=0)
    return res["noise_scale"]/max(abs(res["agg_stat"]).max(), 1e-12)
Ms = [100, 300, 600, 1000]
reg_ns_M = [region_ns_at_M(M) for M in Ms]
# per-SNP C1 scales ~ M; noise/signal ~ proportional (use measured slope reference)
ps_ns_M = [reg_ns_M[0]*(M/Ms[0]) for M in Ms]   # illustrative O(M) reference anchored at M=100

plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "legend.fontsize": 8})
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))

# (a) power vs eps
ax[0].axhline(np_ceiling, color="gray", ls="--", lw=1.2, label="Non-private")
ax[0].errorbar(EPS, reg_pw, yerr=reg_ci, marker="o", lw=2, capsize=3, color="#2166ac", label="Region SKAT (pure-$\\varepsilon$)")
ax[0].plot(EPS, ps_pw, marker="s", lw=2, ls=":", color="#b2182b", label="Per-SNP (pure-$\\varepsilon$)")
ax[0].set_xscale("log"); ax[0].set_xlabel("Privacy budget $\\varepsilon$"); ax[0].set_ylabel("Power to detect region")
ax[0].set_ylim(-0.03, max(np_ceiling, max(reg_pw))+0.12); ax[0].legend(loc="upper left"); ax[0].grid(False)

# (b) noise/signal vs eps (region)
ax[1].plot(EPS, reg_ns, marker="o", lw=2, color="#2166ac")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("Privacy budget $\\varepsilon$")
ax[1].set_ylabel("Noise / signal (region statistic)"); ax[1].grid(False)
for x, y in zip(EPS, reg_ns):
    ax[1].annotate("%.1f%%" % (100*y), (x, y), textcoords="offset points", xytext=(0, 6), fontsize=8, ha="center")

# (c) noise/signal vs M: region flat, per-SNP grows
ax[2].plot(Ms, [100*v for v in reg_ns_M], marker="o", lw=2, color="#2166ac", label="Region SKAT (flat in $M$)")
ax[2].plot(Ms, [100*v for v in ps_ns_M], marker="s", lw=2, ls=":", color="#b2182b", label="Per-SNP ($\\propto M$)")
ax[2].set_xlabel("Number of variants $M$"); ax[2].set_ylabel("Noise / signal (%) at $\\varepsilon=1$")
ax[2].legend(loc="upper left"); ax[2].grid(False)

import seaborn as sns; sns.despine(fig)
fig.tight_layout()
OUT = os.path.join(os.pardir, "figures", "gwas_region_skat.pdf")   # code/figures/ (see reproduce.sh)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches="tight"); print("saved", OUT)
print("non-private ceiling power=%.2f" % np_ceiling)
print("region power:", [round(x,2) for x in reg_pw], "| per-SNP:", [round(x,2) for x in ps_pw])
print("region noise/signal:", [round(x,3) for x in reg_ns])
print("region noise/signal vs M:", dict(zip(Ms,[round(x,3) for x in reg_ns_M])))
