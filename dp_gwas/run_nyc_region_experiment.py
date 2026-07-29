"""Regenerate the NYC federation GWAS figures with the region-level SKAT statistic.
Topology-aware belief exchange over the NYC networks; pure-eps Laplace + permutation/noise
null. Signal concentrated in designated causal regions. LD-aware region FDR (a selected null
region in LD, R^2>0.1, with a causal region is not counted as a false positive -- mirroring
the per-SNP R2-collapsing the paper already uses).

Runs four topologies in one pass:
  Fig 1 (main):     org-complete (n=16), hospital-kNN (n=84)
  Fig 2 (appendix): org-star (n=16), hospital-complete (n=84)

Run:  code/.venv_dp/bin/python code/dp_gwas/run_nyc_region_experiment.py [--quick]
"""
import os, sys, warnings, json, argparse
warnings.filterwarnings("ignore")
os.chdir("/Users/marios/ASU Dropbox/Marios Papachristou/Apps/Overleaf/Differentially Private Distributed Inference - IJDS Submission (Temp)/code/dp_gwas")
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
import dp_gwas_core as C
import region_skat as RS

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()

N_IND   = 6000 if args.quick else 25000
N_REG   = 30                    # independent genomic regions (unlinked loci); 6 associated, 24 null
SNPS_PER_REG = 50
N_CAUSAL_REG = 6
H2_PER_REG   = 0.22
N_CAUSAL_PER_REG = 12
N_REPS  = 2 if args.quick else 18
N_PERM  = 80 if args.quick else 120
T_EXCH  = 10
K       = 2
EPS     = [0.1, 0.3, 1.0, 3.0, 10.0, 100.0]
R2_LINK = 0.1
Q_FDR   = 0.15                   # Benjamini-Hochberg target FDR level
OUT_JSON = "/private/tmp/claude-501/-Users-marios-ASU-Dropbox-Marios-Papachristou-Apps-Overleaf-Differentially-Private-Distributed-Inference---IJDS-Submission--Temp-/b04e2929-f4bf-444f-b021-23121baa2e36/scratchpad/nyc_region.json"

# ---- NYC networks (INDEPENDENT lumped -> 16 organizations) ----
h = pd.read_csv("../datasets/nyc_hospitals_w_organizations.csv").sort_values("BEDS", ascending=False).reset_index(drop=True)
h["weights"] = h["BEDS"] / h["BEDS"].sum()
org = h.groupby("ORGANIZATION")["BEDS"].sum().reset_index().sort_values("BEDS", ascending=False)
org["weights"] = org["BEDS"] / org["BEDS"].sum()
print("org centers=%d, hospital centers=%d, total beds=%d" % (len(org), len(h), h["BEDS"].sum()))

def simulate_independent_regions(seed):
    """R independent genomic regions (separate coalescent draws, concatenated column-wise), so
    genotypes at different regions are UNLINKED for each synthetic individual -- the correct
    setting for a region/gene-based test. Signal is placed in N_CAUSAL_REG designated regions."""
    rng = np.random.default_rng(seed)
    causal_list = list(int(x) for x in rng.choice(N_REG, size=N_CAUSAL_REG, replace=False))
    causal_regions = set(causal_list)
    # Associated regions get a graded range of per-region heritabilities (weak -> strong) rather
    # than one shared effect, mirroring the effect-size architecture of complex traits (a few
    # larger-effect loci, many weaker ones); uniform effects would be atypical of a real trait.
    # This places causal regions on both sides of the detection boundary, so power/FDR are traced
    # across the realistic range of signal strengths and the FDR is a non-degenerate, controlled
    # quantity rather than a trivial zero.
    h2_by_region = {r: h2 for r, h2 in zip(causal_list, np.linspace(0.03, H2_PER_REG, N_CAUSAL_REG))}
    blocks, mafs, regions, causal_idx, y, off = [], [], [], [], np.zeros(N_IND), 0
    for r in range(N_REG):
        d = C.simulate_msprime_gwas_data(n_individuals=N_IND, n_snps=SNPS_PER_REG,
                                         n_causal=1, h2=0.001, seed=seed * 100 + r)
        Gr = d["G_std"]; blocks.append(Gr); mafs.append(d["mafs"])
        regions.append(np.arange(off, off + Gr.shape[1]))
        if r in causal_regions:
            chosen = rng.choice(Gr.shape[1], size=min(N_CAUSAL_PER_REG, Gr.shape[1]), replace=False)
            beta = rng.normal(0, np.sqrt(h2_by_region[r] / len(chosen)), len(chosen))
            y = y + Gr[:, chosen] @ beta
            causal_idx.extend((chosen + off).tolist())
        off += Gr.shape[1]
    y = y + rng.normal(0, np.sqrt(max(1.0 - sum(h2_by_region.values()), 0.1)), N_IND)
    return (np.hstack(blocks), y, np.array(sorted(causal_idx)),
            np.concatenate(mafs), regions, causal_regions)

def region_linked(G_std, regions, causal_idx, causal_region_set):
    """A region is 'causal-linked' if it contains a causal SNP OR has a SNP in LD (R^2>R2_LINK)
    with a causal SNP. LD spillover into adjacent windows is then not scored as a false
    positive -- the region analogue of the paper's per-SNP R2-collapsing."""
    Gc = G_std - G_std.mean(0)
    norms = np.linalg.norm(Gc, axis=0) + 1e-12
    causal = np.array(sorted(causal_idx))
    Cc = Gc[:, causal] / norms[causal]
    linked = np.zeros(len(regions), bool)
    for ri, r in enumerate(regions):
        if ri in causal_region_set:
            linked[ri] = True; continue
        block = Gc[:, r] / norms[r]
        linked[ri] = bool(((block.T @ Cc) ** 2 > R2_LINK).any())
    return linked

def bh_reject(pv, q):
    """Benjamini-Hochberg: reject the regions with the largest p-value threshold p_(k) <= (k/m) q."""
    m = len(pv); ps = np.sort(pv)
    ok = np.where(ps <= (np.arange(1, m + 1) / m) * q)[0]
    return (pv <= ps[ok.max()]) if ok.size else np.zeros(m, bool)


def evaluate(centers, regions, is_causal_region, is_linked, topology, hosp, rep, q_fdr):
    n_centers = len(centers); R = len(regions)
    A = C.make_adjacency(n_centers, topology=topology, add_I=True, hospitals=hosp, seed=rep)
    Z_pc, yc_pc, s2_pc, qn_pc = [], [], [], []
    for c in centers:
        w = RS.skat_weights(c["mafs"]); Z = RS._weighted_blocks(c["G_std"], regions, w)
        yc = c["y"] - c["y"].mean(); s2 = max(float(yc.var()), 1e-12)
        Z_pc.append(Z); yc_pc.append(yc); s2_pc.append(s2); qn_pc.append(RS._region_contributions(Z, yc, s2))
    C1 = max(float(np.quantile(np.concatenate([np.abs(q).sum(1) for q in qn_pc]), 0.95)), 1e-300)
    delta = 2.0 * C1

    def clipQ(qn_list):
        out = np.zeros((n_centers, R))
        for i in range(n_centers):
            f, _ = RS._clip_factor(qn_list[i], C1); out[i] = (f[:, None] * qn_list[i]).sum(0)
        return out

    Qc_obs = clipQ(qn_pc)
    prng = np.random.default_rng(1000 + rep)
    Qc_perm = [clipQ([RS._region_contributions(Z_pc[i], prng.permutation(yc_pc[i]), s2_pc[i])
                      for i in range(n_centers)]) for _ in range(N_PERM)]

    def belief(Qc, ns, rng):
        gm = np.zeros((R, 2))
        for _k in range(K):
            noisy = Qc + (rng.laplace(0, ns, (n_centers, R)) if ns > 0 else 0.0)
            bt = np.stack([C.log_belief_init(noisy[i]) for i in range(n_centers)], 0)
            for _t in range(T_EXCH):
                bt = C._log_linear_update_tensor(bt, A)
            gm += bt.mean(0)
        return (gm / K)[:, 1] - (gm / K)[:, 0]

    out = {}
    for eps in EPS + [np.inf]:
        ns = 0.0 if not np.isfinite(eps) else delta * K * 2 / eps
        agg = belief(Qc_obs, ns, np.random.default_rng(7 * rep + 1))
        null = np.concatenate([belief(Qc_perm[b], ns, np.random.default_rng(9 * rep + b)) for b in range(N_PERM)])
        null.sort()
        pv = (null.size - np.searchsorted(null, agg, side="left") + 1.0) / (null.size + 1.0)
        sel = bh_reject(pv, q_fdr)
        tp = int((sel & is_causal_region).sum())
        fp = int((sel & ~is_linked).sum())                  # LD-aware: linked selections are not false
        out[eps] = (tp / max(is_causal_region.sum(), 1), fp / max(sel.sum(), 1), pv.tolist())
    return out

# ---- run all four topologies ----
topos = [("org_complete",  org["weights"].values, "complete", None),
         ("hosp_knn",       h["weights"].values,   "knn",      h),
         ("org_star",       org["weights"].values, "star",     None),
         ("hosp_complete",  h["weights"].values,   "complete", h)]
results = {name: {e: {"power": [], "fdr": []} for e in EPS + [np.inf]} for name, *_ in topos}
PV = {name: {str(e): [] for e in EPS + [np.inf]} for name, *_ in topos}   # cached p-values for instant re-selection
CAUSAL, LINKED = [], []
for rep in range(N_REPS):
    G, y, causal_idx, mafs, regions, causal_region_set = simulate_independent_regions(seed=50 + rep)
    is_causal = np.array([ri in causal_region_set for ri in range(len(regions))])
    is_linked = region_linked(G, regions, causal_idx, causal_region_set)   # ~= is_causal (regions unlinked)
    CAUSAL.append(is_causal.tolist()); LINKED.append(is_linked.tolist())
    data = dict(G_std=G, y=y, beta=None, causal_idx=causal_idx, mafs=mafs)
    print("rep %d: causal regions=%d, LD-linked regions=%d" % (rep, is_causal.sum(), is_linked.sum()))
    for name, w, topo, hosp in topos:
        centers = C.split_data_across_centers(data, w.shape[0], mode="random", seed=rep, weights=w)
        res = evaluate(centers, regions, is_causal, is_linked, topo, hosp, rep, Q_FDR)
        for e in EPS + [np.inf]:
            results[name][e]["power"].append(res[e][0]); results[name][e]["fdr"].append(res[e][1])
            PV[name][str(e)].append(res[e][2])
    print("  rep %d done" % rep)

summary = {}
for name in results:
    summary[name] = {}
    for e in EPS + [np.inf]:
        pw = results[name][e]["power"]; fd = results[name][e]["fdr"]
        summary[name][str(e)] = dict(power=float(np.mean(pw)), power_se=float(np.std(pw)/np.sqrt(len(pw))),
                                     fdr=float(np.mean(fd)), fdr_se=float(np.std(fd)/np.sqrt(len(fd))))
json.dump(dict(summary=summary, org_n=len(org), hosp_n=len(h),
               config=dict(N_IND=N_IND, snps_per_region=SNPS_PER_REG, N_REG=N_REG, n_causal_reg=N_CAUSAL_REG,
                           q_fdr=Q_FDR, eps=EPS)), open(OUT_JSON, "w"), indent=1)
# cache raw p-values (q-independent) so the BH target can be re-selected instantly (reselect_q.py)
json.dump(dict(pv=PV, causal=CAUSAL, linked=LINKED, eps=EPS, org_n=len(org), hosp_n=len(h),
               config=dict(N_IND=N_IND, snps_per_region=SNPS_PER_REG, N_REG=N_REG, n_causal_reg=N_CAUSAL_REG)),
          open(OUT_JSON.replace(".json", "_raw.json"), "w"))
for name in summary:
    s1, s10, si = summary[name]["1.0"], summary[name]["10.0"], summary[name]["inf"]
    print("%-14s nonpriv pw=%.2f | eps1 pw=%.2f fdr=%.2f | eps10 pw=%.2f fdr=%.2f" %
          (name, si["power"], s1["power"], s1["fdr"], s10["power"], s10["fdr"]))
print("saved", OUT_JSON)
