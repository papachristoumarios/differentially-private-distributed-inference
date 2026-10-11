"""Regenerate the NYC federation GWAS figures with the region-level SKAT statistic.
Topology-aware belief exchange over the NYC networks; pure-eps Laplace + permutation/noise
null. Signal concentrated in designated causal regions. LD-aware region FDR (a selected null
region in LD, R^2>0.1, with a causal region is not counted as a false positive -- mirroring
the per-SNP R2-collapsing the paper already uses).

Runs six topologies in one pass:
  Fig 1 (main):      org-complete (n=16), hospital-kNN k=3 (n=84)
  Fig 2 (appendix):  org-star (n=16), hospital-complete (n=84)
  kNN sweep (appx):  hospital-kNN k=6 and k=16 (n=84)
Each finished replicate is checkpointed to results/nyc_region_reps/rep_NNN.json and skipped on
rerun, so an interrupted run resumes; delete that directory to recompute from scratch.

Run:  code/.venv_dp/bin/python code/dp_gwas/run_nyc_region_experiment.py [--quick] [--n_reps R --workers W]
"""
import os, sys, warnings, json, argparse, time
from concurrent.futures import ProcessPoolExecutor, as_completed
warnings.filterwarnings("ignore")
# Experiment drivers run from inside dp_gwas/ -- ../figures and ../datasets
# are relative to it (see CLAUDE.md).
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--n_reps", type=int, default=None,
                help="Monte Carlo replicates (default 18, or 2 with --quick); rep r uses seed 50+r")
ap.add_argument("--workers", type=int, default=1,
                help="replicates run in parallel (each worker is pinned to one BLAS thread)")
ap.add_argument("--q_fdr", type=float, default=0.05, help="Benjamini-Hochberg target FDR")
ap.add_argument("--out_json", default=None,
                help="summary output path (default code/results/nyc_region.json; raw p-values go to *_raw.json)")
args = ap.parse_args()
if args.workers > 1:   # one BLAS thread per worker, otherwise 12 workers x 12 threads thrash
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = "1"

import numpy as np, pandas as pd
import dp_gwas_core as C
import region_skat as RS
from stats import bh_reject

N_IND   = 6000 if args.quick else 25000
N_REG   = 30                    # independent genomic regions (unlinked loci); 6 associated, 24 null
SNPS_PER_REG = 50
N_CAUSAL_REG = 6
H2_PER_REG   = 0.22
N_CAUSAL_PER_REG = 12
N_REPS  = args.n_reps if args.n_reps is not None else (2 if args.quick else 18)
N_PERM  = 80 if args.quick else 120
T_EXCH  = 10
K       = 2
EPS     = [0.1, 0.3, 1.0, 3.0, 10.0, 100.0]
R2_LINK = 0.1
Q_FDR   = args.q_fdr             # Benjamini-Hochberg target FDR level (paper: q = 0.05)
RESULTS = os.path.join(os.pardir, "results")      # code/results/, alongside figures/
os.makedirs(RESULTS, exist_ok=True)
OUT_JSON = os.path.abspath(args.out_json) if args.out_json else os.path.join(RESULTS, "nyc_region.json")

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



def evaluate(centers, regions, is_causal_region, is_linked, topology, hosp, rep, q_fdr, topo_kwargs=None):
    n_centers = len(centers); R = len(regions)
    A = C.make_adjacency(n_centers, topology=topology, add_I=True, hospitals=hosp, seed=rep, **(topo_kwargs or {}))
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

# ---- run all topologies ----
# Fig 3 (main): org_complete, hosp_knn (k=3).  Fig EC (robustness): org_star, hosp_complete.
# kNN sweep (response to R2-3): hosp_knn6, hosp_knn16 vary the hospital neighborhood size at fixed n=84.
topos = [("org_complete",  org["weights"].values, "complete", None, {}),
         ("hosp_knn",       h["weights"].values,   "knn",      h,    {"k_neighbors": 3}),
         ("org_star",       org["weights"].values, "star",     None, {}),
         ("hosp_complete",  h["weights"].values,   "complete", h,    {}),
         ("hosp_knn6",      h["weights"].values,   "knn",      h,    {"k_neighbors": 6}),
         ("hosp_knn16",     h["weights"].values,   "knn",      h,    {"k_neighbors": 16})]
TOPO_NAMES = [t[0] for t in topos]
EPS_KEYS = [str(e) for e in EPS + [np.inf]]
# One small JSON per finished replicate, so an interrupted run resumes instead of restarting.
REPS_DIR = OUT_JSON[:-len(".json")] + "_reps"
os.makedirs(REPS_DIR, exist_ok=True)

def rep_path(rep):
    return os.path.join(REPS_DIR, "rep_%03d.json" % rep)

def run_rep(rep):
    """One Monte Carlo replicate over all topologies. Every random stream is seeded from `rep`
    alone, so the result is independent of how many replicates run or in what order/process they
    execute. Writes its checkpoint and returns its path."""
    G, y, causal_idx, mafs, regions, causal_region_set = simulate_independent_regions(seed=50 + rep)
    is_causal = np.array([ri in causal_region_set for ri in range(len(regions))])
    is_linked = region_linked(G, regions, causal_idx, causal_region_set)   # ~= is_causal (regions unlinked)
    data = dict(G_std=G, y=y, beta=None, causal_idx=causal_idx, mafs=mafs)
    per_topo = {}
    for name, w, topo, hosp, kw in topos:
        # cohort sizes proportional to bed counts (the heterogeneity the figure reports)
        centers = C.split_data_across_centers(data, w.shape[0], mode="weighted", seed=rep, weights=w)
        res = evaluate(centers, regions, is_causal, is_linked, topo, hosp, rep, Q_FDR, kw)
        per_topo[name] = {str(e): dict(power=res[e][0], fdr=res[e][1], pv=res[e][2]) for e in EPS + [np.inf]}
    out = dict(rep=rep, causal=is_causal.tolist(), linked=is_linked.tolist(), topos=per_topo)
    tmp = rep_path(rep) + ".tmp"
    json.dump(out, open(tmp, "w")); os.replace(tmp, rep_path(rep))   # atomic: no half-written checkpoints
    return rep_path(rep)

def load_rep(rep):
    d = json.load(open(rep_path(rep)))
    assert d["rep"] == rep and set(d["topos"]) >= set(TOPO_NAMES), "stale checkpoint %s" % rep_path(rep)
    return d

if __name__ == "__main__":
    t0 = time.time()
    todo = [r for r in range(N_REPS) if not os.path.exists(rep_path(r))]
    print("%d/%d replicates already checkpointed in %s; running %d" % (N_REPS - len(todo), N_REPS, REPS_DIR, len(todo)), flush=True)
    if args.workers > 1 and todo:
        # max_tasks_per_child=1: each replicate runs in a fresh process, so the ~1 GB it allocates
        # goes back to the OS instead of accumulating in long-lived workers.
        with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as ex:
            futs = {ex.submit(run_rep, rep): rep for rep in todo}
            for n_done, f in enumerate(as_completed(futs), 1):
                f.result()
                print("  rep %d done (%d/%d, %.0fs elapsed)" % (futs[f], n_done, len(todo), time.time() - t0), flush=True)
    else:
        for n_done, rep in enumerate(todo, 1):
            run_rep(rep)
            print("  rep %d done (%d/%d, %.0fs elapsed)" % (rep, n_done, len(todo), time.time() - t0), flush=True)

    reps = [load_rep(r) for r in range(N_REPS)]
    PV = {name: {k: [d["topos"][name][k]["pv"] for d in reps] for k in EPS_KEYS} for name in TOPO_NAMES}
    CAUSAL = [d["causal"] for d in reps]; LINKED = [d["linked"] for d in reps]
    summary = {}
    for name in TOPO_NAMES:
        summary[name] = {}
        for k in EPS_KEYS:
            pw = np.array([d["topos"][name][k]["power"] for d in reps]); fd = np.array([d["topos"][name][k]["fdr"] for d in reps])
            summary[name][k] = dict(power=float(pw.mean()), power_se=float(pw.std() / np.sqrt(len(pw))),
                                    fdr=float(fd.mean()), fdr_se=float(fd.std() / np.sqrt(len(fd))))
    json.dump(dict(summary=summary, org_n=len(org), hosp_n=len(h),
                   config=dict(N_IND=N_IND, snps_per_region=SNPS_PER_REG, N_REG=N_REG, n_causal_reg=N_CAUSAL_REG,
                               n_reps=N_REPS, q_fdr=Q_FDR, eps=EPS, T=T_EXCH, K=K)), open(OUT_JSON, "w"), indent=1)
    # cache raw p-values (q-independent) so the BH target can be re-selected instantly (reselect_nyc_q.py)
    json.dump(dict(pv=PV, causal=CAUSAL, linked=LINKED, eps=EPS, org_n=len(org), hosp_n=len(h),
                   config=dict(N_IND=N_IND, snps_per_region=SNPS_PER_REG, N_REG=N_REG, n_causal_reg=N_CAUSAL_REG,
                               n_reps=N_REPS)),
              open(OUT_JSON.replace(".json", "_raw.json"), "w"))
    for name in TOPO_NAMES:
        s1, s10, si = summary[name]["1.0"], summary[name]["10.0"], summary[name]["inf"]
        print("%-14s nonpriv pw=%.2f | eps1 pw=%.2f fdr=%.2f | eps10 pw=%.2f fdr=%.2f" %
              (name, si["power"], s1["power"], s1["fdr"], s10["power"], s10["fdr"]))
    print("saved", OUT_JSON, "(%d reps, %.0fs)" % (N_REPS, time.time() - t0))
