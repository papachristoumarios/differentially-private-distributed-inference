"""The NYC federation GWAS study (Figure 3, Figure EC.4 and the neighborhood-size sweep).

Region-level SKAT with the pure-eps Laplace release of Theorem EC.5 (region_skat.py): every center
clips each individual's weighted score contribution in L1 to a constant C1 that is FIXED IN ADVANCE
on an independent pilot simulation, adds Laplace(2 C1 K / eps) noise to its M-dimensional score
vector, and everything downstream (region statistics, belief exchange over the network, the
permutation null, Benjamini-Hochberg selection) is post-processing. Genotypes are standardised and
weighted with the allele frequencies of a public reference panel, and the phenotype is centred and
scaled with fixed reference values, so that an individual's contribution depends on nobody else.
Signal sits in designated causal regions; LD-aware region FDR (a selected null region in LD,
R^2 > 0.1, with a causal region is not counted as a false positive).

Six topologies in one pass:
  Figure 3:          org-complete (n=16), hospital-kNN k=3 (n=84)
  Figure EC.4:       org-star (n=16), hospital-complete (n=84)
  kNN sweep (EC.5):  hospital-kNN k=6 and k=16 (n=84)
Two read-outs per topology: the consensus (network-mean) log-odds, which is the statistic of
Figure 3 and is invariant to the graph for doubly stochastic weights, and each center's own
log-odds after T iterations (what a hospital holds when the protocol stops), where connectivity
and neighborhood size enter. Each replicate is checkpointed in results/nyc_region_reps/rep_NNN.json
and skipped on rerun, so an interrupted run resumes; delete that directory to start over.

Run:  code/.venv_dp/bin/python code/dp_gwas/run_nyc_region_experiment.py [--quick] [--n_reps R --workers W]
"""
import os, sys, warnings, json, argparse, time
from concurrent.futures import ProcessPoolExecutor, as_completed
warnings.filterwarnings("ignore")
# Experiment drivers run from inside dp_gwas/ -- ../results and ../datasets are relative to it.
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--n_reps", type=int, default=None,
                help="Monte Carlo replicates (default 100, or 2 with --quick); rep r uses seed 50+r")
ap.add_argument("--workers", type=int, default=1,
                help="replicates run in parallel (each worker is pinned to one BLAS thread)")
ap.add_argument("--q_fdr", type=float, default=0.05, help="Benjamini-Hochberg target FDR")
ap.add_argument("--out_json", default=None,
                help="summary output path (default code/results/nyc_region.json; raw p-values go to *_raw.json)")
args = ap.parse_args()
if args.workers > 1:   # one BLAS thread per worker, otherwise the workers' threads thrash
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = "1"

import numpy as np, pandas as pd
import dp_gwas_core as C
import region_skat as RS
from stats import bh_reject

MECHANISM = "score-vector-laplace-v4"   # tag written into every checkpoint; stale checkpoints are recomputed
N_IND   = 6000 if args.quick else 25000
N_REF   = 5000                  # public reference panel (variant selection, allele frequencies, SKAT weights)
MIN_REF_COUNT = 5               # variants need >= 5 minor alleles in the panel (minimum-allele-count QC)
N_REG   = 30                    # independent genomic regions (unlinked loci); 6 associated, 24 null
SNPS_PER_REG = 50
N_CAUSAL_REG = 6
H2_PER_REG   = 0.22
N_CAUSAL_PER_REG = 12
N_REPS  = args.n_reps if args.n_reps is not None else (2 if args.quick else 100)
N_PERM  = 80 if args.quick else 120
T_EXCH  = 10
K       = 1                     # one round of noise: Lap(2 C1 / eps) per coordinate
EPS     = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
R2_LINK = 0.1
Q_FDR   = args.q_fdr             # Benjamini-Hochberg target FDR level (paper: q = 0.05)
MU_REF, SIGMA_REF = 0.0, 1.0     # fixed reference values for centring/scaling the phenotype
CLIP_Q  = 0.5                    # C1 = this quantile (the median) of ||v_j||_1 on the pilot simulation
PILOT_SEED, N_PILOT = 7000, (1500 if args.quick else 4000)   # pilot: seeds disjoint from every replicate
RESULTS = os.path.join(os.pardir, "results")
os.makedirs(RESULTS, exist_ok=True)
OUT_JSON = os.path.abspath(args.out_json) if args.out_json else os.path.join(RESULTS, "nyc_region.json")

# ---- NYC networks (INDEPENDENT lumped -> 16 organizations) ----
h = pd.read_csv("../datasets/nyc_hospitals_w_organizations.csv").sort_values("BEDS", ascending=False).reset_index(drop=True)
h["weights"] = h["BEDS"] / h["BEDS"].sum()
org = h.groupby("ORGANIZATION")["BEDS"].sum().reset_index().sort_values("BEDS", ascending=False)
org["weights"] = org["BEDS"] / org["BEDS"].sum()
SPLITS = {"org": org["weights"].values, "hosp": h["weights"].values}

def simulate_independent_regions(seed, n_ind):
    """R independent genomic regions (separate coalescent draws, concatenated column-wise), so
    genotypes at different regions are UNLINKED -- the correct setting for a region/gene-based test.
    Every region draw carries its own N_REF-individual public reference panel. Signal is placed in
    N_CAUSAL_REG designated regions with graded per-region heritabilities linspace(0.03, H2_PER_REG),
    mirroring the effect-size architecture of complex traits (a few larger-effect loci, many weaker
    ones) so that power/FDR are traced across a realistic range of signal strengths."""
    rng = np.random.default_rng(seed)
    causal_list = list(int(x) for x in rng.choice(N_REG, size=N_CAUSAL_REG, replace=False))
    causal_regions = set(causal_list)
    h2_by_region = {r: h2 for r, h2 in zip(causal_list, np.linspace(0.03, H2_PER_REG, N_CAUSAL_REG))}
    blocks, mafs, regions, causal_idx, y, off = [], [], [], [], np.zeros(n_ind), 0
    for r in range(N_REG):
        d = C.simulate_msprime_gwas_data(n_individuals=n_ind, n_snps=SNPS_PER_REG, n_causal=1, h2=0.001,
                                         seed=seed * 100 + r, n_reference=N_REF, min_reference_count=MIN_REF_COUNT)
        Gr = d["G_std"]; a, b = d["std_affine"]; blocks.append(Gr); mafs.append(d["mafs"])
        regions.append(np.arange(off, off + Gr.shape[1]))
        if r in causal_regions:
            chosen = rng.choice(Gr.shape[1], size=min(N_CAUSAL_PER_REG, Gr.shape[1]), replace=False)
            beta = rng.normal(0, np.sqrt(h2_by_region[r] / len(chosen)), len(chosen))
            y = y + (Gr[:, chosen] * a[chosen] + b[chosen]) @ beta   # phenotype on the cohort's own scale
            causal_idx.extend((chosen + off).tolist())
        off += Gr.shape[1]
    y = y + rng.normal(0, np.sqrt(max(1.0 - sum(h2_by_region.values()), 0.1)), n_ind)
    return (np.hstack(blocks), y, np.array(sorted(causal_idx)),
            np.concatenate(mafs), regions, causal_regions)

def region_linked(G_std, regions, causal_idx, causal_region_set):
    """A region is 'causal-linked' if it contains a causal SNP OR has a SNP in LD (R^2>R2_LINK)
    with a causal SNP, so LD spillover is not scored as a false positive (the region analogue of
    the paper's per-SNP R2-collapsing)."""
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

def pilot_clip_constant():
    """C1, fixed before any replicate is seen, from an independent pilot simulation (its own seeds)."""
    G, y, _, mafs, _, _ = simulate_independent_regions(PILOT_SEED, N_PILOT)
    Zw = RS.weighted_genotypes(G, RS.skat_weights(mafs))
    return RS.pilot_clip_constant(Zw, (y - MU_REF) / SIGMA_REF, CLIP_Q)

# ---- topologies ----
topos = [("org_complete",  "org",  "complete", None, {}),
         ("hosp_knn",       "hosp", "knn",      h,    {"k_neighbors": 3}),
         ("org_star",       "org",  "star",     None, {}),
         ("hosp_complete",  "hosp", "complete", h,    {}),
         ("hosp_knn6",      "hosp", "knn",      h,    {"k_neighbors": 6}),
         ("hosp_knn16",     "hosp", "knn",      h,    {"k_neighbors": 16})]
TOPO_NAMES = [t[0] for t in topos]
EPS_KEYS = [str(e) for e in EPS + [np.inf]]
METRICS = ["power", "fdr", "power_center", "fdr_center", "power_center_min"]
REPS_DIR = OUT_JSON[:-len(".json")] + "_reps"
os.makedirs(REPS_DIR, exist_ok=True)

def rep_path(rep):
    return os.path.join(REPS_DIR, "rep_%03d.json" % rep)

def evaluate_split(U_obs, U_perm, starts, As, is_causal, is_linked, C1, rep, q_fdr):
    """All topologies of one center split. U_obs (n x M) and U_perm (B x n x M) are the clipped score
    vectors; for every eps and round, Laplace noise is added to them (the private release), the
    region statistics are formed, and the belief exchange is run over every graph."""
    n_centers, M = U_obs.shape; R = len(starts); B = U_perm.shape[0]
    rng_obs, rng_null = np.random.default_rng(7 * rep + 1), np.random.default_rng(9 * rep + 2)

    def power_fdr(pv):
        sel = bh_reject(pv, q_fdr)
        tp = int((sel & is_causal).sum()); fp = int((sel & ~is_linked).sum())   # LD-aware
        return tp / max(is_causal.sum(), 1), fp / max(sel.sum(), 1)

    out = {name: {} for name in As}
    for eps in EPS + [np.inf]:
        scale = RS.noise_scale(C1, K, eps)
        D = {name: np.zeros((n_centers, R)) for name in As}
        Dnull = {name: np.zeros((B, n_centers, R)) for name in As}
        for _k in range(K):   # K rounds of fresh noise, scale 2 C1 K / eps each: eps-DP in total
            Q_obs = RS.region_statistics(RS.noisy_release(U_obs, scale, rng_obs), starts, scale)
            Q_perm = RS.region_statistics(RS.noisy_release(U_perm, scale, rng_null), starts, scale)
            for name, A in As.items():
                D[name] += RS.log_odds_after_exchange(Q_obs, A, T_EXCH)
                Dnull[name] += RS.log_odds_after_exchange(Q_perm, A, T_EXCH)
        for name in As:
            d, dn = D[name] / K, Dnull[name] / K
            pv = RS.studentized_pvals(d.mean(0), dn.mean(1)); pw, fd = power_fdr(pv)      # consensus
            pw_c, fd_c = np.zeros(n_centers), np.zeros(n_centers)                          # per center
            for i in range(n_centers):
                pw_c[i], fd_c[i] = power_fdr(RS.studentized_pvals(d[i], dn[:, i, :]))
            out[name][str(eps)] = dict(power=pw, fdr=fd, pv=pv.tolist(),
                                       power_center=float(pw_c.mean()), fdr_center=float(fd_c.mean()),
                                       power_center_min=float(pw_c.min()), power_by_center=pw_c.tolist())
    return out

def run_rep(rep, C1):
    """One Monte Carlo replicate. Every random stream is seeded from `rep` alone, so the result does
    not depend on how many replicates run or in what order/process. Writes its checkpoint."""
    G, y, causal_idx, mafs, regions, causal_set = simulate_independent_regions(50 + rep, N_IND)
    is_causal = np.array([ri in causal_set for ri in range(len(regions))])
    is_linked = region_linked(G, regions, causal_idx, causal_set)
    starts = RS.region_starts(regions)
    Zw = RS.weighted_genotypes(G, RS.skat_weights(mafs)); del G
    g1 = RS.contribution_norms(Zw)
    yc = (y - MU_REF) / SIGMA_REF
    per_topo, clip_frac = {}, {}
    for split, w in SPLITS.items():
        # cohort sizes proportional to bed counts (the heterogeneity Figure 3C reports)
        chunks = C.center_index_sets(N_IND, w.shape[0], mode="weighted", seed=rep, weights=w)
        n_i = np.array([len(ix) for ix in chunks])
        Zc = [Zw[ix] for ix in chunks]
        obs = [RS.clipped_score_vector(Zc[i], yc[ix], g1[ix], C1) for i, ix in enumerate(chunks)]
        U_obs = np.stack([u for u, _ in obs]); clip_frac[split] = float(np.mean([f for _, f in obs]))
        prng = np.random.default_rng(1000 + rep)   # the genetic null: permute the phenotype within center
        U_perm = np.stack([np.stack([RS.clipped_score_vector(Zc[i], prng.permutation(yc[ix]), g1[ix], C1)[0]
                                     for i, ix in enumerate(chunks)]) for _ in range(N_PERM)])
        del Zc
        As = {name: C.make_adjacency(n_i.shape[0], topology=topo, add_I=True, hospitals=hosp, seed=rep, **kw)
              for name, s, topo, hosp, kw in topos if s == split}
        per_topo.update(evaluate_split(U_obs, U_perm, starts, As, is_causal, is_linked, C1, rep, Q_FDR))
    out = dict(rep=rep, mechanism=MECHANISM, clip_c1=C1, clip_fraction=clip_frac,
               causal=is_causal.tolist(), linked=is_linked.tolist(), topos=per_topo)
    tmp = rep_path(rep) + ".tmp"
    json.dump(out, open(tmp, "w")); os.replace(tmp, rep_path(rep))   # atomic: no half-written checkpoints
    return rep_path(rep)

def rep_done(rep, C1):
    if not os.path.exists(rep_path(rep)):
        return False
    try:
        d = json.load(open(rep_path(rep)))
        return (d.get("mechanism") == MECHANISM and abs(d["clip_c1"] - C1) < 1e-9 * C1
                and set(d["topos"]) >= set(TOPO_NAMES)
                and all(k in d["topos"][TOPO_NAMES[0]] for k in EPS_KEYS)
                and all(m in d["topos"][TOPO_NAMES[0]][EPS_KEYS[0]] for m in METRICS))
    except Exception:
        return False

def load_rep(rep):
    d = json.load(open(rep_path(rep)))
    assert d["rep"] == rep and d.get("mechanism") == MECHANISM, "stale checkpoint %s" % rep_path(rep)
    return d

if __name__ == "__main__":
    t0 = time.time()
    print("org centers=%d, hospital centers=%d, total beds=%d" % (len(org), len(h), h["BEDS"].sum()), flush=True)
    C1 = pilot_clip_constant()
    print("clip constant C1 = %.4g (%.0f%% quantile of ||v_j||_1 on the pilot simulation, seed %d, %d individuals); "
          "L1 sensitivity 2 C1 = %.4g; Laplace scale at eps=1: %.4g (%.0fs)"
          % (C1, 100 * CLIP_Q, PILOT_SEED, N_PILOT, RS.sensitivity(C1), RS.noise_scale(C1, K, 1.0), time.time() - t0), flush=True)
    todo = [r for r in range(N_REPS) if not rep_done(r, C1)]
    print("%d/%d replicates already checkpointed in %s; running %d" % (N_REPS - len(todo), N_REPS, REPS_DIR, len(todo)), flush=True)
    if args.workers > 1 and todo:
        # max_tasks_per_child=1: each replicate runs in a fresh process, so the ~1 GB it allocates
        # goes back to the OS instead of accumulating in long-lived workers.
        with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as ex:
            futs = {ex.submit(run_rep, rep, C1): rep for rep in todo}
            for n_done, f in enumerate(as_completed(futs), 1):
                f.result()
                print("  rep %d done (%d/%d, %.0fs elapsed)" % (futs[f], n_done, len(todo), time.time() - t0), flush=True)
    else:
        for n_done, rep in enumerate(todo, 1):
            run_rep(rep, C1)
            print("  rep %d done (%d/%d, %.0fs elapsed)" % (rep, n_done, len(todo), time.time() - t0), flush=True)

    reps = [load_rep(r) for r in range(N_REPS)]
    PV = {name: {k: [d["topos"][name][k]["pv"] for d in reps] for k in EPS_KEYS} for name in TOPO_NAMES}
    CAUSAL = [d["causal"] for d in reps]; LINKED = [d["linked"] for d in reps]
    summary = {}
    for name in TOPO_NAMES:
        summary[name] = {}
        for k in EPS_KEYS:
            summary[name][k] = {}
            for m in METRICS:
                v = np.array([d["topos"][name][k][m] for d in reps])
                summary[name][k][m] = float(v.mean()); summary[name][k][m + "_se"] = float(v.std() / np.sqrt(len(v)))
    config = dict(N_IND=N_IND, n_reference=N_REF, min_reference_count=MIN_REF_COUNT, snps_per_region=SNPS_PER_REG, N_REG=N_REG, n_causal_reg=N_CAUSAL_REG,
                  n_reps=N_REPS, n_perm=N_PERM, q_fdr=Q_FDR, eps=EPS, T=T_EXCH, K=K, mechanism=MECHANISM,
                  clip_c1=C1, clip_quantile=CLIP_Q, pilot_seed=PILOT_SEED, n_pilot=N_PILOT,
                  sensitivity=RS.sensitivity(C1), mu_ref=MU_REF, sigma_ref=SIGMA_REF,
                  clip_fraction={s: float(np.mean([d["clip_fraction"][s] for d in reps])) for s in SPLITS})
    json.dump(dict(summary=summary, org_n=len(org), hosp_n=len(h), config=config), open(OUT_JSON, "w"), indent=1)
    # raw p-values (q-independent) so the BH target can be re-selected instantly (reselect_nyc_q.py)
    json.dump(dict(pv=PV, causal=CAUSAL, linked=LINKED, eps=EPS, org_n=len(org), hosp_n=len(h), config=config),
              open(OUT_JSON.replace(".json", "_raw.json"), "w"))
    for name in TOPO_NAMES:
        s1, s10, s100, si = summary[name]["1.0"], summary[name]["10.0"], summary[name]["100.0"], summary[name]["inf"]
        print("%-14s consensus: nonpriv pw=%.2f | eps1 pw=%.2f fdr=%.2f | eps10 pw=%.2f fdr=%.2f | eps100 pw=%.2f fdr=%.2f || per-center: nonpriv pw=%.2f | eps10 pw=%.2f | eps100 pw=%.2f (worst %.2f)" %
              (name, si["power"], s1["power"], s1["fdr"], s10["power"], s10["fdr"], s100["power"], s100["fdr"],
               si["power_center"], s10["power_center"], s100["power_center"], s100["power_center_min"]))
    print("clip fraction: org %.3f, hosp %.3f" % (config["clip_fraction"]["org"], config["clip_fraction"]["hosp"]))
    print("saved", OUT_JSON, "(%d reps, %.0fs)" % (N_REPS, time.time() - t0))
