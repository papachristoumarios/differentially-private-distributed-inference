"""Parameter sweeps of the federated region-SKAT method (Figure EC.3, gwas.pdf): power/FDR as a
function of (A) per-region heritability, (B) number of federating centers, (C) cohort size N, over a
complete network at a fixed privacy budget. Same mechanism as the NYC study (region_skat.py; pure-eps
Laplace release of the clipped score vector, Theorem EC.5): C1 is fixed in advance on an independent
pilot simulation, genotypes are standardised with a public reference panel, the phenotype with fixed
reference values. Genotypes are simulated ONCE per replicate and reused across all sweeps.

Run:  code/.venv_dp/bin/python code/dp_gwas/run_region_gwas_composite.py [--quick] [--workers W]
"""
import os, sys, warnings, json, argparse, time
from concurrent.futures import ProcessPoolExecutor, as_completed
warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
ap.add_argument("--workers", type=int, default=1, help="replicates run in parallel (one BLAS thread each)")
ap.add_argument("--out_json", default=None, help="results path (default code/results/region_composite.json)")
args = ap.parse_args()
if args.workers > 1:
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = "1"

import numpy as np
import dp_gwas_core as C
import region_skat as RS
from stats import bh_reject

N_MAX   = 6000 if args.quick else 25000
N_REF   = 5000
MIN_REF_COUNT = 5
N_REG, SNPS_PER_REG, N_CAUSAL_REG, N_CAUSAL_PER_REG = 30, 50, 6, 12
N_REPS  = 2 if args.quick else 12
N_PERM  = 60 if args.quick else 120
T_EXCH, K = 10, 1
EPS_FIX = 10.0   # privacy budget of the sweeps (the organizational network of Figure 3 is near its ceiling here)
Q_FDR   = 0.05   # Benjamini-Hochberg target FDR (matches the NYC study)
MU_REF, SIGMA_REF = 0.0, 1.0
CLIP_Q  = 0.5
PILOT_SEED, N_PILOT = 7000, (1500 if args.quick else 4000)
H2_GRID = [0.04, 0.08, 0.14, 0.22, 0.35]; NCENT_GRID = [5, 10, 20, 40]   # H2_GRID = top of the graded range
NCOH_GRID = [N for N in [5000, 10000, 17000, 25000] if N <= N_MAX]
H2_FIX = 0.22   # top heritability for the centers/cohort panels
RESULTS = os.path.join(os.pardir, "results")
os.makedirs(RESULTS, exist_ok=True)
OUT = os.path.abspath(args.out_json) if args.out_json else os.path.join(RESULTS, "region_composite.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

def sim_genotypes(seed, n_ind):
    blocks, mafs, regions, affine, off = [], [], [], [], 0
    for r in range(N_REG):
        d = C.simulate_msprime_gwas_data(n_individuals=n_ind, n_snps=SNPS_PER_REG, n_causal=1, h2=0.001,
                                         seed=seed * 100 + r, n_reference=N_REF, min_reference_count=MIN_REF_COUNT)
        blocks.append(d["G_std"]); mafs.append(d["mafs"]); affine.append(np.stack(d["std_affine"]))
        regions.append(np.arange(off, off + d["G_std"].shape[1])); off += d["G_std"].shape[1]
    return np.hstack(blocks), np.concatenate(mafs), regions, np.hstack(affine)

def phenotype(G, regions, h2_max, seed, affine):
    """Six associated regions with GRADED per-region heritability linspace(0.2 h2_max, h2_max); the
    phenotype is generated on the cohort's own standardised scale (affine maps the panel-standardised
    G to it column-wise)."""
    a, b = affine
    rng = np.random.default_rng(seed)
    causal_list = list(int(x) for x in rng.choice(N_REG, N_CAUSAL_REG, replace=False))
    h2_by = {r: v for r, v in zip(causal_list, np.linspace(0.2 * h2_max, h2_max, N_CAUSAL_REG))}
    y = np.zeros(G.shape[0])
    for r in causal_list:
        snps = regions[r]; chosen = rng.choice(snps, min(N_CAUSAL_PER_REG, len(snps)), replace=False)
        y = y + (G[:, chosen] * a[chosen] + b[chosen]) @ rng.normal(0, np.sqrt(h2_by[r] / len(chosen)), len(chosen))
    y = y + rng.normal(0, np.sqrt(max(1 - sum(h2_by.values()), 0.1)), G.shape[0])
    return y, set(causal_list)

def pilot_clip_constant():
    G, mafs, regions, affine = sim_genotypes(PILOT_SEED, N_PILOT)
    y, _ = phenotype(G, regions, H2_FIX, PILOT_SEED, affine)
    return RS.pilot_clip_constant(RS.weighted_genotypes(G, RS.skat_weights(mafs)), (y - MU_REF) / SIGMA_REF, CLIP_Q)

def evaluate(Zw, g1, y, starts, causal_regions, n_centers, eps_list, C1, seed, q):
    """Power/FDR of the consensus statistic over a complete network of n_centers (equal random split),
    for every eps in eps_list, on one phenotype draw."""
    N = Zw.shape[0]; R = len(starts)
    chunks = C.center_index_sets(N, n_centers, mode="random", seed=seed)
    A = C.make_adjacency(n_centers, topology="complete", add_I=True, seed=seed)
    yc = (y - MU_REF) / SIGMA_REF
    U_obs = np.stack([RS.clipped_score_vector(Zw[ix], yc[ix], g1[ix], C1)[0] for ix in chunks])
    prng = np.random.default_rng(1000 + seed)
    U_perm = np.stack([np.stack([RS.clipped_score_vector(Zw[ix], prng.permutation(yc[ix]), g1[ix], C1)[0] for ix in chunks])
                       for _ in range(N_PERM)])
    is_causal = np.array([ri in causal_regions for ri in range(R)])
    out = {}
    for eps in eps_list:
        scale = RS.noise_scale(C1, K, eps)
        rng_obs, rng_null = np.random.default_rng(7 * seed + 1), np.random.default_rng(9 * seed + 2)
        d = np.zeros(R); dn = np.zeros((N_PERM, R))
        for _k in range(K):
            Q_obs = RS.region_statistics(RS.noisy_release(U_obs, scale, rng_obs), starts, scale)
            Q_perm = RS.region_statistics(RS.noisy_release(U_perm, scale, rng_null), starts, scale)
            d += RS.log_odds_after_exchange(Q_obs, A, T_EXCH).mean(0)
            dn += RS.log_odds_after_exchange(Q_perm, A, T_EXCH).mean(1)
        pv = RS.studentized_pvals(d / K, dn / K); sel = bh_reject(pv, q)
        out[eps] = (int((sel & is_causal).sum()) / max(is_causal.sum(), 1), int((sel & ~is_causal).sum()) / max(sel.sum(), 1))
    return out

def run_rep(rep, C1):
    G, mafs, regions, affine = sim_genotypes(200 + rep, N_MAX)
    starts = RS.region_starts(regions)
    # every phenotype draw of this replicate first (they need the unweighted genotypes), then free G
    phen_h2 = {h2: phenotype(G, regions, h2, 50 + rep, affine) for h2 in H2_GRID}
    y_fix, cr_fix = phenotype(G, regions, H2_FIX, 50 + rep, affine)
    sub = {N: np.random.default_rng(rep).choice(N_MAX, N, replace=False) for N in NCOH_GRID}
    phen_N = {N: phenotype(G[idx], regions, H2_FIX, 50 + rep, affine) for N, idx in sub.items()}
    Zw = RS.weighted_genotypes(G, RS.skat_weights(mafs)); del G
    g1 = RS.contribution_norms(Zw)
    res = {"heritability": {}, "centers": {}, "cohort": {}}
    both = [EPS_FIX, np.inf]
    for h2, (y, cr) in phen_h2.items():                  # (A) heritability sweep: complete, n=5
        r = evaluate(Zw, g1, y, starts, cr, 5, both, C1, rep, Q_FDR)
        res["heritability"][(h2, "dp")], res["heritability"][(h2, "nodp")] = r[EPS_FIX], r[np.inf]
    for nc in NCENT_GRID:                                # (B) number of centers at fixed total cohort
        r = evaluate(Zw, g1, y_fix, starts, cr_fix, nc, both, C1, rep, Q_FDR)
        res["centers"][(nc, "dp")], res["centers"][(nc, "nodp")] = r[EPS_FIX], r[np.inf]
    for N, idx in sub.items():                           # (C) cohort size: subsample individuals, n=5
        yN, crN = phen_N[N]
        r = evaluate(Zw[idx], g1[idx], yN, starts, crN, 5, both, C1, rep, Q_FDR)
        res["cohort"][(N, "dp")], res["cohort"][(N, "nodp")] = r[EPS_FIX], r[np.inf]
    return res

if __name__ == "__main__":
    t0 = time.time()
    C1 = pilot_clip_constant()
    print("clip constant C1 = %.4g (pilot seed %d, %d individuals); Laplace scale at eps=%g: %.4g (%.0fs)"
          % (C1, PILOT_SEED, N_PILOT, EPS_FIX, RS.noise_scale(C1, K, EPS_FIX), time.time() - t0), flush=True)
    per_rep = [None] * N_REPS
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as ex:
            futs = {ex.submit(run_rep, rep, C1): rep for rep in range(N_REPS)}
            for f in as_completed(futs):
                per_rep[futs[f]] = f.result(); print("rep %d done (%.0fs)" % (futs[f], time.time() - t0), flush=True)
    else:
        for rep in range(N_REPS):
            per_rep[rep] = run_rep(rep, C1); print("rep %d done (%.0fs)" % (rep, time.time() - t0), flush=True)

    def agg(block):
        out = {}
        for key in per_rep[0][block]:
            v = np.array([r[block][key] for r in per_rep])
            out["%s|%s" % key] = dict(power=float(v[:, 0].mean()), power_se=float(v[:, 0].std() / np.sqrt(len(v))),
                                      fdr=float(v[:, 1].mean()), fdr_se=float(v[:, 1].std() / np.sqrt(len(v))))
        return out
    json.dump(dict(heritability=agg("heritability"), centers=agg("centers"), cohort=agg("cohort"),
                   grids=dict(h2=H2_GRID, ncent=NCENT_GRID, ncoh=NCOH_GRID, q_fdr=Q_FDR, eps=EPS_FIX, n_reps=N_REPS,
                              N_MAX=N_MAX, n_reference=N_REF, n_perm=N_PERM, T=T_EXCH, K=K, mechanism="score-vector-laplace-v4", min_reference_count=MIN_REF_COUNT,
                              clip_c1=C1, clip_quantile=CLIP_Q, pilot_seed=PILOT_SEED, n_pilot=N_PILOT,
                              mu_ref=MU_REF, sigma_ref=SIGMA_REF)), open(OUT, "w"), indent=1)
    print("saved", OUT, "(%.0fs)" % (time.time() - t0))
    d = agg("heritability")
    for h2 in H2_GRID:
        print("h2=%.2f dp power=%.2f fdr=%.2f | nodp power=%.2f" % (h2, d["%s|dp" % h2]["power"], d["%s|dp" % h2]["fdr"], d["%s|nodp" % h2]["power"]))
    d = agg("centers")
    for nc in NCENT_GRID:
        print("n=%d dp power=%.2f | nodp power=%.2f" % (nc, d["%s|dp" % nc]["power"], d["%s|nodp" % nc]["power"]))
    d = agg("cohort")
    for N in NCOH_GRID:
        print("N=%d dp power=%.2f fdr=%.2f | nodp power=%.2f" % (N, d["%s|dp" % N]["power"], d["%s|dp" % N]["fdr"], d["%s|nodp" % N]["power"]))
