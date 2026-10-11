"""Region-level analogue of the gwas.pdf simulation composite: power/FDR of the federated
region-SKAT method (pure-eps Laplace + noise-aware null) as a function of (A) per-region
heritability, (B) number of federating centers, (C) cohort size N. Independent genomic
regions; genotypes are simulated ONCE per replicate and reused across all sweeps.

Run:  code/.venv_dp/bin/python code/dp_gwas/run_region_gwas_composite.py [--quick]
"""
import os, sys, warnings, json, argparse
warnings.filterwarnings("ignore")
# Experiment drivers run from inside dp_gwas/ -- ../figures and ../datasets
# are relative to it (see CLAUDE.md).
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
import numpy as np
import dp_gwas_core as C
import region_skat as RS
from stats import bh_reject

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
ap.add_argument("--out_json", default=None, help="results path (default code/results/region_composite.json)")
args = ap.parse_args()
N_MAX   = 6000 if args.quick else 25000
N_REG, SNPS_PER_REG, N_CAUSAL_REG, N_CAUSAL_PER_REG = 30, 50, 6, 12
N_REPS  = 2 if args.quick else 12
N_PERM  = 60 if args.quick else 120
T_EXCH, K = 10, 2
EPS_FIX = 1.0
Q_FDR   = 0.05   # Benjamini-Hochberg target FDR (matches the main NYC study)
H2_FLOOR = 0.03  # weakest associated region; the rest are graded up to h2_max
RESULTS = os.path.join(os.pardir, "results")      # code/results/, alongside figures/
os.makedirs(RESULTS, exist_ok=True)
OUT = os.path.abspath(args.out_json) if args.out_json else os.path.join(RESULTS, "region_composite.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

def sim_genotypes(seed):
    blocks, mafs, regions, off = [], [], [], 0
    for r in range(N_REG):
        d = C.simulate_msprime_gwas_data(n_individuals=N_MAX, n_snps=SNPS_PER_REG, n_causal=1, h2=0.001, seed=seed*100+r)
        blocks.append(d["G_std"]); mafs.append(d["mafs"]); regions.append(np.arange(off, off+d["G_std"].shape[1])); off += d["G_std"].shape[1]
    return np.hstack(blocks), np.concatenate(mafs), regions


def phenotype(G, regions, h2_max, seed):
    """Six associated regions with GRADED per-region heritability linspace(H2_FLOOR, h2_max);
    detection is incremental so power and FDR are informative (matches the NYC study)."""
    rng = np.random.default_rng(seed)
    causal_list = list(int(x) for x in rng.choice(N_REG, N_CAUSAL_REG, replace=False))
    causal_regions = set(causal_list)
    h2_by = {r: v for r, v in zip(causal_list, np.linspace(0.2*h2_max, h2_max, N_CAUSAL_REG))}  # proportional floor
    y = np.zeros(G.shape[0]); causal_idx = []
    for r in causal_list:
        snps = regions[r]; chosen = rng.choice(snps, min(N_CAUSAL_PER_REG, len(snps)), replace=False)
        y = y + G[:, chosen] @ rng.normal(0, np.sqrt(h2_by[r]/len(chosen)), len(chosen)); causal_idx += chosen.tolist()
    y = y + rng.normal(0, np.sqrt(max(1-sum(h2_by.values()), 0.1)), G.shape[0])
    return y, np.array(sorted(causal_idx)), causal_regions

def evaluate(G, mafs, y, regions, causal_regions, n_centers, eps, seed, q):
    data = dict(G_std=G, y=y, beta=None, causal_idx=np.array([]), mafs=mafs)
    centers = C.split_data_across_centers(data, n_centers, mode="random", seed=seed)
    R = len(regions); A = C.make_adjacency(n_centers, topology="complete", add_I=True, seed=seed)
    Z_pc, yc_pc, s2_pc, qn_pc = [], [], [], []
    for c in centers:
        w = RS.skat_weights(c["mafs"]); Z = RS._weighted_blocks(c["G_std"], regions, w)
        yc = c["y"]-c["y"].mean(); s2 = max(float(yc.var()),1e-12)
        Z_pc.append(Z); yc_pc.append(yc); s2_pc.append(s2); qn_pc.append(RS._region_contributions(Z, yc, s2))
    C1 = max(float(np.quantile(np.concatenate([np.abs(q).sum(1) for q in qn_pc]),0.95)),1e-300)
    ns = 0.0 if not np.isfinite(eps) else 2*C1*K*2/eps
    def clipQ(qn):
        o = np.zeros((n_centers,R))
        for i in range(n_centers): f,_=RS._clip_factor(qn[i],C1); o[i]=(f[:,None]*qn[i]).sum(0)
        return o
    def belief(Qc, rng):
        gm=np.zeros((R,2))
        for _k in range(K):
            noisy=Qc+(rng.laplace(0,ns,(n_centers,R)) if ns>0 else 0.0)
            bt=np.stack([C.log_belief_init(noisy[i]) for i in range(n_centers)],0)
            for _t in range(T_EXCH): bt=C._log_linear_update_tensor(bt,A)
            gm+=bt.mean(0)
        return (gm/K)[:,1]-(gm/K)[:,0]
    Qobs=clipQ(qn_pc); prng=np.random.default_rng(1000+seed)
    null=np.concatenate([belief(clipQ([RS._region_contributions(Z_pc[i],prng.permutation(yc_pc[i]),s2_pc[i]) for i in range(n_centers)]), np.random.default_rng(9*seed+b)) for b in range(N_PERM)])
    null.sort(); agg=belief(Qobs, np.random.default_rng(7*seed+1))
    pv=(null.size-np.searchsorted(null,agg,side="left")+1.0)/(null.size+1.0); sel=bh_reject(pv,q)
    is_causal=np.array([ri in causal_regions for ri in range(R)])
    return (int((sel&is_causal).sum())/max(is_causal.sum(),1), int((sel&~is_causal).sum())/max(sel.sum(),1))

H2_GRID=[0.04,0.08,0.14,0.22,0.35]; NCENT_GRID=[5,10,20,40]   # H2_GRID = top of the graded range
NCOH_GRID=[N for N in [5000,10000,17000,25000] if N<=N_MAX]
H2_FIX=0.22   # top heritability for the centers/cohort panels
res={"heritability":{}, "centers":{}, "cohort":{}}
for rep in range(N_REPS):
    G, mafs, regions = sim_genotypes(200+rep)
    # (A) heritability sweep (top of the graded range): complete, n=5, eps=1
    for h2 in H2_GRID:
        y, ci, cr = phenotype(G, regions, h2, 50+rep)
        for tag, eps in [("dp",EPS_FIX),("nodp",np.inf)]:
            p,f=evaluate(G,mafs,y,regions,cr,5,eps,rep,Q_FDR)
            res["heritability"].setdefault((h2,tag),[]).append((p,f))
    # (B) centers sweep: fixed graded signal, eps=1
    y,ci,cr=phenotype(G,regions,H2_FIX,50+rep)
    for nc in NCENT_GRID:
        for tag,eps in [("dp",EPS_FIX),("nodp",np.inf)]:
            p,f=evaluate(G,mafs,y,regions,cr,nc,eps,rep,Q_FDR); res["centers"].setdefault((nc,tag),[]).append((p,f))
    # (C) cohort sweep: subsample individuals, complete n=5, eps=1
    for N in NCOH_GRID:
        idx=np.random.default_rng(rep).choice(N_MAX,N,replace=False)
        yN,ciN,crN=phenotype(G[idx],regions,H2_FIX,50+rep)
        for tag,eps in [("dp",EPS_FIX),("nodp",np.inf)]:
            p,f=evaluate(G[idx],mafs,yN,regions,crN,5,eps,rep,Q_FDR); res["cohort"].setdefault((N,tag),[]).append((p,f))
    print("rep %d done"%rep)

def agg(d):
    out={}
    for key,vals in d.items():
        v=np.array(vals); out["%s|%s"%key]=dict(power=float(v[:,0].mean()),power_se=float(v[:,0].std()/np.sqrt(len(v))),
                                                 fdr=float(v[:,1].mean()),fdr_se=float(v[:,1].std()/np.sqrt(len(v))))
    return out
json.dump(dict(heritability=agg(res["heritability"]),centers=agg(res["centers"]),cohort=agg(res["cohort"]),
               grids=dict(h2=H2_GRID,ncent=NCENT_GRID,ncoh=NCOH_GRID,q_fdr=Q_FDR,eps=EPS_FIX)), open(OUT,"w"), indent=1)
print("saved",OUT)
for h2 in H2_GRID:
    d=agg(res["heritability"]); print("h2=%.2f dp power=%.2f fdr=%.2f | nodp power=%.2f"%(h2, d["%s|dp"%(h2,)]["power"], d["%s|dp"%(h2,)]["fdr"], d["%s|nodp"%(h2,)]["power"]))
