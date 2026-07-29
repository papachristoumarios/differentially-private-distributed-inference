"""Re-select the NYC region-SKAT results at any Benjamini-Hochberg target q WITHOUT rerunning
the (expensive) belief exchange: p-values are cached in nyc_region_raw.json and only the BH
threshold depends on q. Usage:  code/.venv_dp/bin/python code/dp_gwas/reselect_nyc_q.py 0.05
Then rebuild the figure with build_nyc_region_figure.py."""
import sys, json
import numpy as np

BASE = "/private/tmp/claude-501/-Users-marios-ASU-Dropbox-Marios-Papachristou-Apps-Overleaf-Differentially-Private-Distributed-Inference---IJDS-Submission--Temp-/b04e2929-f4bf-444f-b021-23121baa2e36/scratchpad/"
RAW = BASE + "nyc_region_raw.json"
OUT = BASE + "nyc_region.json"
q = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05

S = json.load(open(RAW))
PV, CAUSAL, LINKED, EPS = S["pv"], S["causal"], S["linked"], S["eps"]
NR = len(CAUSAL)

def bh_reject(pv, q):
    pv = np.asarray(pv); m = len(pv); ps = np.sort(pv)
    ok = np.where(ps <= (np.arange(1, m + 1) / m) * q)[0]
    return (pv <= ps[ok.max()]) if ok.size else np.zeros(m, bool)

def pf(pv, ic, il, q):
    sel = bh_reject(pv, q); ic = np.asarray(ic, bool); il = np.asarray(il, bool)
    return (int((sel & ic).sum()) / max(int(ic.sum()), 1), int((sel & ~il).sum()) / max(int(sel.sum()), 1))

summary = {}
for name in PV:
    summary[name] = {}
    for e in EPS + [float("inf")]:
        k = str(e)
        vals = [pf(PV[name][k][r], CAUSAL[r], LINKED[r], q) for r in range(NR)]
        pw = [v[0] for v in vals]; fd = [v[1] for v in vals]
        summary[name][k] = dict(power=float(np.mean(pw)), power_se=float(np.std(pw) / np.sqrt(NR)),
                                fdr=float(np.mean(fd)), fdr_se=float(np.std(fd) / np.sqrt(NR)))
cfg = dict(S["config"]); cfg["q_fdr"] = q; cfg["eps"] = EPS
json.dump(dict(summary=summary, org_n=S["org_n"], hosp_n=S["hosp_n"], config=cfg), open(OUT, "w"), indent=1)
print("re-selected at q=%.3f -> %s" % (q, OUT))
for name in ["org_complete", "hosp_knn"]:
    d = summary[name]
    print("  %-13s eps1 pw=%.2f fdr=%.3f | eps10 pw=%.2f fdr=%.3f" %
          (name, d["1.0"]["power"], d["1.0"]["fdr"], d["10.0"]["power"], d["10.0"]["fdr"]))
