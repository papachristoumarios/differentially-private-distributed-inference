import sys, os, json, warnings; warnings.filterwarnings("ignore")
os.chdir("/Users/marios/ASU Dropbox/Marios Papachristou/Apps/Overleaf/Differentially Private Distributed Inference - IJDS Submission (Temp)/code")
sys.path.insert(0, os.getcwd())
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd, networkx as nx
from lifelines import CoxPHFitter
import heterogeneous_federation as hf
nb = json.load(open("clinical_trials.ipynb")); ns = {}
exec("".join(nb["cells"][1]["source"]), ns)
plt, sns, palette = ns["plt"], ns["sns"], ns["palette"]
plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9})

ADJ = ["age", "cd40", "karnof", "wtkg", "preanti", "race", "gender"]
raw = pd.read_csv("datasets/atcg_study175/AIDS_ClinicalTrial_GroupStudy175.csv").query("trt==0|trt==3").copy()
raw["T"] = (raw["trt"] == 3).astype(float); raw = raw.rename(columns={"label": "event"})
df = hf.standardize_covariates(raw, ADJ)
df["age_years"] = raw["age"].to_numpy()   # keep raw age for the (a) diagnostic readability
num_hospitals = 5
G = nx.complete_graph(num_hospitals)
bed_sizes = hf.sample_bed_sizes(num_hospitals, seed=1)
HOMO = dict(hospital_sizes=None, stratify_by=None, heterogeneity=0.0)
HET = dict(hospital_sizes=bed_sizes, stratify_by="age", heterogeneity=1.0)

def adj_coef(part, strat):
    return CoxPHFitter(penalizer=0.1).fit(
        part[["time", "event", "T"] + ADJ + (["Hospital"] if strat else [])], "time", "event",
        formula=" + ".join(["T"] + ADJ), strata=(["Hospital"] if strat else None)).params_["T"]

# ---------- (a) partition diagnostic (model-independent), no titles ----------
part_het = hf.assign_hospitals(df, num_hospitals, arm_col="T", time_col="time", event_col="event", seed=1, **HET)
summ = hf.partition_summary(part_het, ["age_years"], time_col="time", event_col="event")
fig, ax = plt.subplots(1, 2, figsize=(6, 3))
ax[0].bar(summ["Hospital"], summ["n"], color=palette[0])
ax[0].set_xlabel("Center"); ax[0].set_ylabel("Patients ($n_i$)"); ax[0].grid(False)
ax[1].bar(summ["Hospital"], summ["mean_age_years"], color=palette[2])
ax[1].set_xlabel("Center"); ax[1].set_ylabel("Mean age (years)"); ax[1].grid(False)
sns.despine(); fig.tight_layout(); fig.savefig("figures/heterogeneous_partition.pdf", bbox_inches="tight")
print("saved heterogeneous_partition.pdf (no titles)")

# ---------- (b) privacy-utility (adjusted), no titles, tighter CIs ----------
# Variance has two sources: the partition and the privatization noise. We draw n_part partitions
# (Cox fits done once each) and n_noise noise draws per partition, reusing the cached statistics.
eps_grid = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
n_part, n_noise = 15, 40
cached = {}
for lbl, kw in [("Homogeneous (i.i.d.)", HOMO), ("Heterogeneous", HET)]:
    reps = []
    for p in range(n_part):
        ps = hf.assign_hospitals(df, num_hospitals, arm_col="T", time_col="time", event_col="event", seed=p, **kw)
        reps.append((ps, hf._adjusted_center_llrs(ps, "T", ADJ, "time", "event")))
    cached[lbl] = reps
pu = {}
for lbl, reps in cached.items():
    for m in ["tvd_gm", "tvd_am", "tvd_count"]:
        pu[(lbl, m)] = {"mean": [], "ci": []}
    for eps in eps_grid:
        acc = {m: [] for m in ["tvd_gm", "tvd_am", "tvd_count"]}
        for pi, (ps, ld) in enumerate(reps):
            for j in range(n_noise):
                r = hf.adjusted_belief_exchange(ps, G, "T", ADJ, "time", "event", eps, 0.0,
                                                seed=1000 * pi + j, llr_delta=ld)
                for m in acc: acc[m].append(r[m])
        for m in acc:
            a = np.array(acc[m]); pu[(lbl, m)]["mean"].append(a.mean())
            pu[(lbl, m)]["ci"].append(1.96 * a.std(ddof=1) / np.sqrt(len(a)))
fig, ax = plt.subplots(1, 3, figsize=(9, 3), sharex=True)
sty = {"Homogeneous (i.i.d.)": dict(color=palette[3], marker="o", dodge=0.94, fill=palette[3]),
       "Heterogeneous": dict(color=palette[0], marker="s", dodge=1.06, fill="none")}
for a, m in [(ax[0], "tvd_gm"), (ax[1], "tvd_am"), (ax[2], "tvd_count")]:
    for lbl, s in sty.items():
        a.errorbar(np.array(eps_grid) * s["dodge"], pu[(lbl, m)]["mean"], yerr=pu[(lbl, m)]["ci"],
                   marker=s["marker"], markerfacecolor=s["fill"], markersize=6, capsize=3, lw=2,
                   label=lbl, color=s["color"])
    a.set_xscale("log"); a.set_xlabel("Privacy budget $\\varepsilon$"); a.grid(False)
ax[0].set_ylabel("TVD vs non-private"); ax[0].legend(fontsize=8)
sns.despine(); fig.tight_layout(); fig.savefig("figures/heterogeneous_privacy_utility.pdf", bbox_inches="tight")
print("saved heterogeneous_privacy_utility.pdf (no titles, %d reps/point)" % (n_part * n_noise))

# ---------- (c) site-frailty (adjusted), no title ----------
sig_grid = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]; n_reps = 15
rows = []
for sig in sig_grid:
    nv, st = [], []
    for r in range(n_reps):
        ps = hf.assign_hospitals(df, num_hospitals, arm_col="T", time_col="time", event_col="event",
                                 site_frailty_sd=sig, seed=2000 + r, **HET)
        nv.append(adj_coef(ps, False)); st.append(adj_coef(ps, True))
    nv, st = np.array(nv), np.array(st)
    rows.append(dict(sigma=sig, nm=nv.mean(), nc=1.96 * nv.std() / np.sqrt(n_reps),
                     sm=st.mean(), sc=1.96 * st.std() / np.sqrt(n_reps)))
fr = pd.DataFrame(rows)
fig, axf = plt.subplots(1, 1, figsize=(3.6, 3))
axf.errorbar(fr.sigma, fr.nm, yerr=fr.nc, marker="o", capsize=3, lw=2, color=palette[4], label="Naive pooled Cox")
axf.errorbar(fr.sigma, fr.sm, yerr=fr.sc, marker="s", capsize=3, lw=2, color=palette[2], label="Stratified (our method)")
axf.set_xlabel("Site baseline-hazard heterogeneity $\\sigma$"); axf.set_ylabel("Adjusted ddI log-HR")
axf.legend(fontsize=8); axf.grid(False)
sns.despine(); fig.tight_layout(); fig.savefig("figures/heterogeneous_site_frailty.pdf", bbox_inches="tight")
print("saved heterogeneous_site_frailty.pdf (no title); naive %.3f->%.3f, strat flat %.3f" % (fr.nm.iloc[0], fr.nm.iloc[-1], fr.sm.mean()))

# ---------- (d) belief-frailty (adjusted), no titles ----------
n_mc = 15
traj = {}
for lbl, sig in {"$\\sigma=0$": 0.0, "$\\sigma=2$": 2.0}.items():
    reps = []
    for s in range(n_mc):
        ps = hf.assign_hospitals(df, num_hospitals, arm_col="T", time_col="time", event_col="event",
                                 site_frailty_sd=sig, seed=5 + s, **HET)
        reps.append(hf.adjusted_belief_exchange(ps, G, "T", ADJ, "time", "event", 1.0, 0.0, seed=100 + s)["count_traj"])
    reps = np.array(reps); traj[lbl] = (reps.mean(0), reps.std(0))
conv = []
for sig in sig_grid:
    dp = []
    for s in range(n_mc):
        ps = hf.assign_hospitals(df, num_hospitals, arm_col="T", time_col="time", event_col="event",
                                 site_frailty_sd=sig, seed=5 + s, **HET)
        dp.append(hf.adjusted_belief_exchange(ps, G, "T", ADJ, "time", "event", 1.0, 0.0, seed=100 + s)["count"].mean())
    dp = np.array(dp); conv.append((sig, dp.mean(), 1.96 * dp.std() / np.sqrt(n_mc)))
cv = pd.DataFrame(conv, columns=["sigma", "m", "c"])
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3))
for (lbl, (m, sd)), color, ls in zip(traj.items(), [palette[2], palette[0]], ["-", "--"]):
    t = np.arange(1, len(m) + 1); ax[0].plot(t, m, ls, color=color, lw=2.2, label=lbl)
    ax[0].fill_between(t, m - sd, m + sd, color=color, alpha=0.10)
ax[0].axhline(0.5, color="gray", ls=":", lw=1)
ax[0].set_xlabel("Belief-exchange iteration $t$"); ax[0].set_ylabel("Adjusted DP belief")
ax[0].legend(fontsize=8, title="site baselines", title_fontsize=8); ax[0].grid(False)
ax[1].axhline(0.5, color="gray", ls=":", lw=1)
ax[1].errorbar(cv.sigma, cv.m, yerr=cv.c, fmt="D-", color=palette[0], lw=2, capsize=3, label="Distributed DP (adjusted)")
ax[1].set_xlabel("Site baseline heterogeneity $\\sigma$"); ax[1].set_ylabel("Adjusted DP belief")
ax[1].legend(fontsize=8); ax[1].grid(False)
sns.despine(); fig.tight_layout(); fig.savefig("figures/heterogeneous_belief_frailty.pdf", bbox_inches="tight")
print("saved heterogeneous_belief_frailty.pdf (no titles)")

# ---------- (e) NEW: statistical power vs epsilon, homogeneous vs heterogeneous ----------
pw_grid = [0.1, 0.3, 1.0, 3.0, 10.0, 20.0, 30.0, 50.0, 100.0]
fig, axp = plt.subplots(1, 1, figsize=(3.6, 3.6))
for lbl, kw, col, mk in [("Homogeneous (i.i.d.)", HOMO, palette[3], "o"),
                         ("Heterogeneous", HET, palette[0], "s")]:
    ps = hf.assign_hospitals(df, num_hospitals, arm_col="T", time_col="time", event_col="event", seed=0, **kw)
    pw = hf.adjusted_power_curve(ps, "T", ADJ, "time", "event", pw_grid + [1e6],
                                 alpha=0.05, n_perm=200, n_noise=800, seed=0)
    npv = float(pw["power"].iloc[-1]); pw = pw.iloc[:-1]
    axp.errorbar(pw.epsilon, pw.power, yerr=pw.ci95, marker=mk, capsize=3, lw=2, color=col, label=lbl)
    print(f"  power [{lbl}] non-private={npv}:", dict(zip(pw.epsilon, pw.power.round(3))))
axp.axhline(1.0, color="gray", ls="--", lw=1, label="non-private")
axp.set_xscale("log"); axp.set_xlabel("Privacy budget $\\varepsilon$"); axp.set_ylabel("Power")
axp.set_ylim(-0.04, 1.06); axp.legend(fontsize=8); axp.grid(False)
axp.set_box_aspect(1)   # force a square plotting area
sns.despine(); fig.tight_layout(); fig.savefig("figures/heterogeneous_power.pdf", bbox_inches="tight")
print("saved heterogeneous_power.pdf")
