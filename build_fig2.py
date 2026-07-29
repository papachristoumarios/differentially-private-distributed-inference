import sys, os, json, warnings; warnings.filterwarnings("ignore")
os.chdir("/Users/marios/ASU Dropbox/Marios Papachristou/Apps/Overleaf/Differentially Private Distributed Inference - IJDS Submission (Temp)/code")
sys.path.insert(0, os.getcwd())
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd, networkx as nx
from lifelines import CoxPHFitter, KaplanMeierFitter
import heterogeneous_federation as hf
nb = json.load(open("clinical_trials.ipynb")); ns = {}
exec("".join(nb["cells"][1]["source"]), ns)
plt, sns, palette = ns["plt"], ns["sns"], ns["palette"]

ADJ = ["age", "cd40", "karnof", "wtkg", "preanti", "race", "gender"]
raw = pd.read_csv("datasets/atcg_study175/AIDS_ClinicalTrial_GroupStudy175.csv").query("trt==0|trt==3").copy()
raw["T"] = (raw["trt"] == 3).astype(float)
raw = raw.rename(columns={"label": "event"})
df = hf.standardize_covariates(raw, ADJ)
part = hf.assign_hospitals(df, 5, arm_col="T", time_col="time", event_col="event", seed=0)
G = nx.complete_graph(5)

plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                     "xtick.labelsize": 11, "ytick.labelsize": 11})
fig, ax = plt.subplots(1, 4, figsize=(12.6, 3.2))

# (A) Kaplan-Meier survival curves, centralized
for name, val, col in [("ZDV (control)", 0, palette[3]), ("ddI", 3, palette[0])]:
    g = raw[raw["trt"] == val]
    KaplanMeierFitter().fit(g["time"], g["event"], label=name).plot(ax=ax[0], ci_show=False, color=col, linewidth=2)
ax[0].set_xlabel("Time (days)"); ax[0].set_ylabel("Overall survival"); ax[0].grid(False); ax[0].legend(fontsize=8)

# (B) Adjusted ddI log hazard ratio: centralized vs one hospital, 95% CI
rows = []
for label, d in [("Centralized", df), ("One hospital", part[part["Hospital"] == 1])]:
    c = CoxPHFitter(penalizer=0.05).fit(d[["time", "event", "T"] + ADJ], "time", "event", formula=" + ".join(["T"] + ADJ))
    s = c.summary.loc["T"]
    rows.append((label, s["coef"], s["coef lower 95%"], s["coef upper 95%"]))
for i, (label, coef, lo, hi) in enumerate(rows):
    ax[1].errorbar(coef, i, xerr=[[coef - lo], [hi - coef]], fmt="s", capsize=4, color=palette[2], markersize=7)
ax[1].axvline(0, color="black", lw=0.8)
ax[1].set_yticks(range(len(rows))); ax[1].set_yticklabels([r[0] for r in rows]); ax[1].set_ylim(-0.6, 1.6)
ax[1].set_xlabel("log hazard ratio (95% CI)"); ax[1].grid(False)

# (C) Privacy-utility: adjusted TVD vs epsilon for GM/AM/two-threshold
eps_grid = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
n_reps = 500
# The per-center LLRs depend on neither epsilon nor the noise, so fit them once and reuse
# them across the whole sweep; this is what makes a large n_reps (tight CIs) affordable.
llr_delta = hf._adjusted_center_llrs(part, "T", ADJ, "time", "event")
rec = {m: {"m": [], "c": []} for m in ["tvd_gm", "tvd_am", "tvd_count"]}
for eps in eps_grid:
    acc = {m: [] for m in rec}
    for s in range(n_reps):
        r = hf.adjusted_belief_exchange(part, G, "T", ADJ, "time", "event", eps, 0.0, seed=s, llr_delta=llr_delta)
        for m in rec: acc[m].append(r[m])
    for m in rec:
        a = np.array(acc[m]); rec[m]["m"].append(a.mean()); rec[m]["c"].append(1.96 * a.std(ddof=1) / np.sqrt(n_reps))
for (m, lbl, col, mk) in [("tvd_gm", "Geometric Mean", palette[0], "o"), ("tvd_am", "Arithmetic Mean", palette[2], "s"), ("tvd_count", "Two-Threshold", palette[4], "D")]:
    ax[2].errorbar(eps_grid, rec[m]["m"], yerr=rec[m]["c"], marker=mk, capsize=3, lw=2, color=col, label=lbl)

# Rizk et al. (2023) first-order baseline: horizon matched to our belief exchange, learning
# rate tuned in the baseline's favour; each method is compared to its own non-private output.
ourT = len(hf.adjusted_belief_exchange(part, G, "T", ADJ, "time", "event", 1.0, 0.0, seed=0, llr_delta=llr_delta)["count_traj"])
rizk_ref = hf.rizk_adjusted_baseline(part, G, "T", ADJ, "time", "event", 1e9, np.zeros(5),
                                     num_iterations=ourT, lr=0.01, seed=0)["belief"]
rz_m, rz_c = [], []
for eps in eps_grid:
    a = np.array([hf.rizk_adjusted_baseline(part, G, "T", ADJ, "time", "event", eps, rizk_ref,
                                            num_iterations=ourT, lr=0.01, seed=s)["tvd"] for s in range(n_reps)])
    rz_m.append(a.mean()); rz_c.append(1.96 * a.std(ddof=1) / np.sqrt(n_reps))
ax[2].errorbar(eps_grid, rz_m, yerr=rz_c, marker="^", ls="--", capsize=3, lw=2, color=palette[5], label="Rizk et al. (2023)")
print("Rizk TVD across eps:", np.round(rz_m, 3))
ax[2].set_xscale("log")
ax[2].set_xlabel("Privacy budget $\\varepsilon$"); ax[2].set_ylabel("TVD vs non-private"); ax[2].legend(fontsize=8); ax[2].grid(False)

# (D) statistical power of the DP distributed adjusted test vs epsilon.
# Threshold calibrated by permuting the exposure within each center -> size = alpha by construction.
pw_grid = [0.1, 0.3, 1.0, 3.0, 10.0, 20.0, 30.0, 50.0, 100.0]
pw = hf.adjusted_power_curve(part, "T", ADJ, "time", "event", pw_grid + [1e6],
                             alpha=0.05, n_perm=300, n_noise=1000, seed=0)
nonpriv = float(pw["power"].iloc[-1]); pw = pw.iloc[:-1]
ax[3].axhline(nonpriv, color="gray", ls="--", lw=1, label="non-private")
ax[3].errorbar(pw.epsilon, pw.power, yerr=pw.ci95, marker="o", capsize=3, lw=2, color=palette[0])
ax[3].set_xscale("log"); ax[3].set_xlabel("Privacy budget $\\varepsilon$"); ax[3].set_ylabel("Power")
ax[3].set_ylim(-0.04, 1.06)
ax[3].legend(fontsize=8, loc="center left"); ax[3].grid(False)
print("power curve:", dict(zip(pw.epsilon, pw.power.round(3))), "| non-private:", nonpriv)

sns.despine(); fig.tight_layout()
fig.savefig("figures/clinical_trials_adjusted.pdf", bbox_inches="tight")
print("centralized adjusted ddI log-HR = %.3f [%.3f, %.3f]" % (rows[0][1], rows[0][2], rows[0][3]))
print("saved figures/clinical_trials_adjusted.pdf")
