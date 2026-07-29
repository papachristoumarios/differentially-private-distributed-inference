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

# ---- prepare the Samstein et al. (2019) TMB cohort ----
def load_tmb_adjusted():
    d = pd.read_excel("datasets/41588_2018_312_MOESM3_ESM.xlsx", header=1)
    d = d.rename(columns={"SURVIVAL_MONTHS": "time", "SURVIVAL_EVENT": "event"})
    d = d[d["time"] > 0].copy()
    d["TMB_high"] = (d["TMB"] >= d["TMB"].quantile(0.80)).astype(float)   # top quintile
    age_map = {"<30": 25.0, "31-50": 40.0, "50-60": 55.0, "61-70": 65.0, ">71": 78.0}
    d["age"] = d["Age_decade"].map(age_map)
    d["male"] = (d["GENDER"] == "M").astype(float)
    for lvl in ["PD-1/PDL-1", "Combo"]:                      # ref = CTLA4
        d["drug_" + lvl.split("/")[0].replace("-", "")] = (d["Drug_class"] == lvl).astype(float)
    for lvl in ["IMPACT410", "IMPACT468"]:                   # ref = IMPACT341
        d["panel_" + lvl[-3:]] = (d["Gene.Panel"] == lvl).astype(float)
    top4 = d["Cancer.Type"].value_counts().index[:4]
    for i, lvl in enumerate(top4):                            # ref = all other cancers
        d["ca%d" % i] = (d["Cancer.Type"] == lvl).astype(float)
    ADJ = ["age", "male", "drug_PD1", "drug_Combo", "panel_410", "panel_468", "ca0", "ca1", "ca2", "ca3"]
    d = hf.standardize_covariates(d, ["age"])
    return d[["time", "event", "TMB_high", "TMB"] + ADJ].dropna().reset_index(drop=True), ADJ, list(top4)

df, ADJ, top4 = load_tmb_adjusted()
print("TMB cohort: n=%d, events=%d, TMB-high n=%d" % (len(df), df.event.sum(), df.TMB_high.sum()))

num_hospitals, EXP = 5, "TMB_high"
G = nx.complete_graph(num_hospitals)
part = hf.assign_hospitals(df, num_hospitals, arm_col=EXP, time_col="time", event_col="event", seed=0)

# ---- centralized: unadjusted vs adjusted TMB-high effect ----
res = {}
for lbl, cols in [("unadjusted", [EXP]), ("adjusted", [EXP] + ADJ)]:
    c = CoxPHFitter(penalizer=0.1).fit(df[["time", "event"] + cols], "time", "event", formula=" + ".join(cols))
    s = c.summary.loc[EXP]
    res[lbl] = (s["coef"], s["coef lower 95%"], s["coef upper 95%"], s["p"])
    print("centralized %-10s TMB-high log-HR = %+.3f [%.3f, %.3f], P=%.1e" % (lbl, *res[lbl]))
one = CoxPHFitter(penalizer=0.1).fit(part[part.Hospital == 1][["time", "event", EXP] + ADJ], "time", "event",
                                     formula=" + ".join([EXP] + ADJ)).summary.loc[EXP]
res["one hospital"] = (one["coef"], one["coef lower 95%"], one["coef upper 95%"], one["p"])
print("one hospital adjusted TMB-high log-HR = %+.3f [%.3f, %.3f]" % res["one hospital"][:3])

plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                     "xtick.labelsize": 11, "ytick.labelsize": 11})
fig, ax = plt.subplots(1, 4, figsize=(12.6, 3.2))

# (A) Kaplan-Meier survival curves
for name, val, col in [("TMB low (bottom 80%)", 0.0, palette[3]), ("TMB high (top 20%)", 1.0, palette[0])]:
    g = df[df[EXP] == val]
    KaplanMeierFitter().fit(g["time"], g["event"], label=name).plot(ax=ax[0], ci_show=False, color=col, linewidth=2)
ax[0].set_xlabel("Time (months)"); ax[0].set_ylabel("Overall survival"); ax[0].set_xlim(0, 60)
ax[0].grid(False); ax[0].legend(fontsize=8)

# (B) adjusted TMB-high log hazard ratio: centralized vs one hospital
for i, k in enumerate(["adjusted", "one hospital"]):
    coef, lo, hi, _ = res[k]
    ax[1].errorbar(coef, i, xerr=[[coef - lo], [hi - coef]], fmt="s", capsize=4, color=palette[2], markersize=7)
ax[1].axvline(0, color="black", lw=0.8)
ax[1].set_yticks([0, 1]); ax[1].set_yticklabels(["Centralized", "One hospital"]); ax[1].set_ylim(-0.6, 1.6)
ax[1].set_xlabel("log hazard ratio (95% CI)"); ax[1].grid(False)

# (C) privacy-utility: GM/AM/two-threshold + Rizk et al. (2023).
# The per-center LLRs depend on neither epsilon nor the noise, so fit once and reuse -> tight CIs.
eps_grid = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
n_reps, n_reps_rizk = 500, 150
llr_delta = hf._adjusted_center_llrs(part, EXP, ADJ, "time", "event")
rec = {m: {"m": [], "c": []} for m in ["tvd_gm", "tvd_am", "tvd_count"]}
for eps in eps_grid:
    acc = {m: [] for m in rec}
    for s in range(n_reps):
        r = hf.adjusted_belief_exchange(part, G, EXP, ADJ, "time", "event", eps, 0.0, seed=s, llr_delta=llr_delta)
        for m in rec: acc[m].append(r[m])
    for m in rec:
        a = np.array(acc[m]); rec[m]["m"].append(a.mean()); rec[m]["c"].append(1.96 * a.std(ddof=1) / np.sqrt(n_reps))
for (m, lbl, col, mk) in [("tvd_gm", "Geometric Mean", palette[0], "o"), ("tvd_am", "Arithmetic Mean", palette[2], "s"),
                          ("tvd_count", "Two-Threshold", palette[4], "D")]:
    ax[2].errorbar(eps_grid, rec[m]["m"], yerr=rec[m]["c"], marker=mk, capsize=3, lw=2, color=col, label=lbl)
ourT = len(hf.adjusted_belief_exchange(part, G, EXP, ADJ, "time", "event", 1.0, 0.0, seed=0, llr_delta=llr_delta)["count_traj"])
rizk_ref = hf.rizk_adjusted_baseline(part, G, EXP, ADJ, "time", "event", 1e9, np.zeros(num_hospitals),
                                     num_iterations=ourT, lr=0.01, seed=0)["belief"]
rz_m, rz_c = [], []
for eps in eps_grid:
    a = np.array([hf.rizk_adjusted_baseline(part, G, EXP, ADJ, "time", "event", eps, rizk_ref,
                                            num_iterations=ourT, lr=0.01, seed=s)["tvd"] for s in range(n_reps_rizk)])
    rz_m.append(a.mean()); rz_c.append(1.96 * a.std(ddof=1) / np.sqrt(n_reps_rizk))
ax[2].errorbar(eps_grid, rz_m, yerr=rz_c, marker="^", ls="--", capsize=3, lw=2, color=palette[5], label="Rizk et al. (2023)")
ax[2].set_xscale("log"); ax[2].set_xlabel("Privacy budget $\\varepsilon$"); ax[2].set_ylabel("TVD vs non-private")
ax[2].legend(fontsize=8, loc="lower left"); ax[2].grid(False)
print("Rizk TVD:", np.round(rz_m, 3))

# (D) statistical power vs epsilon (permutation-calibrated threshold; size alpha by construction)
pw_grid = [0.1, 0.3, 1.0, 3.0, 10.0, 20.0, 30.0, 50.0, 100.0]
pw = hf.adjusted_power_curve(part, EXP, ADJ, "time", "event", pw_grid + [1e6],
                             alpha=0.05, n_perm=200, n_noise=800, seed=0)
nonpriv = float(pw["power"].iloc[-1]); pw = pw.iloc[:-1]
ax[3].axhline(nonpriv, color="gray", ls="--", lw=1, label="non-private")
ax[3].errorbar(pw.epsilon, pw.power, yerr=pw.ci95, marker="o", capsize=3, lw=2, color=palette[0])
ax[3].set_xscale("log"); ax[3].set_xlabel("Privacy budget $\\varepsilon$"); ax[3].set_ylabel("Power")
ax[3].set_ylim(-0.04, 1.06); ax[3].legend(fontsize=8, loc="center left"); ax[3].grid(False)
print("power:", dict(zip(pw.epsilon, pw.power.round(3))), "| non-private:", nonpriv)

sns.despine(); fig.tight_layout()
fig.savefig("figures/tmb_adjusted.pdf", bbox_inches="tight")
print("saved figures/tmb_adjusted.pdf")
