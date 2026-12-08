# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research code for **differentially private, distributed (federated) GWAS** and distributed survival analysis. There is no application or test suite — everything runs as experiment drivers that produce PDF figures for a paper.

- `dpsl/` — the shared survival / clinical-trials library (see below). **The inference lives here, not in the notebook.**
- `dp_gwas/` — the federated GWAS simulation package (msprime-based).
- `clinical_trials.ipynb` — notebook reproducing the survival / clinical-trials figures; it imports `dpsl` rather than defining the method.
- `heterogeneous_federation.py` — realistic non-i.i.d. federation for the survival study (see below).
- `plot_nyc.py` — one-off helper that renders NYC borough boundaries (requires `geopandas`, not in `requirements.txt`; fetches data over the network).

### `dpsl/` — shared survival library

| module | contents |
| --- | --- |
| `dpsl/cox.py` | `get_score_function_cox`, `get_log_likelihood_cox` — Cox partial-likelihood score and log-likelihood |
| `dpsl/network.py` | `build_network` — networkx graph → doubly-stochastic Metropolis-Hastings weight matrix `A` |
| `dpsl/plotting.py` | `PALETTE` / `apply_style` (the paper's seaborn palette), `plot_beliefs_graph`, `plot_beliefs_barplot` |
| `dpsl/survival.py` | `tvd`, `distributed_survival_analysis` (methods `MLE` / `OL` / `Rizk-*`), `likelihood_ratio_test` |

This was cell 8 of `clinical_trials.ipynb` until it was extracted verbatim. Consequences worth knowing:

- `heterogeneous_federation.monte_carlo` no longer takes a `survival_fn` argument — it imports `distributed_survival_analysis` directly. Callers pass `(df, num_hospitals, epsilon, ...)`.
- Driver scripts get the palette with `from dpsl import PALETTE, apply_style`; they no longer `exec` a notebook cell to obtain `plt`/`sns`/`palette`.
- `netgraph` is imported inside `plot_beliefs_graph` (that one figure needs it), so `dpsl` imports fine without it.
- **Anything that changes the numbers must be a deliberate decision.** The extraction was verified AST-identical and bit-identical on both the array-alternative and composite paths; hold later edits to the same standard.

Scripts derive their paths from `__file__` — do not reintroduce absolute paths, they break when the Overleaf project is moved or renamed.

## Setup & running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U pip && pip install -r requirements.txt   # pinned; includes nbconvert for the notebook
```

**`reproduce.sh` is the entry point** (`./reproduce.sh help`): `figures` rebuilds every paper figure
from the shipped data and the cached `results/*.json` in minutes; `gwas-nyc` / `gwas-sweeps`
rerun the GWAS experiments (hours); `quick` is a reduced-size smoke test that writes to
`results/quick/`; `paper` copies the manuscript's figures into `../log-linear/figures`. Every step's
wall-clock time is appended to `results/runtimes.txt`. `PYTHON=` selects the interpreter (the
isolated `.venv_dp/` is what Claude uses here), `WORKERS=` the parallel replicates.

All drivers write to `code/figures/` and `code/results/` (never directly into the Overleaf
project). Run the GWAS drivers **from inside `dp_gwas/`** (paths are relative to it); the NYC
driver checkpoints each replicate in `results/nyc_region_reps/` and resumes. `results/` is
shipped in git (it is the cached data behind the GWAS figures); `results/quick/` and the
executed notebook copy are ignored. `msprime` needs a C toolchain; on failure use conda-forge's
`msprime`. There is no lint/test/build step; "running" means executing a target and inspecting
the emitted figures.

## Architecture

Two files carry the whole GWAS pipeline:

- **`dp_gwas/dp_gwas_core.py`** — the algorithm library (no experiment logic). Pipeline: `simulate_msprime_gwas_data` generates haplotypes/genotypes with a causal locus → `split_data_across_centers` shards subjects across federated centers → each center computes local **score statistics** (`compute_score_stats`, precompute via `score_stats_precompute`) which become log-likelihood ratios. The distributed inference is a **log-linear opinion pooling** iteration: beliefs are stored in log space (states = {null, causal} per SNP), updated by `log_linear_update*` which left-multiplies by a doubly-stochastic communication matrix `A` and renormalizes with `logsumexp`. Privacy is added by `laplace_noise_log_belief` (Laplace mechanism, scale `= sensitivity · K · n_states / epsilon`; sensitivity from `sensitivity_score_stat`). `run_dp_gwas_mle` is the top-level driver returning a `DPGWASResult`; `centralized_gwas`, `single_center_gwas`, and `run_rizk_baseline` are comparison baselines.
- **`dp_gwas/run_experiment_msprime.py`** — experiment definitions only. Each `expN_*` function runs one figure's worth of Monte Carlo reps and calls `run_dp_gwas_mle`/baselines from the core, then plots. `run_experiments` dispatches by the `--experiments` flag; `regular` = `exp1`–`exp12` (simulated), `nyc` = `exp13` (real hospital federation). When adding an experiment, define `expN_*` and register it in `run_experiments`.

**Communication topologies** (`make_adjacency`): `complete`, `ring`, `star`, `scale-free`, `small-world`, `random` (all made doubly-stochastic via Metropolis-Hastings / Sinkhorn), plus geographic `knn`/`county`/`organization` (via `build_geographic_adjacency`, needs a `hospitals` kwarg with coordinates). Convergence horizon `T` defaults to a bound derived from the spectral gap of `A`.

`dp_gwas/stats.py` holds `bh_reject` (Benjamini-Hochberg), shared by the region drivers.

**The paper's GWAS figures use `dp_gwas/region_skat.py`, not the per-SNP path above.** It implements
the release of Theorem EC.5 exactly: each center clips every individual's weighted score contribution
in L1 to a constant `C1` fixed in advance (pilot simulation, `pilot_clip_constant`), adds
Laplace(2 C1 K/eps) to the M-dimensional score vector, and the region statistics
(`region_statistics`, debiased), the belief exchange (`log_odds_after_exchange`) and the permutation
null are post-processing. Genotypes are standardized with a public reference panel
(`simulate_msprime_gwas_data(n_reference=...)`) and phenotypes with fixed reference values, so a
contribution depends on one individual only. Until 2026-12 the drivers clipped the per-individual
terms of the quadratic form and noised the region statistic with a data-dependent `C1`; that release
was NOT eps-DP (a single individual could move it by several times the calibrated sensitivity). Do
not reintroduce noise at the statistic level or a data-calibrated clip.

**Center sizing (`split_data_across_centers`).** `mode="random"` (equal-size shards) and `mode="stratified"` (sorted by phenotype, contiguous blocks) ignore `weights`; `mode="weighted"` sizes center *i* proportionally to `weights[i]` by largest-remainder apportionment. The NYC study needs `weighted` — the paper states cohorts are proportional to bed counts — so passing `weights=` with any other mode now raises instead of silently no-opping. Add new size heterogeneity here, not in a driver-local helper.

**Intermediate results.** The `run_*` drivers write JSON to `code/results/` (gitignored) and the `build_*_figure.py` scripts read it back from there; `reselect_nyc_q.py` re-thresholds the cached p-values. All of these derive the path from `__file__` — never hardcode an absolute one.

## Heterogeneous federation experiment (survival study)

`heterogeneous_federation.py` replaces the default homogeneous `df.index % num_hospitals`
split with a realistic non-i.i.d. partition and a Monte-Carlo evaluation. For the
partition/frailty experiments it does **not** re-implement the inference — it imports
`dpsl.distributed_survival_analysis` and drives it with two kwargs that function supports:
`use_existing_partition=True` (respect an externally supplied `Hospital` column) and
`seed=...` (was a hard-coded `np.random.seed(0)`; now varies the DP noise per rep).

- `sample_bed_sizes` — unequal center sizes from real hospital bed counts (`nyc_hospitals_w_organizations.csv`, same table the GWAS uses).
- `assign_hospitals` — size-weighted, covariate-shifted assignment (`stratify_by`, `heterogeneity` in 0..1), done within each treatment arm so no center goes single-arm; optional per-site baseline frailty (`site_frailty_sd`) and per-site censoring windows.
- `stratified_centralized_cox` — the correct benchmark under per-site baselines (naive pooled vs `strata=['Hospital']`).
- `monte_carlo` — repeats over partitions + noise and returns mean/95%-CI for `tvd_gm/tvd_am/tvd_count/type_1_gm/type_2_am`.

**Multivariate-adjusted inference is now the MAIN §4.1 analysis** (treatment effect *adjusting for* age/CD4/Karnofsky/weight/prior-ART/race/sex); the treatment-only regime moved to appendix EC.10.2. Implemented here since the base function can't do it:
- `adjusted_belief_exchange` — per-center **composite** adjusted treatment-effect LRT (full vs reduced Cox) → the full belief exchange (GM/AM/two-threshold + TVD). Drives the combined `figures/clinical_trials_adjusted.pdf` (main-text Figure 2) and the adjusted Figure-3 heterogeneity panels.
- `adjusted_treatment_llr` / `adjusted_distributed_survival` — the *signed* plug-in LLR used for the confounding demo (`figures/adjusted_confounding.pdf`); `generate_confounded_cox` is its semi-synthetic generator (unadjusted federated conclusion flips as confounding grows, adjusted holds).

**Sensitivity of the composite path (`adjusted_belief_exchange` / `adjusted_power_curve`) is bounded by a FIXED-C STATISTIC CLIP**, NOT by the parameter bound and NOT by a data-dependent per-patient influence quantile. Each center releases `Lambda_i^clip = sign(Lambda_i)*min(|Lambda_i|, C)` with `C = CLIP_C` a module constant chosen a priori (currently `2.0`), giving a deterministic worst-case sensitivity `Delta = 2*C` and Laplace scale `2C*K*|Theta|/eps` (the code's `scale = 2.0*num_runs*num_hypotheses*delta/eps` with `delta = C` yields exactly this). This is DELIBERATE: it is rigorous (no data-dependent calibration) but ~5x noisier than a per-patient-influence clip, so the clinical test reaches non-private power only near **eps≈30–50**. Do NOT "restore" a per-patient-influence calibration thinking the weaker utility is a regression — it is the accepted price of a worst-case guarantee (user decision, 2026-07-25). The `_cox_pll_loo_influence` helper that implemented it has been deleted. Covariate adjustment is still free (the clip caps `Lambda_i^clip` however it is computed). The confounding demo (`adjusted_distributed_survival`, signed plug-in LLR) keeps its own a-priori `Delta = 2*|theta_alt|` treatment-term bound and is unaffected. The last notebook cells regenerate the adjusted paper figures (they run last, superseding the treatment-only cells above).

The heterogeneity notebook cells drive this and emit `figures/heterogeneous_{partition,privacy_utility,site_frailty}.pdf`.
Key finding baked into the framing: run to consensus, log-linear pooling recovers the
partition-invariant *sum* of per-center log-likelihood ratios, so size/case-mix heterogeneity
does not degrade the estimate (privacy-utility curves coincide); the heterogeneity that *does*
matter is per-site baseline hazards, where naive pooling is biased but the method — being
implicitly center-stratified — is not. The fixed clip sensitivity `Delta = 2*C` is a constant,
so heterogeneous center sizes do not change the DP calibration.

## Data

`datasets/` holds real inputs (NYC hospitals CSV, US hospital locations/edges, MSKCC TMB study, IHAC meta). Only the four inputs the paper uses are tracked (see `datasets/README.md`); `datasets.zip`, `IHAC_meta/` and `us_hospital_*.csv` are ignored and must not ship. Figures land in `figures/` at the repo root.
