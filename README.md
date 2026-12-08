# dp-distributed-inference

Code and data for **"Differentially Private Distributed Inference for Multicenter Clinical
Studies"** (anonymous submission to the *INFORMS Journal on Data Science*).

The repository reproduces every figure of the paper:

- the multicenter survival analysis on the ACTG Study 175 trial (Section 4.1, Figure 1,
  Figure 2) and its appendix companions (runtime comparison, advanced-cancer cohort), from
  `clinical_trials.ipynb` and the `dpsl/` library;
- the differentially private genetic association study on the New York City hospital
  federation (Section 4.2, Figure 3) and its appendix companions (parameter sweeps, Figure EC.3;
  topology robustness, Figure EC.4; neighborhood-size sweep, Figure EC.5), from the `dp_gwas/`
  package.

## Setup

Python 3.11 (tested with 3.11.4). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt  # pinned to the versions the figures were produced with
```

`msprime` needs a C toolchain; if `pip install` fails, install build essentials (e.g. `gcc`) or
use a conda environment with `msprime` from conda-forge. Everything runs on CPU.

The first run of the notebook needs internet access: it downloads one input file, Supplementary
Table 3 of Samstein et al. (2019), from the publisher and verifies its checksum (see
`datasets/README.md`). All other data are in `datasets/`.

## Reproducing the figures

`reproduce.sh` runs each step from the active environment and appends the wall-clock time of
every step to `results/runtimes.txt`:

```bash
./reproduce.sh figures       # every figure from the shipped data + cached GWAS results (minutes)
./reproduce.sh quick         # reduced-size smoke test of the GWAS pipeline (a few minutes)
./reproduce.sh gwas-full     # recompute the GWAS results from scratch (hours, see below)
./reproduce.sh all           # clinical + gwas-full
./reproduce.sh help          # all targets
```

Outputs land in `figures/`. `./reproduce.sh paper` copies the figures the manuscript includes into
`../log-linear/figures` when the checkout sits inside the Overleaf project.

| Paper figure | Produced by | Output | Target |
|---|---|---|---|
| Figure 1 (motivating ACTG example) | `clinical_trials.ipynb`, "Figure 1" cell | `figures/hiv_km_one_hospital_adj.pdf`, `hiv_km_centralized_adj.pdf`, `hiv_loghr_adjusted.pdf` | `clinical` |
| Figure 2 (ACTG adjusted analysis A-D, heterogeneity E-G) | `clinical_trials.ipynb`, "Adjusted figures" cells + "Assemble" cell | `figures/clinical_trials_adjusted_labeled.pdf` | `clinical` |
| Figure EC runtime comparison | `clinical_trials.ipynb`, "Runtime plots" cell | `figures/runtime_atsg.pdf`, `runtime_tmb_composite.pdf` | `clinical` |
| Figure EC cancer cohort (Samstein et al. 2019) | `clinical_trials.ipynb`, "TMB cohort" cell + "Assemble" cell | `figures/tmb_adjusted_labeled.pdf` | `clinical` |
| Figure 3, Figure EC.4 and Figure EC.5 (NYC federation, 100 replicates) | `dp_gwas/run_nyc_region_experiment.py` then `build_nyc_region_figure.py` | `figures/gwas_hospitals_1.pdf`, `gwas_hospitals_2.pdf`, `gwas_hospitals_knn.pdf` | `gwas-nyc` (rerun) / `gwas-figures` (cached) |
| Figure EC.3 (parameter sweeps, 12 replicates) | `dp_gwas/run_region_gwas_composite.py` then `build_region_gwas_composite_figure.py` | `figures/gwas.pdf` | `gwas-sweeps` (rerun) / `gwas-figures` (cached) |

**Cached results.** `results/nyc_region.json` (+ `nyc_region_raw.json` and the per-replicate
checkpoints in `results/nyc_region_reps/`) and `results/region_composite.json` are the exact
outputs behind the paper's GWAS figures, so `gwas-figures` redraws them in seconds. The `gwas-*`
rerun targets recompute them; the NYC study checkpoints every replicate and resumes if
interrupted (delete `results/nyc_region_reps/` to start over). `WORKERS=n` sets the number of
parallel replicates (default 4, about 2.5 GB of RAM each).

**Seeds.** All random streams are seeded from the replicate index, so results are reproducible up
to floating-point differences across BLAS builds and `msprime` versions.

**Privacy mechanism.** Both GWAS drivers release, at every center, the clipped weighted score vector
with Laplace noise (Theorem EC.5 of the paper; `dp_gwas/region_skat.py` documents the mechanism).
The clipping constant `C1` is fixed before any replicate is simulated, on an independent pilot
simulation with its own seeds, and is stored in `results/*.json`; genotypes are standardized with
a public reference panel and phenotypes with fixed reference values, so that each individual's
contribution depends on that individual only.

## Layout

| Path | Contents |
|---|---|
| `clinical_trials.ipynb` | Survival-analysis experiments (Section 4.1 and Appendix EC); executes top to bottom. |
| `dpsl/` | Shared survival library: Cox score/log-likelihood (`cox.py`), Metropolis-Hastings weights (`network.py`), the private belief exchange and tests (`survival.py`), plotting (`plotting.py`), and the multi-panel figure assembly (`compose.py`). |
| `heterogeneous_federation.py` | Non-i.i.d. partitions, covariate-adjusted belief exchange, and Monte Carlo evaluation used by the notebook (Figure 2 E-G, confounding demo). |
| `dp_gwas/dp_gwas_core.py` | GWAS algorithm library: `msprime` simulation, center splitting, log-linear belief exchange, Laplace mechanism, baselines. |
| `dp_gwas/region_skat.py`, `dp_gwas/stats.py` | Region-level SKAT statistic with the pure-eps Laplace release; Benjamini-Hochberg. |
| `dp_gwas/run_*.py`, `dp_gwas/build_*.py` | Experiment drivers (write `results/*.json`) and figure builders (read them). `reselect_nyc_q.py` re-thresholds cached p-values at another FDR target. |
| `dp_gwas/run_experiment_msprime.py` | Earlier per-SNP pipeline kept for reference; not used by any figure in the paper. |
| `build_fig2.py`, `build_tmb_adjusted.py`, `regen_het_adjusted.py` | Script versions of the notebook's figure cells (the notebook is the reference). |
| `datasets/` | Input data with sources and licenses in `datasets/README.md`. |
| `figures/`, `results/` | Outputs and cached results. |

## Citing

Please cite the paper and the repository. Repository and data DOIs are assigned by the INFORMS
Publication Office; see the reproducibility report accompanying the article.

## Use of generative AI

Parts of this repository were developed with the assistance of Anthropic's Claude
(Claude Fable 5.1 and Claude Opus 5.5, via Claude Code). The assistant was used to
refactor the experiment code into the `dpsl/` library, to restructure and parallelize
the experiment drivers in `dp_gwas/` (checkpointing, cached results, and the reported
number of replicates), to write the figure-assembly code and `reproduce.sh`, to pin
the software environment, and to draft the documentation and the reproducibility
report.

The methods, the privacy mechanisms and their sensitivity calibrations, the
experimental design, and the interpretation of the results are the authors'. The
authors reviewed all AI-assisted code and text, verified that the experiments
reproduce the figures in the paper (see `reproduce.sh` and the cached results in
`results/`), and take full responsibility for the contents of this repository.

## License

MIT (see `LICENSE`). The datasets are third-party data under their own licenses (`datasets/README.md`).
