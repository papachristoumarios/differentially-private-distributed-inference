#!/usr/bin/env bash
# Reproduce the figures of
#   "Differentially Private Distributed Inference for Multicenter Clinical Studies"
#   (anonymous submission, INFORMS Journal on Data Science)
#
# Usage:  ./reproduce.sh [target ...]        (run from any directory; uses the active Python env)
#
#   figures       Rebuild every figure from the shipped data and the cached GWAS results
#                 (results/*.json). Minutes.  = clinical + gwas-figures
#   clinical      Execute clinical_trials.ipynb top to bottom -> Figure 1, Figure 2, the runtime
#                 figure (EC), the cancer-cohort figure (EC) and the appendix survival figures.
#   gwas-figures  Draw Figure 3, Figure EC.3, Figure EC.4 and Figure EC.5 from the cached results. Seconds.
#   gwas-nyc      Rerun the NYC federation study (100 replicates) -> Figure 3, Figure EC.4 and Figure EC.5.
#                 Hours; checkpoints per replicate in results/nyc_region_reps/ and resumes.
#   gwas-sweeps   Rerun the parameter sweeps (12 replicates) -> Figure EC.3. Under an hour.
#   gwas-full     = gwas-nyc + gwas-sweeps (recomputes the cached results from scratch).
#   all           = clinical + gwas-full
#   quick         Reduced-size smoke test of the GWAS pipeline (writes to results/quick/, never
#                 touches the cached results). A few minutes.
#   paper         Copy the figures the manuscript includes into ../log-linear/figures (only when
#                 this checkout sits inside the Overleaf project).
#
# Environment variables:  PYTHON (interpreter, default: python)   WORKERS (parallel replicates
# for gwas-nyc and gwas-sweeps, default 4; each worker needs ~2.5 GB of RAM).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
case $PY in */*) PY=$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY") ;; *) PY=$(command -v "$PY") ;; esac   # absolute: targets cd into dp_gwas/
"$PY" -c "import sys; print('python', sys.version.split()[0], 'at', sys.executable)"
WORKERS=${WORKERS:-4}
mkdir -p figures results
RUNTIMES=$PWD/results/runtimes.txt   # absolute: targets cd into dp_gwas/

say() { printf '\n== %s\n' "$*"; }
timed() {  # timed <label> <command...>
  local label=$1; shift; local t0=$SECONDS
  "$@" || { printf -- '!! FAILED: %s (after %d s)\n' "$label" $((SECONDS - t0)) | tee -a "$RUNTIMES"; return 1; }
  printf -- '-- %s: %d s\n' "$label" $((SECONDS - t0)) | tee -a "$RUNTIMES"
}

t_clinical() {
  say "clinical_trials.ipynb (Figures 1, 2, EC runtime, EC cancer cohort)"
  # Register this interpreter as the notebook's kernel so the notebook runs in the env that has
  # the pinned dependencies, whatever other Jupyter kernels exist on the machine.
  "$PY" -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (dp-distributed-inference)" >/dev/null
  timed "clinical notebook" "$PY" -m jupyter nbconvert --to notebook --execute \
      --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
      --output results/clinical_trials.executed.ipynb clinical_trials.ipynb
}

t_gwas_figures() {
  say "Figure 3 / EC.4 / EC.5 and Figure EC.3 from cached results"
  ( cd dp_gwas && timed "build Fig 3 + EC.4 + EC.5" "$PY" build_nyc_region_figure.py \
               && timed "build Fig EC.3"            "$PY" build_region_gwas_composite_figure.py )
}

t_gwas_nyc()    { say "NYC federation study, 100 replicates (Figure 3, Figure EC.4, Figure EC.5)"
                  ( cd dp_gwas && timed "run Fig 3 + EC.4 + EC.5 (100 reps)" "$PY" run_nyc_region_experiment.py --n_reps 100 --workers "$WORKERS" \
                               && timed "build Fig 3 + EC.4 + EC.5" "$PY" build_nyc_region_figure.py ); }
t_gwas_sweeps() { say "Parameter sweeps, 12 replicates (Figure EC.3)"
                  ( cd dp_gwas && timed "run Fig EC.3 (12 reps)" "$PY" run_region_gwas_composite.py --workers "$WORKERS" \
                               && timed "build Fig EC.3" "$PY" build_region_gwas_composite_figure.py ); }
t_quick() {
  say "quick smoke test (reduced sizes, results/quick/)"
  mkdir -p results/quick figures/quick
  ( cd dp_gwas \
    && timed "quick NYC"       "$PY" run_nyc_region_experiment.py --quick --workers 2 --out_json ../results/quick/nyc_region.json \
    && timed "quick NYC build" "$PY" build_nyc_region_figure.py --json ../results/quick/nyc_region.json --out_dir ../figures/quick \
    && timed "quick sweeps"    "$PY" run_region_gwas_composite.py --quick --workers 2 --out_json ../results/quick/region_composite.json \
    && timed "quick sweeps build" "$PY" build_region_gwas_composite_figure.py --json ../results/quick/region_composite.json --out_dir ../figures/quick )
}
t_paper() {
  local dest=../log-linear/figures
  [ -d "$dest" ] || { echo "no $dest next to this checkout; nothing copied"; return 0; }
  say "copying the manuscript's figures to $dest"
  for f in hiv_km_one_hospital_adj hiv_km_centralized_adj hiv_loghr_adjusted \
           clinical_trials_adjusted_labeled runtime_atsg runtime_tmb_composite tmb_adjusted_labeled \
           gwas gwas_hospitals_1 gwas_hospitals_2 gwas_hospitals_knn; do
    cp -v "figures/$f.pdf" "$dest/"
  done
}

[ $# -gt 0 ] || { sed -n '2,27p' "$0"; exit 0; }
for target in "$@"; do
  case $target in
    figures)      t_clinical; t_gwas_figures ;;
    clinical)     t_clinical ;;
    gwas-figures) t_gwas_figures ;;
    gwas-nyc)     t_gwas_nyc ;;
    gwas-sweeps)  t_gwas_sweeps ;;
    gwas-full)    t_gwas_nyc; t_gwas_sweeps ;;
    all)          t_clinical; t_gwas_nyc; t_gwas_sweeps ;;
    quick)        t_quick ;;
    paper)        t_paper ;;
    -h|--help|help) sed -n '2,27p' "$0" ;;
    *) echo "unknown target: $target (try: ./reproduce.sh help)"; exit 2 ;;
  esac
done
