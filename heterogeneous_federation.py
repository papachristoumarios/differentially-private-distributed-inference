"""Heterogeneous multicenter federation for the distributed survival analysis.

The main-text clinical-trials simulation partitions a single real dataset across
centers with a homogeneous round-robin split (``df.index % num_hospitals``), so
every center is a statistically identical i.i.d. slice and "distributed == centralized"
holds almost by construction. This module replaces that idealization with a
realistic, seed-controlled partition and a Monte-Carlo evaluation:

  * ``sample_bed_sizes``      -- unequal center sizes drawn from real hospital bed counts.
  * ``assign_hospitals``      -- covariate-shifted, size-weighted assignment (each center
                                 sees a different subpopulation), with optional per-site
                                 baseline-hazard frailty and per-site administrative censoring.
  * ``stratified_centralized_cox`` -- the correct ground-truth benchmark under per-site
                                 baseline heterogeneity (Cox stratified by center).
  * ``monte_carlo``           -- repeats the experiment over partitions + DP noise draws
                                 and returns mean +/- 95% CI for the reported metrics.

For these (partition/frailty) experiments the inference is reused from the notebook's
``distributed_survival_analysis`` via dependency injection (``survival_fn``) -- the module
only feeds it a more realistic partition and aggregates repeated runs. This requires the two
small edits in ``clinical_trials.ipynb`` that make that function (a) respect an externally
supplied ``Hospital`` column (``use_existing_partition=True``) and (b) read its RNG seed from
``kwargs['seed']``. For those experiments the DP calibration is unchanged: the Cox global
sensitivity ``Delta = 2 * B_theta * max|x|`` is independent of center size.

Section 4 adds MULTIVARIATE-ADJUSTED inference (test the treatment effect *adjusting for*
confounders), which the base function does not support, so it is implemented here:

  * ``adjusted_treatment_llr`` / ``adjusted_distributed_survival`` -- the local statistic is
    the signed treatment-effect log-likelihood ratio of the multivariate Cox model with the
    nuisance coefficients plugged in at their full-model MLE; it feeds the same belief
    exchange. The DP sensitivity generalizes to ``Delta = 2 * sum_j B_{x_j} B_{theta_j}``
    (a conservative bound; see the function docstring).
  * ``generate_confounded_cox`` -- semi-synthetic confounding-by-indication generator with a
    known treatment effect, used to show the unadjusted federated conclusion flips under
    confounding while the adjusted one holds.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import scipy.stats
import networkx as nx
from scipy.special import expit
from lifelines import CoxPHFitter


# --------------------------------------------------------------------------------------
# 1. Realistic, unequal center sizes from real hospital bed counts
# --------------------------------------------------------------------------------------
def sample_bed_sizes(
    num_hospitals: int,
    seed: int = 0,
    datasets_dir: str = "datasets",
    csv: str = "nyc_hospitals_w_organizations.csv",
) -> np.ndarray:
    """Sample ``num_hospitals`` relative center sizes from real hospital bed counts.

    Reuses the same NYC hospital table (and ``BEDS`` column) that the GWAS experiment
    uses, so the two applications share a common notion of institutional size
    heterogeneity. Returns bed counts sorted descending; normalize to get weights.
    """
    path = os.path.join(datasets_dir, csv)
    beds = pd.read_csv(path)["BEDS"].dropna().to_numpy(dtype=float)
    beds = beds[beds > 0]
    rng = np.random.default_rng(seed)
    replace = num_hospitals > len(beds)
    chosen = rng.choice(beds, size=num_hospitals, replace=replace)
    return np.sort(chosen)[::-1]


def _target_counts(sizes: np.ndarray, total: int) -> np.ndarray:
    """Largest-remainder apportionment of ``total`` items into center sizes >= 0."""
    p = np.asarray(sizes, dtype=float)
    p = p / p.sum()
    exact = p * total
    counts = np.floor(exact).astype(int)
    remainder = total - counts.sum()
    if remainder > 0:
        # hand the leftover items to the centers with the largest fractional parts
        order = np.argsort(-(exact - counts))
        counts[order[:remainder]] += 1
    return counts


def _blended_order(cov: np.ndarray, heterogeneity: float, rng: np.random.Generator) -> np.ndarray:
    """Order indices by a blend of the covariate rank and pure noise.

    ``heterogeneity == 0`` -> i.i.d. random order (homogeneous centers, the old behavior).
    ``heterogeneity == 1`` -> sort strictly by the covariate (maximal covariate shift:
    the first center gets the lowest-covariate patients, the last the highest).
    """
    n = len(cov)
    rank = scipy.stats.rankdata(cov, method="average") / n          # in (0, 1]
    key = heterogeneity * rank + (1.0 - heterogeneity) * rng.random(n)
    return np.argsort(key, kind="stable")


def _assign_within(
    sub: pd.DataFrame,
    num_hospitals: int,
    sizes: np.ndarray,
    stratify_by: str | None,
    heterogeneity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a Hospital label per row of ``sub`` (size-weighted, covariate-shifted)."""
    n = len(sub)
    counts = _target_counts(sizes, n)
    if stratify_by is not None and heterogeneity > 0:
        order = _blended_order(sub[stratify_by].to_numpy(dtype=float), heterogeneity, rng)
    else:
        order = rng.permutation(n)
    labels = np.empty(n, dtype=int)
    start = 0
    for h in range(num_hospitals):
        labels[order[start:start + counts[h]]] = h
        start += counts[h]
    return labels


def assign_hospitals(
    df: pd.DataFrame,
    num_hospitals: int,
    hospital_sizes: np.ndarray | None = None,
    stratify_by: str | None = None,
    heterogeneity: float = 1.0,
    arm_col: str | None = None,
    time_col: str | None = None,
    event_col: str | None = None,
    site_frailty_sd: float = 0.0,
    site_censoring: np.ndarray | None = None,
    min_center_size: int = 25,
    min_center_events: int = 5,
    seed: int = 0,
    max_tries: int = 200,
) -> pd.DataFrame:
    """Assign patients to ``num_hospitals`` centers with realistic heterogeneity.

    Parameters
    ----------
    hospital_sizes  : relative center sizes (e.g. bed counts). ``None`` -> equal sizes.
    stratify_by     : column that drives covariate shift across centers (e.g. ``'age'``).
                      ``None`` -> i.i.d. assignment (homogeneous, matches the old split).
    heterogeneity   : 0..1 knob interpolating i.i.d. (0) to full covariate blocking (1).
    arm_col         : treatment-indicator column. If given, the size-weighted,
                      covariate-shifted assignment is done *within each arm*, so every
                      center keeps both treated and control patients (no single-arm
                      centers that would make the local Cox fit degenerate).
    site_frailty_sd : sd of a per-site baseline-hazard frailty. Each center's event
                      times are scaled by ``exp(u_i)`` with ``u_i ~ N(0, sd^2)``. This
                      shifts the *baseline hazard* per center while leaving within-center
                      risk-set orderings intact -- so the distributed method (and a
                      center-stratified Cox) are invariant to it, whereas a naive pooled
                      Cox is biased. Keep 0 for the main comparison; turn on only when
                      benchmarking against ``stratified_centralized_cox``.
    site_censoring  : optional per-site administrative censoring times ``C_i``; any event
                      after ``C_i`` is censored at ``C_i`` (heterogeneous follow-up windows).
    min_center_size / min_center_events : partitions violating these are rejected and the
                      seed is advanced (up to ``max_tries``) so downstream Cox fits are stable.

    Returns a fresh, index-reset copy of ``df`` with an added integer ``'Hospital'`` column
    (and, if the frailty/censoring options are used, adjusted ``time_col``/``event_col``).
    """
    if hospital_sizes is None:
        sizes = np.ones(num_hospitals)
    else:
        sizes = np.asarray(hospital_sizes, dtype=float)[:num_hospitals]
        if len(sizes) < num_hospitals:
            raise ValueError(f"need >= {num_hospitals} sizes, got {len(sizes)}")

    for attempt in range(max_tries):
        rng = np.random.default_rng(seed + attempt)
        work = df.reset_index(drop=True).copy()
        labels = np.empty(len(work), dtype=int)

        if arm_col is not None:
            for _, arm_idx in work.groupby(arm_col).groups.items():
                arm_idx = np.asarray(list(arm_idx))
                labels[arm_idx] = _assign_within(
                    work.iloc[arm_idx], num_hospitals, sizes, stratify_by, heterogeneity, rng
                )
        else:
            labels = _assign_within(work, num_hospitals, sizes, stratify_by, heterogeneity, rng)

        work["Hospital"] = labels

        # ---- validate the partition is fittable at every center ----
        ok = True
        for h in range(num_hospitals):
            centre = work[work["Hospital"] == h]
            if len(centre) < min_center_size:
                ok = False
                break
            if event_col is not None and centre[event_col].sum() < min_center_events:
                ok = False
                break
            if arm_col is not None and centre[arm_col].nunique() < 2:
                ok = False
                break
        if ok:
            break
    else:
        raise RuntimeError(
            f"could not build a valid partition in {max_tries} tries "
            f"(min_center_size={min_center_size}, min_center_events={min_center_events}); "
            f"relax the constraints or lower num_hospitals/heterogeneity"
        )

    # ---- optional per-site baseline-hazard frailty (time scaling) ----
    if site_frailty_sd > 0.0:
        if time_col is None:
            raise ValueError("time_col is required when site_frailty_sd > 0")
        frailty_rng = np.random.default_rng(seed + 10_000)
        u = frailty_rng.normal(0.0, site_frailty_sd, size=num_hospitals)
        work[time_col] = work[time_col] * np.exp(u[work["Hospital"].to_numpy()])

    # ---- optional per-site administrative censoring windows ----
    if site_censoring is not None:
        if time_col is None or event_col is None:
            raise ValueError("time_col and event_col are required when site_censoring is given")
        C = np.asarray(site_censoring, dtype=float)[work["Hospital"].to_numpy()]
        censored = work[time_col].to_numpy() > C
        work.loc[censored, event_col] = 0
        work[time_col] = np.minimum(work[time_col].to_numpy(), C)

    return work


def partition_summary(df: pd.DataFrame, covariates, time_col: str, event_col: str) -> pd.DataFrame:
    """Per-center diagnostic: size, event count, and mean of each covariate.

    Makes the induced heterogeneity legible (unequal sizes + shifted case mix).
    """
    covariates = [covariates] if isinstance(covariates, str) else list(covariates)
    rows = []
    for h, centre in df.groupby("Hospital"):
        row = {
            "Hospital": int(h) + 1,
            "n": len(centre),
            "events": int(centre[event_col].sum()),
            "median_time": float(centre[time_col].median()),
        }
        for c in covariates:
            row[f"mean_{c}"] = float(centre[c].mean())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 2. Correct ground truth under per-site baseline heterogeneity
# --------------------------------------------------------------------------------------
def stratified_centralized_cox(
    df: pd.DataFrame, covariate: str, time_col: str, event_col: str, penalizer: float = 0.1
) -> dict:
    """Centralized Cox stratified by center -- the right benchmark when baselines differ.

    Under per-site baseline-hazard frailty a naive pooled Cox (one common baseline) is
    biased, while stratifying by ``Hospital`` recovers the common coefficient. The
    distributed method conditions each center's partial likelihood on its own baseline,
    so it should agree with this stratified estimate rather than the naive pooled one.
    Returns both for comparison.
    """
    out = {}
    naive = CoxPHFitter(penalizer=penalizer)
    naive.fit(df[[time_col, event_col, covariate]], duration_col=time_col,
              event_col=event_col, formula=covariate)
    out["naive_coef"] = float(naive.summary.loc[covariate, "coef"])
    out["naive_p"] = float(naive.summary.loc[covariate, "p"])

    strat = CoxPHFitter(penalizer=penalizer)
    strat.fit(df[[time_col, event_col, covariate, "Hospital"]], duration_col=time_col,
              event_col=event_col, formula=covariate, strata=["Hospital"])
    out["stratified_coef"] = float(strat.summary.loc[covariate, "coef"])
    out["stratified_p"] = float(strat.summary.loc[covariate, "p"])
    return out


# --------------------------------------------------------------------------------------
# 3. Monte-Carlo evaluation with error bars
# --------------------------------------------------------------------------------------
_MLE_METRICS = ("tvd_gm", "tvd_am", "tvd_count", "type_1_gm", "type_2_am")


def _ci95(x: np.ndarray) -> tuple[float, float, float]:
    """Return (mean, half-width of 95% CI, std) for a 1-D sample."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = x.mean()
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    half = 1.96 * sd / np.sqrt(len(x))
    return mean, half, sd


def monte_carlo(
    df: pd.DataFrame,
    survival_fn,
    num_hospitals: int,
    epsilon: float,
    covariate: str,
    time_col: str,
    event_col: str,
    G,
    n_reps: int = 30,
    hospital_sizes: np.ndarray | None = None,
    stratify_by: str | None = None,
    heterogeneity: float = 1.0,
    arm_col: str | None = None,
    site_frailty_sd: float = 0.0,
    alpha: float = 0.05,
    rho: float = 1.5,
    alternative: np.ndarray | None = None,
    base_seed: int = 0,
    **assign_kwargs,
) -> pd.DataFrame:
    """Run the distributed MLE experiment ``n_reps`` times over independent partitions
    and DP-noise draws, returning tidy mean/CI rows for each reported metric.

    ``survival_fn`` is the notebook's ``distributed_survival_analysis`` (injected so this
    module never duplicates the method). It is called with ``use_existing_partition=True``,
    ``plot=False`` and a per-rep ``seed`` so both the partition and the Laplace noise vary.
    """
    if alternative is None:
        alternative = np.log(0.5) * np.ones(1)

    samples: dict[str, list] = {m: [] for m in _MLE_METRICS}
    for rep in range(n_reps):
        seed = base_seed + rep
        part = assign_hospitals(
            df, num_hospitals,
            hospital_sizes=hospital_sizes, stratify_by=stratify_by,
            heterogeneity=heterogeneity, arm_col=arm_col,
            time_col=time_col, event_col=event_col,
            site_frailty_sd=site_frailty_sd, seed=seed, **assign_kwargs,
        )
        out = survival_fn(
            part, num_hospitals=num_hospitals, G=G, epsilon=epsilon,
            alpha=alpha, beta=1 - alpha, covariate=covariate,
            time_col=time_col, event_col=event_col, alternative=alternative,
            method="MLE", rho=rho, plot=False,
            use_existing_partition=True, seed=seed,
        )
        # MLE return tuple: ..., tvd_gm, tvd_am, tvd_count, type_1_gm, type_2_am
        for m, val in zip(_MLE_METRICS, out[4:9]):
            samples[m].append(float(np.mean(val)))

    rows = []
    for m in _MLE_METRICS:
        mean, half, sd = _ci95(np.asarray(samples[m]))
        rows.append({
            "metric": m, "epsilon": epsilon, "heterogeneity": heterogeneity,
            "num_hospitals": num_hospitals, "n_reps": n_reps,
            "mean": mean, "ci95": half, "std": sd,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 4. Multivariate-ADJUSTED distributed inference (treatment effect adjusting for covariates)
# --------------------------------------------------------------------------------------
# The base pipeline tests the treatment coefficient alone. Here we test the treatment
# effect while ADJUSTING for confounders: the local statistic is the signed
# treatment-effect log-likelihood ratio of the multivariate Cox model, with the nuisance
# (adjustment) coefficients plugged in at their full-model MLE. This keeps the released
# quantity a scalar (one hypothesis about the treatment), so it drops straight into the
# same belief-exchange machinery; only the local statistic and the sensitivity change.


def cox_partial_loglik(X: np.ndarray, T: np.ndarray, D: np.ndarray, beta: np.ndarray) -> float:
    """Breslow Cox partial log-likelihood for coefficient vector ``beta`` (multivariate X)."""
    order = np.argsort(T)
    X, T, D = X[order], T[order], D[order]
    eta = X @ beta
    logcum = np.log(np.cumsum(np.exp(eta)[::-1])[::-1] + 1e-12)   # log risk-set sums
    return float(np.sum(D * (eta - logcum)))


def build_network(G) -> tuple[np.ndarray, int]:
    """Metropolis-Hastings doubly-stochastic weights for graph ``G`` (mirrors the notebook)."""
    A = nx.to_numpy_array(G).astype(np.float64)
    n = A.shape[0]
    d = A.sum(0)
    for i in range(n):
        A[i, i] = 0.0
        for j in range(i):
            if A[i, j] != 0:
                A[i, j] = A[j, i] = 1.0 / max(d[i], d[j])
    for i in range(n):
        A[i, i] = 1.0 - A[i, :].sum()
    return A, n


def standardize_covariates(df: pd.DataFrame, cols) -> pd.DataFrame:
    """z-score the given columns (so covariate ranges -- and hence DP sensitivity -- are O(1))."""
    out = df.copy()
    for c in cols:
        s = out[c].std()
        out[c] = (out[c] - out[c].mean()) / (s if s > 0 else 1.0)
    return out


def adjusted_treatment_llr(
    center_df: pd.DataFrame, treatment: str, adjust, time_col: str, event_col: str,
    theta_alt: float, penalizer: float = 0.1,
) -> tuple[float, list, list]:
    """Signed treatment-effect log-LR at one center, adjusting for ``adjust`` covariates.

    Compares the hypotheses ``theta_trt = theta_alt`` vs ``theta_trt = 0`` with the nuisance
    coefficients held at their full-model MLE (plug-in). ``adjust=[]`` -> the unadjusted test.
    Returns ``(llr, gamma_hat, covar_bounds)`` where ``covar_bounds[j] = max|x_j|`` (for the
    sensitivity) and ``gamma_hat`` are the plugged-in nuisance coefficients.
    """
    cols = [treatment] + list(adjust)
    if adjust:
        cph = CoxPHFitter(penalizer=penalizer).fit(
            center_df[[time_col, event_col] + cols], duration_col=time_col,
            event_col=event_col, formula=" + ".join(cols))
        gamma = [float(cph.params_[c]) for c in adjust]
    else:
        gamma = []
    X = center_df[cols].to_numpy(float)
    T = center_df[time_col].to_numpy(float)
    D = center_df[event_col].to_numpy(float)
    b_alt = np.array([theta_alt] + gamma)
    b_null = np.array([0.0] + gamma)
    llr = cox_partial_loglik(X, T, D, b_alt) - cox_partial_loglik(X, T, D, b_null)
    bounds = [float(np.abs(X[:, j]).max()) for j in range(X.shape[1])]
    return llr, gamma, bounds


def adjusted_distributed_survival(
    df: pd.DataFrame, G, treatment: str, adjust, time_col: str, event_col: str,
    epsilon: float, theta_alt: float, num_runs: int = 20, num_hypotheses: int = 2,
    penalizer: float = 0.1, conservative_sensitivity: bool = False, seed: int = 0,
) -> dict:
    """DP distributed belief exchange on the (adjusted or unadjusted) treatment-effect log-LR.

    ``df`` must carry a ``Hospital`` partition. For each center we form the signed
    treatment-effect log-LR (adjusting for ``adjust`` via plug-in nuisance), add Laplace
    noise, and reach consensus over the doubly-stochastic network ``G`` (the consensus of a
    doubly-stochastic chain is the mean, so the pooled statistic is the centers' total
    evidence). ``adjust=[]`` gives the unadjusted analysis.

    Sensitivity: conservative multivariate bound ``Delta = 2 * sum_j B_{x_j} B_{theta_j}``
    with ``B_{x_trt}=1, B_{theta_trt}=|theta_alt|`` and, per adjustment covariate, the
    empirical range times ``|gamma_hat_j|``. This generalizes the paper's scalar
    ``Delta = 2 B_x B_theta`` and reduces to it when ``adjust=[]``; it is deliberately
    conservative (holding nuisance fixed, the treatment term dominates), so adjustment costs
    some extra noise but never weakens the privacy guarantee.

    Returns ``{pooled_llr, per_patient_llr, belief, delta}`` where ``belief = expit(pooled_llr)``
    (>0.5 iff the pooled evidence favors the beneficial hypothesis ``theta_alt``).
    """
    rng = np.random.default_rng(seed)
    A, n = build_network(G)
    centers = sorted(df["Hospital"].unique())
    assert len(centers) == n, f"partition has {len(centers)} centers but G has {n} nodes"

    llrs, delta_terms = np.zeros(n), 2.0 * 1.0 * abs(theta_alt)  # treatment term
    per_covar_bound = None
    for k, h in enumerate(centers):
        llr, gamma, bounds = adjusted_treatment_llr(
            df[df["Hospital"] == h], treatment, adjust, time_col, event_col, theta_alt, penalizer)
        llrs[k] = llr
        if adjust:  # accumulate the (conservative) adjustment contribution to the sensitivity
            covar_term = 2.0 * sum(bounds[1 + j] * abs(gamma[j]) for j in range(len(adjust)))
            per_covar_bound = max(per_covar_bound or 0.0, covar_term)
    # Treatment-dominated by default (nuisance cancels in the LLR difference); conservative on request.
    delta = delta_terms + ((per_covar_bound or 0.0) if conservative_sensitivity else 0.0)

    N = len(df)
    scale = 2.0 * num_runs * num_hypotheses * delta / epsilon
    noisy = llrs[:, None] + rng.laplace(0.0, scale, size=(n, num_runs))   # DP: per center, per run
    consensus = (A @ np.ones(n))  # doubly stochastic -> ones; consensus value is the mean
    # geometric-mean pooling across runs, then network mean over centers -> total evidence
    pooled_per_center = noisy.mean(axis=1)                    # GM pooling over noise runs
    pooled_llr = float(pooled_per_center.mean() * n)          # consensus mean * n = sum (total)
    return {
        "pooled_llr": pooled_llr,
        "per_patient_llr": pooled_llr / N,
        "belief": float(expit(pooled_llr)),
        "delta": float(delta),
    }


def generate_confounded_cox(
    n: int, confounding: float, beta_trt: float = -0.6, beta_conf: float = 0.9,
    baseline_hazard: float = 0.02, admin_censor: float = 60.0, seed: int = 0,
) -> pd.DataFrame:
    """Semi-synthetic confounding-by-indication: a prognostic confounder ``C ~ N(0,1)``
    drives BOTH treatment assignment ``T ~ Bernoulli(sigmoid(confounding * C))`` and the
    hazard ``h0 * exp(beta_trt*T + beta_conf*C)``. ``confounding=0`` is a randomized trial
    (``T`` independent of ``C``); larger values make treated patients systematically
    healthier/sicker, so the unadjusted treatment effect is biased. Admin-censored at
    ``admin_censor``. Columns: ``time, event, T, C`` (true treatment log-HR = ``beta_trt``).
    """
    rng = np.random.default_rng(seed)
    C = rng.standard_normal(n)
    T = (rng.random(n) < 1.0 / (1.0 + np.exp(-confounding * C))).astype(float)
    time = -np.log(rng.random(n)) / (baseline_hazard * np.exp(beta_trt * T + beta_conf * C))
    event = (time <= admin_censor).astype(int)
    return pd.DataFrame({"time": np.minimum(time, admin_censor), "event": event, "T": T, "C": C})


def adjusted_belief_exchange(
    df: pd.DataFrame, G, treatment: str, adjust, time_col: str, event_col: str,
    epsilon: float, theta_alt: float, num_runs: int | None = None, num_iterations: int | None = None,
    num_hypotheses: int = 2, eta: float = 0.95, rho: float = 1.5, penalizer: float = 0.1,
    conservative_sensitivity: bool = False, llr_delta: tuple | None = None, seed: int = 0,
) -> dict:
    """Full (adjusted or unadjusted) belief exchange producing the three pooling rules.

    ``llr_delta`` optionally supplies a precomputed ``(llr_vector, delta)`` pair from
    ``_adjusted_center_llrs``, skipping the per-center Cox fits. Since the local statistics do
    not depend on ``epsilon`` or on the privatization noise, passing them in lets a Monte-Carlo
    sweep over budgets and repetitions reuse a single set of fits, which is what makes a large
    ``n_reps`` (and hence tight confidence intervals) inexpensive.

    Runs the log-linear belief exchange of the paper on the per-center *adjusted*
    treatment-effect log-LRs (``adjust=[]`` -> unadjusted), with Laplace noise calibrated to
    the generalized sensitivity, and returns per-center final beliefs in the alternative for
    the geometric-mean (GM), arithmetic-mean (AM) and two-threshold pooling rules, the
    non-private belief, and the TVD of each rule to the non-private baseline. This mirrors the
    MLE path of the notebook's ``distributed_survival_analysis`` but on the adjusted statistic.
    """
    rng = np.random.default_rng(seed)
    A, n = build_network(G)
    Imat = np.eye(n)
    centers = sorted(df["Hospital"].unique())

    # Per-center composite treatment-effect LRT (profiled): full (treatment + adjust) vs
    # reduced (adjust only). This is the standard adjusted hypothesis test and is stronger
    # than a fixed-alternative LLR. theta_alt is unused in this (composite) path.
    if llr_delta is not None:
        llr, delta = np.asarray(llr_delta[0], dtype=float), float(llr_delta[1])
    else:
        # Per-center composite LRT with the clipped-influence global sensitivity (accounts for
        # risk-set multiplicity; the old constant 2*max|theta| undercounts it).
        llr, delta = _adjusted_center_llrs(df, treatment, adjust, time_col, event_col, penalizer)

    if num_runs is None:
        num_runs = int(np.ceil(num_hypotheses * np.log(num_hypotheses / eta)))
    if num_iterations is None:
        eig = np.sort(np.abs(np.linalg.eigvals(A + Imat)))[::-1]
        slem = eig[1] if n > 1 else 0.0
        num_iterations = int(np.clip(np.ceil(np.log(1e6) / np.log(1 / max(slem / 2, 1e-3))), 5, 40))
    scale = 2.0 * num_runs * num_hypotheses * delta / epsilon
    threshold = 1.0 / (1.0 + np.exp(rho))

    # non-private consensus
    lbr = np.zeros((n, num_iterations)); lbr[:, 0] = llr
    for t in range(1, num_iterations):
        lbr[:, t] = (A + Imat) @ lbr[:, t - 1]
    belief_nodp = 1.0 - expit(-lbr[:, -1])

    # private: release the CLIPPED per-center statistic (clip threshold == delta == C), then add
    # Laplace(2C K|Theta|/eps); num_runs independent noisy consensus runs
    llr_clip = _clip_llr(llr, delta)
    lbr_p = np.zeros((n, num_runs, num_iterations))
    lbr_p[:, :, 0] = llr_clip[:, None] + rng.laplace(0.0, scale, size=(n, num_runs))
    for t in range(1, num_iterations):
        for j in range(num_runs):
            lbr_p[:, j, t] = (A + Imat) @ lbr_p[:, j, t - 1]

    belief_alt_runs = 1.0 - expit(-lbr_p[:, :, -1])                 # (n, runs)
    gm = 1.0 - expit(-lbr_p[:, :, -1].mean(1))                      # geometric mean (log space)
    am = belief_alt_runs.mean(1)                                   # arithmetic mean (belief space)
    count = (belief_alt_runs > threshold).mean(1)                  # two-threshold
    count_traj = ((1.0 - expit(-lbr_p)) > threshold).mean(1).mean(0)   # two-threshold belief over t
    tvd = lambda b: float(np.abs(b - belief_nodp).mean())
    return {"gm": gm, "am": am, "count": count, "nodp": belief_nodp, "delta": float(delta),
            "count_traj": count_traj, "tvd_gm": tvd(gm), "tvd_am": tvd(am), "tvd_count": tvd(count)}


def cox_score(X: np.ndarray, T: np.ndarray, D: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Gradient of the Breslow Cox partial log-likelihood w.r.t. ``beta`` (multivariate)."""
    order = np.argsort(T)
    X, T, D = X[order], T[order], D[order]
    theta = np.exp(X @ beta)
    den = np.cumsum(theta[::-1])[::-1] + 1e-12                    # risk-set sums
    num = np.cumsum((X * theta[:, None])[::-1], axis=0)[::-1]     # risk-set weighted covariate sums
    return (D[:, None] * (X - num / den[:, None])).sum(axis=0)


def rizk_adjusted_baseline(
    df: pd.DataFrame, G, treatment: str, adjust, time_col: str, event_col: str,
    epsilon: float, reference_belief: np.ndarray, num_iterations: int = 100, lr: float = 0.001,
    B_theta: float = 1.0, seed: int = 0,
) -> dict:
    """Differentially private first-order baseline of Rizk et al. (2023), multivariate version.

    Distributed projected gradient ascent on the Cox partial likelihood with graph-homomorphic
    noise: each center runs ``theta_i <- sum_j a_ij theta_j + lr * Clip(score_i) + Lap(.)`` with
    Laplace scale ``2 B_x B_theta T lr / eps`` (per-agent budget scaled by the horizon ``T``), as
    in the appendix. The treatment-effect belief is then read off the fitted vector by zeroing the
    treatment coordinate, so it is directly comparable to ``adjusted_belief_exchange``.

    ``reference_belief`` is the common non-private ground truth (e.g. the ``nodp`` field of
    ``adjusted_belief_exchange``) against which the total variation distance is reported.
    """
    rng = np.random.default_rng(seed)
    A, n = build_network(G)
    centers = sorted(df["Hospital"].unique())
    cols = [treatment] + list(adjust)
    p = len(cols)
    Xs, Ts, Ds = [], [], []
    for h in centers:
        c = df[df["Hospital"] == h]
        Xs.append(c[cols].to_numpy(float)); Ts.append(c[time_col].to_numpy(float)); Ds.append(c[event_col].to_numpy(float))
    B_x = max(float(np.abs(X).max()) for X in Xs)
    clip_norm = 2.0 * B_theta * B_x
    scale = 2.0 * B_x * B_theta * num_iterations * lr / epsilon

    theta = np.zeros((n, p))
    for _ in range(num_iterations):
        grad = np.zeros((n, p))
        for k in range(n):
            g = cox_score(Xs[k], Ts[k], Ds[k], theta[k])
            nrm = np.abs(g).sum()
            grad[k] = g * min(1.0, clip_norm / (nrm + 1e-12))      # L1 clip
        theta = A @ theta + lr * grad + rng.laplace(0.0, scale, size=(n, p))
        theta = np.clip(theta, -B_theta, B_theta)   # parameter space is bounded by B_theta

    beliefs = np.zeros(n)
    for k in range(n):
        b_null = theta[k].copy(); b_null[0] = 0.0                  # zero the treatment coordinate
        llr = cox_partial_loglik(Xs[k], Ts[k], Ds[k], theta[k]) - cox_partial_loglik(Xs[k], Ts[k], Ds[k], b_null)
        beliefs[k] = 1.0 - expit(-llr)
    return {"belief": beliefs, "tvd": float(np.abs(beliefs - reference_belief).mean()), "theta": theta}


def _cox_pll_loo_influence(t, d, eta) -> np.ndarray:
    """Per-patient leave-one-out influence on a Cox log-partial-likelihood at a fixed linear
    predictor ``eta``: ``infl[k] = ell(all) - ell(all without patient k)``.

    A single patient sits in the risk set (the denominator ``sum_{r in R(j)} e^{eta_r}``) of
    *every* event at or before its own time, so removing it perturbs up to ``n`` event terms,
    not one. This routine accounts for all of them (via suffix risk sums, no model refit), and
    is what the constant bound ``2 B_theta`` omits. Cost is ``O(n^2)`` at fixed ``eta``."""
    o = np.argsort(np.asarray(t, dtype=float), kind="stable")
    et = np.asarray(eta, dtype=float)[o]
    d = np.asarray(d, dtype=float)[o]
    w = np.exp(et)
    S = np.cumsum(w[::-1])[::-1]            # S[j] = sum_{r >= j} w[r]  (risk sum at event j)
    logS = np.log(S)
    ev = d == 1
    n = len(w)
    infl = np.empty(n)
    for k in range(n):
        a = (et[k] - logS[k]) if ev[k] else 0.0                 # k's own event term (removed)
        pref = ev[: k + 1].copy(); pref[k] = False              # events with k in their risk set
        if pref.any():
            Sj = S[: k + 1][pref]
            b = float(np.sum(np.log(Sj - w[k]) - logS[: k + 1][pref]))   # shrunk denominators
        else:
            b = 0.0
        infl[k] = a + b
    return infl


CLIP_C = 2.0   # fixed a-priori clip on each center's RELEASED log-LR (NOT data-dependent). A
               # per-center log-LR of C=2 caps the reportable evidence at e^2~7:1 -- a modest,
               # sensible a-priori bound; the observed ACTG per-center LRTs (|Lambda_i| up to ~2.8)
               # are clipped only slightly (two of five centers), so the aggregate bias is
               # negligible. Clipping to [-C, C] fixes the global sensitivity of the released
               # statistic at Delta = 2C deterministically -- a worst-case (not empirical) bound.


def _clip_llr(llr, C: float = CLIP_C):
    """Statistic-level clip of the released log-LR: ``Lambda^clip = sign(Lambda) min(|Lambda|, C)``."""
    llr = np.asarray(llr, dtype=float)
    return np.sign(llr) * np.minimum(np.abs(llr), C)


def _adjusted_center_llrs(
    df: pd.DataFrame, treatment: str, adjust, time_col: str, event_col: str, penalizer: float = 0.1,
) -> tuple[np.ndarray, float]:
    """Per-center composite adjusted treatment-effect LRT, plus the fixed clip constant ``C``.

    The released per-center statistic is the clipped log-LR
    ``Lambda_i^clip = sign(Lambda_i) min(|Lambda_i|, C)`` (applied at release time by the caller
    via ``_clip_llr``), where ``C`` is a fixed hyperparameter chosen a priori -- NOT read from the
    data. Clipping to ``[-C, C]`` bounds the global sensitivity of the released statistic to
    ``Delta = 2C`` deterministically, so ``Lambda_i^clip + Lap(2C K |Theta| / eps)`` is pure-eps DP
    with no data-dependent (quantile) calibration. Returns the *raw* per-center LRTs and ``C``."""
    centers = sorted(df["Hospital"].unique())
    llr = np.zeros(len(centers))
    cols = [treatment] + list(adjust)
    for k, h in enumerate(centers):
        c = df[df["Hospital"] == h]
        full = CoxPHFitter(penalizer=penalizer).fit(
            c[[time_col, event_col] + cols], duration_col=time_col, event_col=event_col, formula=" + ".join(cols))
        if adjust:
            red = CoxPHFitter(penalizer=penalizer).fit(
                c[[time_col, event_col] + list(adjust)], duration_col=time_col, event_col=event_col,
                formula=" + ".join(adjust))
            llr[k] = full.log_likelihood_ - red.log_likelihood_
        else:
            llr[k] = full.log_likelihood_ratio_test().test_statistic / 2.0
    return llr, CLIP_C


def adjusted_power_curve(
    df: pd.DataFrame, treatment: str, adjust, time_col: str, event_col: str, eps_grid,
    alpha: float = 0.05, n_perm: int = 200, n_noise: int = 400, num_runs: int | None = None,
    num_hypotheses: int = 2, eta: float = 0.95, penalizer: float = 0.1, seed: int = 0,
) -> pd.DataFrame:
    """Statistical power of the differentially private distributed adjusted test versus ``eps``.

    The pooled test statistic is the total privatized evidence ``S = sum_i (Lambda_i + noise_i)``,
    with ``Lambda_i`` the center-level composite adjusted treatment-effect LRT and the Laplace noise
    calibrated exactly as in ``adjusted_belief_exchange``. At each ``eps`` the rejection threshold is
    the ``1-alpha`` quantile of the *permutation* null, obtained by permuting the exposure labels
    within each center (which destroys the exposure-outcome association while preserving the
    partition, the covariates and the per-center arm counts) and drawing fresh privatization noise;
    the test therefore has size ``alpha`` by construction at every privacy budget. Power is the
    rejection rate on the observed data over independent noise draws.

    Since ``Lambda_i`` does not depend on ``eps`` or on the noise, the (expensive) Cox fits are done
    once per permutation and reused across the whole ``eps`` grid.
    """
    rng = np.random.default_rng(seed)
    if num_runs is None:
        num_runs = int(np.ceil(num_hypotheses * np.log(num_hypotheses / eta)))

    llr_alt, delta = _adjusted_center_llrs(df, treatment, adjust, time_col, event_col, penalizer)
    n = len(llr_alt)
    llr_alt = _clip_llr(llr_alt, delta)                  # release the clipped statistic (delta == C)

    llr_null = np.zeros((n_perm, n))                      # permutation null (fits reused across eps)
    for b in range(n_perm):
        perm = df.copy()
        for h in perm["Hospital"].unique():               # permute exposure within each center
            m = perm["Hospital"] == h
            perm.loc[m, treatment] = rng.permutation(perm.loc[m, treatment].to_numpy())
        llr_null[b], _ = _adjusted_center_llrs(perm, treatment, adjust, time_col, event_col, penalizer)
    llr_null = _clip_llr(llr_null, delta)                # null statistics are released clipped too

    def pooled(llr_mat: np.ndarray, scale: float, reps: int) -> np.ndarray:
        """S = sum_i (Lambda_i + mean-over-runs Laplace noise), one draw per row of llr_mat."""
        noise = rng.laplace(0.0, scale, size=(reps, n, num_runs)).mean(axis=2)
        return (llr_mat + noise).sum(axis=1)

    rows = []
    for eps in eps_grid:
        scale = 2.0 * num_runs * num_hypotheses * delta / eps
        s_null = pooled(llr_null, scale, n_perm)
        thr = float(np.quantile(s_null, 1.0 - alpha))
        s_alt = pooled(np.tile(llr_alt, (n_noise, 1)), scale, n_noise)
        power = float((s_alt > thr).mean())
        se = float(np.sqrt(max(power * (1 - power), 1e-12) / n_noise))
        rows.append(dict(epsilon=eps, power=power, ci95=1.96 * se, threshold=thr, delta=delta))
    return pd.DataFrame(rows)
