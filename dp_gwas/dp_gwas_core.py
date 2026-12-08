from __future__ import annotations

import warnings
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm, chi2
from dataclasses import dataclass
from typing import Literal
import networkx as nx
import msprime

def _eur_demography() -> msprime.Demography:
    d = msprime.Demography()
    d.add_population(name="EUR", initial_size=512_000)
    d.add_population_parameters_change(time=150,  population="EUR", initial_size=512_000, growth_rate=0.0)
    d.add_population_parameters_change(time=700,  population="EUR", initial_size=9_600)
    d.add_population_parameters_change(time=1_500, population="EUR", initial_size=2_000)
    d.add_population_parameters_change(time=5_000, population="EUR", initial_size=14_474)
    return d

def simulate_msprime_haplotypes(
    n_individuals: int = 10_000,
    region_bp: int = 200_000,
    mu: float = 1.5e-8,
    r: float = 1e-8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    demography = _eur_demography()
    ts = msprime.sim_ancestry(
        samples=n_individuals,
        demography=demography,
        sequence_length=region_bp,
        recombination_rate=r,
        random_seed=seed,
    )
    ts = msprime.sim_mutations(ts, rate=mu, random_seed=seed + 1, model="jc69")
    G_hap = ts.genotype_matrix().T.astype(np.int8)
    G_raw = G_hap[0::2] + G_hap[1::2]
    allele_freq = G_raw.mean(axis=0) / 2.0
    mafs = np.minimum(allele_freq, 1.0 - allele_freq)
    return G_raw, mafs

def _standardise(G_raw: np.ndarray, mafs: np.ndarray) -> np.ndarray:
    freq  = G_raw.mean(axis=0) / 2.0
    mu_g  = 2.0 * freq
    sd_g  = np.sqrt(2.0 * freq * (1.0 - freq))
    sd_g  = np.where(sd_g < 1e-8, 1.0, sd_g)
    return (G_raw.astype(np.float64) - mu_g) / sd_g

def _standardise_ref(G_raw: np.ndarray, freq_ref: np.ndarray) -> np.ndarray:
    """Standardise with FIXED reference allele frequencies (from a public panel), so that the
    standardised genotype of an individual depends on that individual's genotype only."""
    mu_g = 2.0 * freq_ref
    sd_g = np.sqrt(2.0 * freq_ref * (1.0 - freq_ref))
    sd_g = np.where(sd_g < 1e-8, 1.0, sd_g)
    return (G_raw.astype(np.float64) - mu_g) / sd_g

def _select_variants(
    mafs: np.ndarray,
    n_common_target: int,
    n_rare_target: int,
    maf_common_min: float,
    maf_min_abs: float,
    seed: int,
) -> np.ndarray:
    """Indices (sorted) of a stratified random subsample of variants: n_common with
    MAF >= maf_common_min and n_rare with maf_min_abs <= MAF < maf_common_min."""
    rng = np.random.default_rng(seed)
    common_pool = np.where(mafs >= maf_common_min)[0]
    rare_pool   = np.where((mafs >= maf_min_abs) & (mafs < maf_common_min))[0]
    n_common = min(n_common_target, len(common_pool))
    n_rare   = min(n_rare_target,   len(rare_pool))
    if n_common < n_common_target:
        warnings.warn(
            f"Only {n_common} common SNPs available (wanted {n_common_target}).",
            RuntimeWarning, stacklevel=3,
        )
    sel_common = rng.choice(common_pool, size=n_common, replace=False) if n_common > 0 else np.array([], dtype=int)
    sel_rare   = rng.choice(rare_pool,   size=n_rare,   replace=False) if n_rare   > 0 else np.array([], dtype=int)
    return np.sort(np.concatenate([sel_common, sel_rare]))

def subsample_variants_stratified(
    G_raw: np.ndarray,
    mafs: np.ndarray,
    n_common_target: int = 500,
    n_rare_target: int = 500,
    maf_common_min: float = 0.01,
    maf_min_abs: float = 1e-4,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    keep = _select_variants(mafs, n_common_target, n_rare_target, maf_common_min, maf_min_abs, seed)
    m    = mafs[keep]
    return G_raw[:, keep], m, m < maf_common_min, m >= maf_common_min


def evaluate_gwas_locus(
    selected: np.ndarray,
    causal_idx: np.ndarray,
    G_std: np.ndarray,
    n_snps: int,
    r2_thresh: float = 0.1,
) -> dict:
    sel_idx    = np.where(selected)[0]
    causal_set = set(int(c) for c in causal_idx)
    n_causal   = len(causal_set)
    n_sel      = len(sel_idx)

    causal_loci_hit = set() 
    fp = 0

    for s in sel_idx:
        s = int(s)
        if s in causal_set:
            causal_loci_hit.add(s)
        else:
            best_c = None
            for c in causal_idx:
                r2 = float(np.corrcoef(G_std[:, s], G_std[:, int(c)])[0, 1]) ** 2
                if r2 > r2_thresh:
                    best_c = int(c)
                    break
            if best_c is not None:
                causal_loci_hit.add(best_c)
            else:
                fp += 1

    n_hit  = len(causal_loci_hit)
    fn     = n_causal - n_hit
    tn     = n_snps - n_sel - fn         # rough lower bound
    power  = n_hit / max(n_causal, 1)
    fdr    = fp   / max(n_sel, 1)
    fpr    = fp   / max(tn + fp, 1)
    f1     = 2 * n_hit / max(2 * n_hit + fp + fn, 1)

    return dict(power=power, fdr=fdr, fpr=fpr, f1=f1,
                tp=n_hit, fp=fp, fn=fn, tn=tn, n_selected=n_sel)


def simulate_msprime_gwas_data(
    n_individuals: int = 10_000,
    n_snps: int = 1_000,
    n_causal: int = 20,
    h2: float = 0.3,
    binary_trait: bool = False,
    prevalence: float = 0.3,
    seed: int = 42,
    maf_rare_threshold: float = 0.01,
    n_common_target: int | None = None,
    n_rare_target:   int | None = None,
    n_reference: int = 0,
    min_reference_count: int = 5,
) -> dict:
    """Simulate one genomic region. With ``n_reference > 0`` the coalescent draw contains
    ``n_reference`` extra individuals that form a PUBLIC reference panel: variant selection, the
    allele frequencies used to standardise genotypes, and the returned ``mafs`` (hence the SKAT
    weights) all come from the panel only, and the panel is not part of the returned cohort. The
    standardised genotype of a study individual then depends on nobody else's data, which is what
    the per-individual decomposition behind the DP mechanism (Theorem EC.5) requires. Only variants
    with at least ``min_reference_count`` minor alleles in the panel are eligible (the usual
    minimum-allele-count QC: a frequency estimated from one or two panel copies is too noisy to
    standardise with). The phenotype is generated on the cohort's own standardised scale (nature
    does not know the panel), and ``std_affine = (a, b)`` maps the returned panel-standardised
    genotypes to that scale column-wise, g_cohort = a * g_ref + b. With the default
    ``n_reference = 0`` the cohort's own frequencies are used throughout (legacy behaviour)."""
    rng = np.random.default_rng(seed)

    n_common = n_common_target if n_common_target is not None else n_snps // 2
    n_rare   = n_rare_target   if n_rare_target   is not None else n_snps - n_common

    G_raw, mafs_all = simulate_msprime_haplotypes(n_individuals=n_individuals + n_reference, seed=seed)
    if n_reference > 0:
        G_ref, G_raw = G_raw[:n_reference], G_raw[n_reference:]
        freq_ref = G_ref.mean(axis=0) / 2.0
        mafs_all = np.minimum(freq_ref, 1.0 - freq_ref)

    maf_min_abs = min_reference_count / (2.0 * n_reference) if n_reference > 0 else 1e-4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep = _select_variants(mafs_all, n_common, n_rare, maf_rare_threshold, maf_min_abs, seed)
    G_raw = G_raw[:, keep]
    mafs = mafs_all[keep]
    rare_mask, common_mask = mafs < maf_rare_threshold, mafs >= maf_rare_threshold
    M = G_raw.shape[1]
    if n_reference > 0:
        G_std = _standardise_ref(G_raw, freq_ref[keep])
        f_c = G_raw.mean(axis=0) / 2.0                       # cohort frequencies: phenotype scale only
        sd_c = np.sqrt(2.0 * f_c * (1.0 - f_c)); sd_c = np.where(sd_c < 1e-8, 1.0, sd_c)
        sd_r = np.sqrt(2.0 * freq_ref[keep] * (1.0 - freq_ref[keep])); sd_r = np.where(sd_r < 1e-8, 1.0, sd_r)
        std_affine = (sd_r / sd_c, (2.0 * freq_ref[keep] - 2.0 * f_c) / sd_c)
        G_pheno = G_std * std_affine[0] + std_affine[1]      # cohort-standardised, for the phenotype
    else:
        G_std = _standardise(G_raw, mafs)
        std_affine = (np.ones(M), np.zeros(M)); G_pheno = G_std

    rare_idx   = np.where(rare_mask)[0]
    common_idx = np.where(common_mask)[0]
    n_causal_common = min(n_causal // 2, len(common_idx))
    n_causal_rare   = min(n_causal - n_causal_common, len(rare_idx))
    n_causal_common = n_causal - n_causal_rare

    causal_common = rng.choice(common_idx, size=n_causal_common, replace=False) if n_causal_common > 0 else np.array([], dtype=int)
    causal_rare   = rng.choice(rare_idx,   size=n_causal_rare,   replace=False) if n_causal_rare   > 0 else np.array([], dtype=int)
    causal_idx_arr = np.concatenate([causal_common, causal_rare]).astype(int)

    beta = np.zeros(M)
    per_snp_var = h2 / max(len(causal_idx_arr), 1)
    beta[causal_idx_arr] = rng.normal(0, np.sqrt(per_snp_var), size=len(causal_idx_arr))
    linear_pred = G_pheno @ beta
    del G_pheno

    if binary_trait:
        prob = 1.0 / (1.0 + np.exp(-linear_pred))
        prob = np.clip(prob * prevalence / max(prob.mean(), 1e-9), 0, 1)
        y = rng.binomial(1, prob).astype(float)
    else:
        y = linear_pred + rng.normal(0, np.sqrt(max(1.0 - h2, 1e-6)), size=n_individuals)

    return dict(G_std=G_std, y=y, beta=beta, causal_idx=causal_idx_arr,
                mafs=mafs, rare_mask=rare_mask, common_mask=common_mask, std_affine=std_affine)


def split_data_across_centers(
    data: dict,
    n_centers: int,
    mode: Literal["random", "stratified", "weighted"] = "random",
    seed: int = 0,
    weights: np.ndarray = None,
) -> list[dict]:
    """Shard subjects across federated centers.

    ``random``     -- i.i.d. permutation, centers of (near-)equal size.
    ``stratified`` -- sorted by phenotype, then contiguous blocks, so center k holds the
                      k-th phenotype block (maximal outcome shift across centers).
    ``weighted``   -- center i receives a cohort of size proportional to ``weights[i]``
                      (e.g. hospital bed counts), apportioned by largest remainder so the
                      sizes sum to n exactly. Subjects are assigned by random permutation,
                      so the case mix is homogeneous and only the sizes differ.
    """
    chunks = center_index_sets(data["G_std"].shape[0], n_centers, mode=mode, seed=seed,
                               weights=weights, y=data["y"])
    centers = []
    for idx in chunks:
        centers.append({
            "G_std": data["G_std"][idx],
            "y":     data["y"][idx],
            "beta":  data["beta"],
            "causal_idx": data["causal_idx"],
            "mafs":  data["mafs"],
        })
    return centers


def center_index_sets(
    n: int,
    n_centers: int,
    mode: Literal["random", "stratified", "weighted"] = "random",
    seed: int = 0,
    weights: np.ndarray = None,
    y: np.ndarray = None,
) -> list[np.ndarray]:
    """The subject index set of every center (see ``split_data_across_centers`` for the modes).
    ``y`` is only needed for ``mode='stratified'``."""
    rng = np.random.default_rng(seed)

    if weights is not None and mode != "weighted":
        raise ValueError(
            f"weights= was given but mode={mode!r} ignores it; pass mode='weighted' "
            f"to size centers proportionally, or drop weights= for an equal split"
        )

    if mode == "random":
        perm = rng.permutation(n)
        counts = None
    elif mode == "stratified":
        if y is None:
            raise ValueError("mode='stratified' requires y=")
        perm = np.argsort(y)
        counts = None
    elif mode == "weighted":
        if weights is None:
            raise ValueError("mode='weighted' requires weights=")
        w = np.asarray(weights, dtype=float)
        if len(w) != n_centers:
            raise ValueError(f"weights has length {len(w)} but n_centers={n_centers}")
        if np.any(w < 0) or w.sum() <= 0:
            raise ValueError("weights must be non-negative and sum to > 0")
        # Largest-remainder apportionment of n subjects across the centers.
        exact = (w / w.sum()) * n
        counts = np.floor(exact).astype(int)
        remainder = n - counts.sum()
        if remainder > 0:
            counts[np.argsort(-(exact - counts))[:remainder]] += 1
        if counts.min() < 2:
            raise ValueError(
                f"weighted split leaves a center with {counts.min()} subject(s); "
                f"raise n_individuals or merge the smallest centers"
            )
        perm = rng.permutation(n)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return (np.array_split(perm, n_centers) if counts is None
            else np.split(perm, np.cumsum(counts)[:-1]))


def score_stats_precompute(y: np.ndarray, binary: bool = False) -> dict:
    y = np.asarray(y, dtype=np.float64)
    n = int(y.shape[0])
    if not binary:
        y_centered = y - y.mean()
        sigma2 = float(np.var(y_centered))
        if sigma2 <= 0.0:
            sigma2 = 1e-12
        # `r` is the per-individual residual whose weighted genotype product is the
        # per-individual contribution to the raw score d_m = sum_j g*_jm r_j; `den_scale`
        # is the denominator of the score statistic Lambda_m = d_m^2 / (2 n den_scale).
        return {"binary": False, "n": n, "y_centered": y_centered, "sigma2": sigma2,
                "r": y_centered, "den_scale": sigma2}
    mu0 = float(y.mean())
    w = mu0 * (1.0 - mu0)
    if w <= 0.0:
        w = 1e-12
    resid = y - mu0
    return {"binary": True, "n": n, "resid": resid, "w": w,
            "r": resid, "den_scale": w}


def _score_stats_from_precomputed(G_std: np.ndarray, pre: dict) -> np.ndarray:
    n, _M = G_std.shape
    if n != pre["n"]:
        raise ValueError("G_std row count does not match precomputed n")
    if not pre["binary"]:
        dot = G_std.T @ pre["y_centered"]
        score = (dot ** 2) / (n * pre["sigma2"])
    else:
        dot = G_std.T @ pre["resid"]
        score = (dot ** 2) / (n * pre["w"])
    return score / 2.0


def compute_score_stats(
    G_std: np.ndarray,
    y: np.ndarray,
    binary: bool = False,
    *,
    precomputed: dict | None = None,
) -> np.ndarray:
    if precomputed is None:
        precomputed = score_stats_precompute(y, binary)
    return _score_stats_from_precomputed(G_std, precomputed)


def sensitivity_score_stat(n_i: int, binary: bool = False, n_snps: int = 1, n_centers: int = 1) -> float:
    """Heuristic per-SNP sensitivity used by ``sensitivity_mode="legacy"`` only.

    NOT a valid global sensitivity: it is a per-SNP scalar with a hard-coded ``lambda_max``
    and does not account for one individual perturbing all M coordinates of the released
    score vector, so it under-noises by a factor of M. Use ``sensitivity_mode="l1_clip"``
    (``sensitivity_score_l1``) for the guarantee the paper claims.
    """
    lambda_max = 32.7
    return 3 * np.log(n_i) * lambda_max / n_i


def per_individual_scores(G_std: np.ndarray, pre: dict) -> np.ndarray:
    """Per-individual contributions V[j, m] = g*_{jm} r_j to the raw score vector
    d_m = sum_j V[j, m]. Linear in individuals, so releasing d has a bounded global
    L1-sensitivity once each row V[j, :] is L1-clipped (cf. the Cox derivation, where
    the per-individual score contribution is bounded and the sensitivity is deterministic)."""
    r = np.asarray(pre["r"], dtype=np.float64)
    return G_std * r[:, None]


def clip_l1_rows(V: np.ndarray, clip_c1: float) -> tuple[np.ndarray, float]:
    """Row-wise L1 clip: scale row j by min(1, C1/||V_j||_1) so every individual's
    contribution has L1 norm <= C1. Returns the clipped matrix and the fraction of
    rows that were actually clipped (reported so the calibration is auditable)."""
    norms = np.abs(V).sum(axis=1)
    frac = float(np.mean(norms > clip_c1)) if V.shape[0] else 0.0
    factor = np.minimum(1.0, clip_c1 / np.maximum(norms, 1e-12))
    return V * factor[:, None], frac


def clipped_score_vector(G_std: np.ndarray, pre: dict, clip_c1: float) -> tuple[np.ndarray, float]:
    """Clipped raw score vector d in R^M with global L1-sensitivity 2*clip_c1."""
    V = per_individual_scores(G_std, pre)
    Vc, frac = clip_l1_rows(V, clip_c1)
    return Vc.sum(axis=0), frac


def sensitivity_score_l1(clip_c1: float) -> float:
    """Deterministic L1-sensitivity of the clipped score vector: replacing one
    individual changes d = sum_j clip(V_j) by at most ||clip(V_j)||_1 + ||clip(V_j')||_1
    <= 2*clip_c1. Independent of n_i and of M -- the whole point of clipping."""
    return 2.0 * float(clip_c1)


def noise_aware_null_pvalues(
    agg_stat: np.ndarray,
    d_clean: list[np.ndarray],
    den: list[float],
    noise_scale: float,
    K: int,
    n_centers: int,
    debias: bool,
    n_null: int = 2_000_000,
    seed: int = 0,
    chunk: int = 500_000,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Right-tail p-values of the aggregated statistic under a null that KNOWS about the
    DP noise.

    Without privacy, 2 * sum_i Lambda_i ~ chi2_{n_centers} because each per-center score is
    ~N(0, Var) under H0 so Lambda_i ~ (1/2) chi2_1. The Laplace mechanism replaces d_i by
    d_i + L_i with L_i ~ Laplace(noise_scale), and the released statistic is
    Lambda_i = max((d_i + L_i)^2 - 2 noise_scale^2, 0) / den_i averaged over the K rounds.
    The squared-Laplace term is not chi2, so the chi2 tail is anti-conservative and FDR
    explodes. Here we instead Monte-Carlo the null of S = sum_i mean_k Lambda_{i,k} from the
    *exact* mechanism: draw the genetic null d_i ~ N(0, v_i) once per sample (v_i estimated
    robustly from the clipped clean scores, so it already reflects clipping), add K fresh
    Laplace draws, and form the same debiased statistic. Because every SNP shares the same
    mechanism parameters (noise_scale, den_i, v_i), one pooled null of size n_null calibrates
    all SNPs and can be pushed to the depth a genome-wide alpha needs.
    """
    # Robust per-center genetic-null variance of a single coordinate d_{i,m} under H0.
    v = []
    for i in range(n_centers):
        dc = np.asarray(d_clean[i], dtype=np.float64)
        if dc.size >= 20:
            mad = np.median(np.abs(dc - np.median(dc)))
            vi = (1.4826 * mad) ** 2
        else:
            vi = 0.0
        # Fall back to / floor at the theoretical H0 variance den_i/2 when MAD is degenerate.
        v.append(max(vi, 0.5 * float(den[i]) * 1e-6) if vi > 0 else 0.5 * float(den[i]))

    rng = np.random.default_rng(seed)
    null = np.empty(int(n_null), dtype=np.float64)
    filled = 0
    while filled < n_null:
        b = int(min(chunk, n_null - filled))
        S = np.zeros(b, dtype=np.float64)
        for i in range(n_centers):
            d_i = rng.normal(0.0, np.sqrt(v[i]), b)          # one genetic-null draw per sample
            acc = np.zeros(b, dtype=np.float64)
            for _k in range(K):
                x = (d_i + rng.laplace(0.0, noise_scale, b)) ** 2
                if debias:
                    x = np.maximum(x - 2.0 * noise_scale ** 2, 0.0)
                acc += x / den[i]
            S += acc / K
        null[filled:filled + b] = S
        filled += b
    null.sort()

    # Right-tail p-value with add-one smoothing (never returns exactly 0).
    idx = np.searchsorted(null, np.asarray(agg_stat, dtype=np.float64), side="left")
    pvalues = (n_null - idx + 1.0) / (n_null + 1.0)
    return pvalues, null

def log_belief_init(log_llr: np.ndarray) -> np.ndarray:
    M = len(log_llr)
    lb = np.stack([np.zeros(M), log_llr], axis=1)   # (M, 2)
    lse = logsumexp(lb, axis=1, keepdims=True)       # (M, 1)
    return lb - lse


def laplace_noise_log_belief(
    log_belief: np.ndarray,
    sensitivity: float,
    epsilon: float,
    n_states: int,
    K: int,
    rng: np.random.Generator,
) -> np.ndarray:
    scale = sensitivity * K * n_states / epsilon
    noise = rng.laplace(loc=0.0, scale=scale, size=log_belief.shape)
    lb_noisy = log_belief + noise
    # Re-normalise
    lse = logsumexp(lb_noisy, axis=1, keepdims=True)
    return lb_noisy - lse


def _log_linear_update_tensor(log_belief_tensor: np.ndarray, A: np.ndarray) -> np.ndarray:
    n, M, S = log_belief_tensor.shape
    flat = log_belief_tensor.reshape(n, M * S)
    log_nu_raw = (A @ flat).reshape(n, M, S)
    log_nu_raw = np.clip(log_nu_raw, -700.0, 700.0)
    lse = logsumexp(log_nu_raw, axis=2, keepdims=True)
    return log_nu_raw - lse


def log_linear_update_all(log_belief_tensor: np.ndarray, A: np.ndarray) -> np.ndarray:
    return _log_linear_update_tensor(log_belief_tensor, A)


def log_linear_update(
    log_beliefs: list[np.ndarray],
    A: np.ndarray,
    center_idx: int,
) -> np.ndarray:
    L = np.stack(log_beliefs, axis=0)
    out = _log_linear_update_tensor(L, A)
    return np.ascontiguousarray(out[center_idx])


# ---------------------------------------------------------------------------
# Communication matrix constructors
# ---------------------------------------------------------------------------

def make_adjacency(n: int, topology: str = "complete", seed: int = 0, add_I=False, **kwargs) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = np.zeros((n, n))

    if topology == "complete":
        A = np.ones((n, n)) / n

    elif topology == "ring":
        for i in range(n):
            A[i, i] = 1 / 3
            A[i, (i - 1) % n] = 1 / 3
            A[i, (i + 1) % n] = 1 / 3

    elif topology == "star":
        # Hub = node 0
        A[0, :] = 1 / n
        A[:, 0] = 1 / n
        for i in range(1, n):
            A[i, i] = 1 - 1 / n
        # Make doubly stochastic (Sinkhorn)
        A = _sinkhorn(A)
    elif topology == 'scale-free':
        G = nx.barabasi_albert_graph(n, m=1)
        A = nx.to_numpy_array(G)
        A = _metropolis_hastings(A)
    elif topology == 'small-world':
        G = nx.watts_strogatz_graph(n, k=4, p=0.1)
        A = nx.to_numpy_array(G)
        A = _metropolis_hastings(A)

    elif topology == "random":
        # Erdos-Renyi with p = 0.5, then Metropolis-Hastings weights
        connected = False
        while not connected:
            adj = rng.random((n, n)) < 0.5
            adj = adj | adj.T
            np.fill_diagonal(adj, True)
            # Check connectivity via powers of adjacency
            reachable = np.linalg.matrix_power(adj.astype(float), n)
            connected = np.all(reachable > 0)
        A = _metropolis_hastings(adj)
    elif topology in ['knn', 'county', 'organization']:
        hospitals = kwargs.get('hospitals', None)
        if hospitals is None:
            raise ValueError("hospitals is required for knn, county, and organization topologies")
        A = build_geographic_adjacency(method=topology, **kwargs)
    else:
        raise ValueError(f"Unknown topology: {topology}")
    if add_I:
        # Lazy (self-loop) weights (A + I) / 2 as in the paper: keeps the matrix doubly stochastic and
        # primitive. (Until 2026-10 this returned A + I, i.e. row sums of 2, which doubled every
        # center's log-odds per iteration; harmless for the network-mean statistic, but wrong for
        # per-center beliefs.)
        A = (A + np.eye(n)) / 2.0

    return A


def _metropolis_hastings(adj: np.ndarray) -> np.ndarray:
    n = adj.shape[0]
    degree = adj.sum(axis=1)
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j and adj[i, j]:
                A[i, j] = 1.0 / (1 + max(degree[i], degree[j]))
        A[i, i] = 1.0 - A[i].sum()
    return A


def _sinkhorn(A: np.ndarray, n_iter: int = 1000, tol: float = 1e-9) -> np.ndarray:
    A = A.copy()
    for _ in range(n_iter):
        A /= A.sum(axis=1, keepdims=True)
        A /= A.sum(axis=0, keepdims=True)
        if np.max(np.abs(A.sum(axis=1) - 1)) < tol:
            break
    return A


def build_geographic_adjacency(
    method: str = "knn",
    **kwargs
) -> np.ndarray:

    hospitals = kwargs.get('hospitals', None)
    if hospitals is None:
        raise ValueError("hospitals is required for knn, county, and organization topologies")

    n = len(hospitals)
    coords = hospitals[["LATITUDE", "LONGITUDE"]].values

    if method == "complete":
        return np.ones((n, n)) / n

    elif method == "county":
        county = hospitals["COUNTY"].values
        adj = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(n):
                if county[i] == county[j]:
                    adj[i, j] = True
        # Metropolis-Hastings weights
        return _metropolis_hastings_bool(adj)

    elif method == "organization":
        if "ORGANIZATION" not in hospitals.columns:
            raise ValueError(
                "method='organization' requires an ORGANIZATION column; "
                "use load_nyc_hospitals(..., organizations_csv=...)"
            )
        org = hospitals["ORGANIZATION"].astype(str).values
        adj = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(n):
                if org[i] == org[j]:
                    adj[i, j] = True
        return _metropolis_hastings_bool(adj)
    else:  # knn
        k_neighbors = kwargs.get('k_neighbors', 3)
        # Haversine distance in km
        dist = _haversine_matrix(coords)
        adj = np.zeros((n, n), dtype=bool)
        np.fill_diagonal(adj, True)
        for i in range(n):
            nn_idx = np.argsort(dist[i])[1 : k_neighbors + 1]
            adj[i, nn_idx] = True
            adj[nn_idx, i] = True
        return _metropolis_hastings_bool(adj)


def _haversine_matrix(coords: np.ndarray) -> np.ndarray:
    lat = np.radians(coords[:, 0])
    lon = np.radians(coords[:, 1])
    n = len(lat)
    D = np.zeros((n, n))
    for i in range(n):
        dlat = lat - lat[i]
        dlon = lon - lon[i]
        a = np.sin(dlat / 2) ** 2 + np.cos(lat[i]) * np.cos(lat) * np.sin(dlon / 2) ** 2
        D[i] = 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return D


def _metropolis_hastings_bool(adj: np.ndarray) -> np.ndarray:
    n = adj.shape[0]
    degree = adj.sum(axis=1).astype(float)
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j and adj[i, j]:
                A[i, j] = 1.0 / (1.0 + max(degree[i], degree[j]))
        A[i, i] = 1.0 - A[i].sum()
    return A


def spectral_gap(A: np.ndarray) -> float:
    eigvals = np.sort(np.abs(np.linalg.eigvals(A)))[::-1]
    return float(1.0 - eigvals[1]) if len(eigvals) > 1 else 1.0

@dataclass
class DPGWASResult:
    log_beliefs_gm: np.ndarray
    log_beliefs_am: np.ndarray
    selected_gm: np.ndarray
    selected_am: np.ndarray
    pvalues_gm: np.ndarray
    pvalues_am: np.ndarray
    belief_trace: list
    converged_at: int
    clip_c1: float | None = None
    clip_fraction: float = 0.0
    sensitivity: float | None = None


def run_dp_gwas_mle(
    centers_data: list[dict],
    epsilon: float,
    alpha: float = 5e-8,
    beta_power: float = 0.8,
    T: int | None = None,
    K: int = 20,
    topology: str = "complete",
    binary_trait: bool = False,
    track_convergence: bool = True,
    convergence_tol: float = 1e-4,
    seed: int = 0,
    snp_chunk_size: int | None = None,
    convergence_tv_max_snps: int | None = None,
    mode: str = "mle",
    sensitivity_mode: str = "l1_clip",
    clip_c1: float | None = None,
    clip_quantile: float = 0.95,
    debias: bool = True,
    noise_aware_null: bool = True,
    n_null: int = 2_000_000,
    null_seed: int = 0,
    **kwargs
) -> DPGWASResult:
    n_centers = len(centers_data)
    M = centers_data[0]["G_std"].shape[1]
    n_states = 2

    threshold_am = kwargs.get('threshold_am', 0.5)
    threshold_gm = kwargs.get('threshold_gm', 0.5)

    A = make_adjacency(n_centers, topology=topology, seed=seed, add_I=True, **kwargs)

    if T is None:
        slem = 1.0 - spectral_gap(A)
        slem = float(np.clip(slem, 1e-9, 1.0 - 1e-9))
        T = max(50, int(np.ceil(np.log(2.0 / max(float(alpha), 1e-15)) / np.log(1.0 / slem))))
        T = min(T, 500)

    min_ni = min(c["G_std"].shape[0] for c in centers_data)
    pres = [score_stats_precompute(c["y"], binary_trait) for c in centers_data]

    # -----------------------------------------------------------------------
    # Global L1-sensitivity of the released per-SNP score vector d in R^M.
    # V_{jm} = g*_{jm} r_j, so ||V_j||_1 = |r_j| * ||g*_j||_1 (no M x M matrix needed).
    # Clipping every individual to ||V_j||_1 <= C1 makes Delta_1 = 2*C1 deterministic and
    # n-/M-independent, so a single Laplace release of d is pure epsilon-DP; everything
    # downstream (squaring -> Lambda, belief init, p-values) is post-processing.
    # -----------------------------------------------------------------------
    g_l1   = [np.abs(c["G_std"]).sum(axis=1) for c in centers_data]              # ||g*_j||_1
    row_l1 = [np.abs(pres[i]["r"]) * g_l1[i] for i in range(n_centers)]          # ||V_j||_1

    if sensitivity_mode == "l1_clip":
        if clip_c1 is None:
            pooled = np.concatenate(row_l1) if n_centers else np.array([1.0])
            clip_c1_val = max(float(np.quantile(pooled, clip_quantile)), 1e-12)
        else:
            clip_c1_val = float(clip_c1)
        delta = sensitivity_score_l1(clip_c1_val)                                # 2*C1
        factor = [np.minimum(1.0, clip_c1_val / np.maximum(row_l1[i], 1e-12))
                  for i in range(n_centers)]
        clip_fraction = (float(np.mean(np.concatenate(
            [row_l1[i] > clip_c1_val for i in range(n_centers)]))) if n_centers else 0.0)
    elif sensitivity_mode == "legacy":
        clip_c1_val = None
        delta = sensitivity_score_stat(min_ni, binary=binary_trait, n_snps=M, n_centers=n_centers)
        factor = [np.ones(pres[i]["n"]) for i in range(n_centers)]
        clip_fraction = 0.0
    else:
        raise ValueError(f"Unknown sensitivity_mode: {sensitivity_mode!r}")

    # Clipped residual weights, so the clipped raw score is d[:, m] = G_std[:, m]^T (factor*r).
    rweight = [factor[i] * pres[i]["r"] for i in range(n_centers)]
    den = [2.0 * pres[i]["n"] * pres[i]["den_scale"] for i in range(n_centers)]
    noise_scale = 0.0 if not np.isfinite(epsilon) else delta * K * n_states / epsilon

    chunk_size = M if snp_chunk_size is None else int(snp_chunk_size)
    if chunk_size < 1:
        raise ValueError("snp_chunk_size must be >= 1")
    chunk_size = min(chunk_size, M)

    belief_trace: list[float] = []
    converged_at = T * K
    noisy_stat_sum = np.zeros(M, dtype=np.float64)
    gm_accum = np.zeros((M, n_states), dtype=np.float64)
    log_prob_am_merged = np.empty((M, n_states), dtype=np.float64)
    d_clean_full = np.zeros((n_centers, M), dtype=np.float64)   # noiseless clipped scores (for the null)

    for j0 in range(0, M, chunk_size):
        j1 = min(j0 + chunk_size, M)
        sl = slice(j0, j1)
        B = j1 - j0

        # Clipped raw score vector d_i over this SNP block (deterministic; noise added per k).
        d_block = np.stack(
            [centers_data[ic]["G_std"][:, sl].T @ rweight[ic] for ic in range(n_centers)],
            axis=0,
        )
        d_clean_full[:, sl] = d_block

        am_chunk: np.ndarray | None = None
        for k in range(K):
            rng_k = np.random.default_rng(seed * 10000 + k)
            belief_rows = []
            noisy_chunk = np.zeros(B, dtype=np.float64)
            for i in range(n_centers):
                # Single Laplace release of the score vector (L1-sensitivity delta = 2*C1).
                # The statistic Lambda and the belief are BOTH post-processing of this one
                # release -- no second, budget-doubling noise draw on the belief.
                d_noisy = d_block[i]
                if noise_scale > 0.0:
                    d_noisy = d_noisy + rng_k.laplace(0.0, noise_scale, B)
                lam = d_noisy ** 2
                if debias and noise_scale > 0.0:
                    # E[Lap(b)^2] = 2 b^2; subtract it so E[Lambda-tilde] tracks the true Lambda
                    # (otherwise the additive noise inflates every SNP and destroys FDR control).
                    lam = np.maximum(lam - 2.0 * noise_scale ** 2, 0.0)
                lam = lam / den[i]
                noisy_chunk += lam
                belief_rows.append(log_belief_init(lam))

            noisy_stat_sum[sl] += noisy_chunk
            belief_tensor = np.stack(belief_rows, axis=0)

            for t in range(T):
                belief_tensor = _log_linear_update_tensor(belief_tensor, A)

                if track_convergence and k == 0 and j0 == 0:
                    n_tv = B if convergence_tv_max_snps is None else min(
                        B, int(convergence_tv_max_snps)
                    )
                    lbr = belief_tensor[:, :n_tv, 1] - belief_tensor[:, :n_tv, 0]
                    tv = float(np.std(lbr))
                    belief_trace.append(tv)
                    if tv < convergence_tol:
                        converged_at = min(converged_at, t)

            gm_accum[sl] += belief_tensor.mean(axis=0)
            ls_round = logsumexp(belief_tensor, axis=0)
            if am_chunk is None:
                am_chunk = ls_round
            else:
                am_chunk = logsumexp(
                    np.stack([am_chunk, ls_round], axis=0), axis=0
                )

        log_prob_am_merged[sl] = am_chunk

    # -----------------------------------------------------------------------
    # Stage 1: calibrated p-values
    # Without privacy: 2 * sum_i Lambda_i ~ chi2_{n_centers}. With the DP Laplace noise the
    # released statistic carries a squared-Laplace term that is NOT chi2, so that tail is
    # anti-conservative (FDR blows up). When noise is present we instead calibrate against a
    # Monte-Carlo null drawn from the exact mechanism (noise_aware_null_pvalues).
    # -----------------------------------------------------------------------
    agg_stat = noisy_stat_sum / float(K)
    if noise_aware_null and noise_scale > 0.0:
        pvalues, _ = noise_aware_null_pvalues(
            agg_stat, [d_clean_full[i] for i in range(n_centers)], den,
            noise_scale, K, n_centers, debias, n_null=n_null, seed=null_seed,
        )
    else:
        chi2_agg = np.clip(2.0 * agg_stat, 0.0, None)
        pvalues = chi2.sf(chi2_agg, df=n_centers)

    # -----------------------------------------------------------------------
    # Stage 2: GM and AM belief aggregation
    # -----------------------------------------------------------------------
    log_beliefs_gm = gm_accum / float(K)
    lse = logsumexp(log_beliefs_gm, axis=1, keepdims=True)
    log_beliefs_gm = log_beliefs_gm - lse
    lbr_gm = log_beliefs_gm[:, 1] - log_beliefs_gm[:, 0]

    log_prob_am = log_prob_am_merged - np.log(K * n_centers)
    lse2 = logsumexp(log_prob_am, axis=1, keepdims=True)
    log_prob_am = log_prob_am - lse2
    lbr_am = log_prob_am[:, 1] - log_prob_am[:, 0]


    posterior_gm = np.exp(log_beliefs_gm[:, 1])
    posterior_am = np.exp(log_prob_am[:, 1])

    if mode == 'hypothesis_testing':
        # we discard am completely and use gm only
        selected_gm = pvalues < alpha
        selected_am = np.zeros_like(selected_gm)
    elif mode == 'mle':
        selected_am = posterior_am > threshold_am
        selected_gm = posterior_gm > threshold_gm

    return DPGWASResult(
        log_beliefs_gm=lbr_gm,
        log_beliefs_am=lbr_am,
        selected_gm=selected_gm,
        selected_am=selected_am,
        pvalues_gm=pvalues,
        pvalues_am=None,
        belief_trace=belief_trace,
        converged_at=converged_at,
        clip_c1=clip_c1_val,
        clip_fraction=clip_fraction,
        sensitivity=float(delta),
    )

def evaluate_gwas(
    selected: np.ndarray,
    causal_idx: np.ndarray,
    n_snps: int,
    alpha: float = 5e-8,
) -> dict:
    causal_set = set(causal_idx.tolist())
    selected_set = set(np.where(selected)[0].tolist())

    tp = len(causal_set & selected_set)
    fp = len(selected_set - causal_set)
    fn = len(causal_set - selected_set)
    tn = n_snps - tp - fp - fn

    power = tp / max(len(causal_set), 1)
    fdr   = fp / max(len(selected_set), 1)
    fpr   = fp / max(tn + fp, 1)
    f1    = 2 * tp / max(2 * tp + fp + fn, 1)

    return dict(
        power=power, fdr=fdr, fpr=fpr, f1=f1,
        tp=tp, fp=fp, fn=fn, tn=tn,
        n_selected=len(selected_set),
    )


def centralized_gwas(
    centers_data: list[dict],
    alpha: float = 5e-8,
    binary_trait: bool = False,
) -> dict:
    G_all = np.vstack([c["G_std"] for c in centers_data])
    y_all = np.concatenate([c["y"] for c in centers_data])
    causal_idx = centers_data[0]["causal_idx"]
    n_snps = G_all.shape[1]

    log_llr = compute_score_stats(G_all, y_all, binary=binary_trait)
    chi2_stat = np.clip(2.0 * log_llr, 0, None)
    pvalues = chi2.sf(chi2_stat, df=1)
    selected = pvalues < alpha

    metrics = evaluate_gwas(selected, causal_idx, n_snps, alpha)
    return dict(selected=selected, pvalues=pvalues, log_llr=log_llr, **metrics)


def single_center_gwas(
    centers_data: list[dict],
    center_idx: int = 0,
    alpha: float = 5e-8,
    binary_trait: bool = False,
) -> dict:
    c = centers_data[center_idx]
    causal_idx = c["causal_idx"]
    n_snps = c["G_std"].shape[1]

    log_llr = compute_score_stats(c["G_std"], c["y"], binary=binary_trait)
    chi2_stat = np.clip(2.0 * log_llr, 0, None)
    pvalues = chi2.sf(chi2_stat, df=1)
    selected = pvalues < alpha

    metrics = evaluate_gwas(selected, causal_idx, n_snps, alpha)
    return dict(selected=selected, pvalues=pvalues, log_llr=log_llr, **metrics)

def run_rizk_baseline(
    centers_data: list[dict],
    epsilon: float,
    T: int = 200,
    alpha: float = 5e-8,
    binary_trait: bool = False,
    lr: float = 0.01,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    n_centers = len(centers_data)
    M = centers_data[0]["G_std"].shape[1]
    causal_idx = centers_data[0]["causal_idx"]
    n_snps = M

    A = make_adjacency(n_centers, topology="complete", seed=seed)

    # Sensitivity of clipped gradient per SNP: 2 * B_theta * B_x / n_i
    B_theta = 1.0
    B_x = 1.0   # standardised genotypes
    # Noise scale: 2 * B_x * B_theta * T * lr / epsilon (from Rizk et al. composition)
    noise_scale = 2.0 * B_x * B_theta * T * lr / epsilon

    # Initialise: theta_i = 0 for all centers
    theta = np.zeros((n_centers, M))

    for t in range(T):
        grad = np.zeros((n_centers, M))
        for i, cdata in enumerate(centers_data):
            G, y = cdata["G_std"], cdata["y"]
            n_i = G.shape[0]
            y_c = y - y.mean()
            # Gradient of (1/n_i) sum log-likelihood w.r.t. theta_j at current theta_i
            pred = G @ theta[i]
            residual = y_c - pred
            g = (G.T @ residual) / n_i   # (M,)
            # Clip gradient L1 norm
            g_clipped = np.clip(g, -B_theta * B_x, B_theta * B_x)
            noise = rng.laplace(0, noise_scale, size=M)
            grad[i] = g_clipped + noise

        # Consensus + gradient step
        theta = A @ theta + lr * grad

    # Average over centers
    theta_avg = theta.mean(axis=0)   # (M,)
    n_total = sum(c["G_std"].shape[0] for c in centers_data)

    # Approximate p-values via Wald test
    se = noise_scale / np.sqrt(n_total)
    z = theta_avg / max(se, 1e-10)
    pvalues = 2 * norm.sf(np.abs(z))
    selected = pvalues < alpha

    metrics = evaluate_gwas(selected, causal_idx, n_snps, alpha)
    return dict(selected=selected, pvalues=pvalues, theta=theta_avg, **metrics)
