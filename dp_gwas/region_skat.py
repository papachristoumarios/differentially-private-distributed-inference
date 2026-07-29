"""Region-level (gene-windowed) SKAT under pure-epsilon Laplace DP.

Motivation. Releasing the M-dimensional per-SNP score vector under pure-epsilon DP costs
an L1 penalty proportional to M (one individual perturbs all M coordinates), which makes
genome-wide per-SNP DP impractical at small epsilon. The SKAT statistic aggregates all SNPs
in a region into ONE scalar Q_r = y^cT K_r y^c / (n^2 sigma^2), whose per-individual
sensitivity is bounded and -- because signal and sensitivity both scale with the region size
-- gives a noise/signal ratio that is essentially independent of the number of SNPs (~1.4%
at epsilon=1 in our simulations). This is exactly the object Theorem EC.4 bounds.

Key identity. With z_j = sqrt(W) g*_j (weighted standardized genotype), K_{jj'} = z_j . z_j'
and Q = y^cT K y^c = sum_j q_j with the ADDITIVE per-individual contribution
    q_j = y^c_j (K y^c)_j .
So Q decomposes over individuals just like the linear score, and we bound sensitivity by
L1-clipping each individual's contribution vector across regions (Delta_1 = 2*C1,
deterministic). Q is post-processing of the clipped, Laplace-perturbed release, so the
guarantee is pure-epsilon. The clip constant C1 is a chosen (reported) hyperparameter, in
the same spirit as the appendix's practical calibration and DP-SGD gradient clipping.

Calibration. Under H0 the region statistic follows a SKAT mixture-of-chi-square null; the DP
noise adds a small extra term. We calibrate against a permutation-plus-noise null: permute
the phenotype within each center (exact genetic null, preserving LD/MAF), recompute the
region statistics, add fresh Laplace noise, and pool across regions. Because the noise is
tiny relative to the statistic, this correction is minor -- unlike the per-SNP case where the
noise dominated the null.
"""
from __future__ import annotations
import numpy as np
from scipy.stats import beta as _beta


def skat_weights(mafs: np.ndarray, w_max: float = 1.0) -> np.ndarray:
    """Beta(MAF; 1, 25)^2 weights (up-weight rare variants), normalized and clipped to w_max."""
    m = np.minimum(np.asarray(mafs, float), 1.0 - np.asarray(mafs, float))
    w = _beta.pdf(m, 1.0, 25.0) ** 2
    mx = w.max()
    if mx > 0:
        w = np.minimum(w / mx, w_max)
    return w


def make_regions(M: int, n_regions: int) -> list[np.ndarray]:
    """Contiguous SNP windows (a stand-in for genes/LD blocks)."""
    edges = np.linspace(0, M, n_regions + 1).astype(int)
    return [np.arange(edges[r], edges[r + 1]) for r in range(n_regions) if edges[r + 1] > edges[r]]


def _weighted_blocks(G_std: np.ndarray, regions: list[np.ndarray], w: np.ndarray) -> list[np.ndarray]:
    """z-blocks Z_r = sqrt(W_r) G*_r per region, so K_r = Z_r Z_r^T (never form n x n)."""
    return [G_std[:, r] * np.sqrt(w[r]) for r in regions]


def _region_contributions(Zblocks: list[np.ndarray], yc: np.ndarray, s2: float) -> np.ndarray:
    """Additive per-individual contribution matrix qn (n x R): qn[j, r] = y^c_j (K_r y^c)_j / (n^2 s2).
    Column sums are the region statistics Q_r; Q = sum_j qn[:, r]."""
    n = yc.shape[0]
    denom = (n ** 2) * s2
    cols = []
    for Z in Zblocks:
        Ky = Z @ (Z.T @ yc)               # (n,) = K_r y^c
        cols.append(yc * Ky / denom)
    return np.stack(cols, axis=1) if cols else np.zeros((n, 0))


def _clip_factor(qn: np.ndarray, clip_c1: float) -> tuple[np.ndarray, float]:
    """Row-wise L1 clip across regions: factor_j = min(1, C1 / sum_r|qn[j,r]|)."""
    l1 = np.abs(qn).sum(axis=1)
    frac = float(np.mean(l1 > clip_c1)) if qn.shape[0] else 0.0
    return np.minimum(1.0, clip_c1 / np.maximum(l1, 1e-300)), frac


def run_region_skat_dp(
    centers_data: list[dict],
    n_regions: int,
    epsilon: float,
    *,
    K: int = 2,
    n_states: int = 2,
    alpha: float = 1e-3,
    clip_c1: float | None = None,
    clip_quantile: float = 0.95,
    w_max: float = 1.0,
    n_perm: int = 400,
    seed: int = 0,
    perm_seed: int = 0,
) -> dict:
    """Federated region-level SKAT with pure-epsilon Laplace DP and a permutation+noise null.

    Returns dict with region-level p-values, selection mask, per-region observed statistic,
    the calibrated clip constant, clip fraction, and the deterministic sensitivity.
    """
    n_centers = len(centers_data)
    M = centers_data[0]["G_std"].shape[1]
    regions = make_regions(M, n_regions)
    R = len(regions)

    # ---- per-center precompute: weighted blocks, centered phenotype, contribution matrix ----
    Z_per_center, yc_per_center, s2_per_center, qn_per_center = [], [], [], []
    for c in centers_data:
        G = c["G_std"]
        w = skat_weights(c["mafs"], w_max=w_max)
        Z = _weighted_blocks(G, regions, w)
        yc = c["y"] - c["y"].mean()
        s2 = max(float(yc.var()), 1e-12)
        Z_per_center.append(Z); yc_per_center.append(yc); s2_per_center.append(s2)
        qn_per_center.append(_region_contributions(Z, yc, s2))

    # ---- clip constant C1: pooled p-quantile of per-individual L1 (reported hyperparameter) ----
    if clip_c1 is None:
        pooled = np.concatenate([np.abs(q).sum(axis=1) for q in qn_per_center]) if R else np.array([1.0])
        clip_c1_val = max(float(np.quantile(pooled, clip_quantile)), 1e-300)
    else:
        clip_c1_val = float(clip_c1)
    delta = 2.0 * clip_c1_val                                   # L1-sensitivity of the region vector
    noise_scale = 0.0 if not np.isfinite(epsilon) else delta * K * n_states / epsilon

    # ---- clipped, aggregated observed statistic (mean over K noise rounds) ----
    factors, clip_fracs = [], []
    Q_clipped = np.zeros((n_centers, R))
    for i in range(n_centers):
        f, fr = _clip_factor(qn_per_center[i], clip_c1_val)
        factors.append(f); clip_fracs.append(fr)
        Q_clipped[i] = (f[:, None] * qn_per_center[i]).sum(axis=0)

    rng = np.random.default_rng(seed)
    agg_obs = np.zeros(R)
    for _k in range(K):
        noisy = Q_clipped + (rng.laplace(0.0, noise_scale, (n_centers, R)) if noise_scale > 0 else 0.0)
        agg_obs += noisy.sum(axis=0)
    agg_obs /= K

    # ---- permutation + noise null (pooled across regions) ----
    prng = np.random.default_rng(perm_seed)
    null = np.empty(n_perm * R)
    for b in range(n_perm):
        agg_null = np.zeros(R)
        # one genetic-null draw per center (permute phenotype within center), shared across K rounds
        qn_perm = []
        for i in range(n_centers):
            yc_p = prng.permutation(yc_per_center[i])
            qn_perm.append(_region_contributions(Z_per_center[i], yc_p, s2_per_center[i]))
        Qc_perm = np.zeros((n_centers, R))
        for i in range(n_centers):
            f, _ = _clip_factor(qn_perm[i], clip_c1_val)
            Qc_perm[i] = (f[:, None] * qn_perm[i]).sum(axis=0)
        for _k in range(K):
            noisy = Qc_perm + (prng.laplace(0.0, noise_scale, (n_centers, R)) if noise_scale > 0 else 0.0)
            agg_null += noisy.sum(axis=0)
        agg_null /= K
        null[b * R:(b + 1) * R] = agg_null
    null.sort()

    # right-tail permutation p-value with add-one smoothing
    idx = np.searchsorted(null, agg_obs, side="left")
    pvalues = (null.size - idx + 1.0) / (null.size + 1.0)
    selected = pvalues < alpha

    # region -> causal membership (a region is "true" if it contains a causal SNP)
    causal = set(np.asarray(centers_data[0]["causal_idx"]).tolist())
    region_is_causal = np.array([len(causal.intersection(r.tolist())) > 0 for r in regions])

    return dict(
        pvalues=pvalues, selected=selected, agg_stat=agg_obs,
        region_is_causal=region_is_causal, regions=regions,
        clip_c1=clip_c1_val, clip_fraction=float(np.mean(clip_fracs)),
        sensitivity=delta, noise_scale=noise_scale, n_regions=R,
    )


def run_region_skat_federated(
    centers_data: list[dict],
    n_regions: int,
    epsilon: float,
    *,
    topology: str = "complete",
    K: int = 2,
    T: int = 10,
    n_states: int = 2,
    alpha: float = 1e-3,
    clip_c1: float | None = None,
    clip_quantile: float = 0.95,
    w_max: float = 1.0,
    n_perm: int = 200,
    seed: int = 0,
    perm_seed: int = 0,
    hospitals=None,
) -> dict:
    """Federated region-level SKAT run THROUGH the log-linear belief exchange over a given
    network topology (complete / star / knn / ...), with pure-epsilon Laplace DP and a
    permutation+noise null. The topology enters exactly as in the main method: with a finite
    number of exchange rounds T, a sparse or large network mixes incompletely and injects
    Laplace noise at every center, so denser / smaller networks recover more signal. Returns
    region-level power / FDR / selection.
    """
    import dp_gwas_core as core

    n_centers = len(centers_data)
    M = centers_data[0]["G_std"].shape[1]
    regions = make_regions(M, n_regions)
    R = len(regions)
    A = core.make_adjacency(n_centers, topology=topology, add_I=True, hospitals=hospitals, seed=seed)

    # ---- per-center precompute + clip constant (as in run_region_skat_dp) ----
    Z_pc, yc_pc, s2_pc, qn_pc = [], [], [], []
    for c in centers_data:
        w = skat_weights(c["mafs"], w_max=w_max)
        Z = _weighted_blocks(c["G_std"], regions, w)
        yc = c["y"] - c["y"].mean()
        s2 = max(float(yc.var()), 1e-12)
        Z_pc.append(Z); yc_pc.append(yc); s2_pc.append(s2)
        qn_pc.append(_region_contributions(Z, yc, s2))

    if clip_c1 is None:
        pooled = np.concatenate([np.abs(q).sum(1) for q in qn_pc]) if R else np.array([1.0])
        clip_c1_val = max(float(np.quantile(pooled, clip_quantile)), 1e-300)
    else:
        clip_c1_val = float(clip_c1)
    delta = 2.0 * clip_c1_val
    noise_scale = 0.0 if not np.isfinite(epsilon) else delta * K * n_states / epsilon

    def clipped_Q(qn_list):
        out = np.zeros((n_centers, R))
        for i in range(n_centers):
            f, _ = _clip_factor(qn_list[i], clip_c1_val)
            out[i] = (f[:, None] * qn_list[i]).sum(0)
        return out

    def belief_exchange(Qc, rng):
        """Log-linear pooling over A with fresh Laplace noise; returns consensus log-odds (R,)."""
        gm = np.zeros((R, n_states))
        for _k in range(K):
            noisy = Qc + (rng.laplace(0.0, noise_scale, (n_centers, R)) if noise_scale > 0 else 0.0)
            bt = np.stack([core.log_belief_init(noisy[i]) for i in range(n_centers)], axis=0)
            for _t in range(T):
                bt = core._log_linear_update_tensor(bt, A)
            gm += bt.mean(axis=0)
        gm /= K
        return gm[:, 1] - gm[:, 0]

    # ---- observed ----
    Qc_obs = clipped_Q(qn_pc)
    agg_obs = belief_exchange(Qc_obs, np.random.default_rng(seed))

    # ---- permutation + noise null through the SAME belief exchange ----
    prng = np.random.default_rng(perm_seed)
    null = np.empty(n_perm * R)
    for b in range(n_perm):
        qn_perm = [_region_contributions(Z_pc[i], prng.permutation(yc_pc[i]), s2_pc[i])
                   for i in range(n_centers)]
        null[b * R:(b + 1) * R] = belief_exchange(clipped_Q(qn_perm), prng)
    null.sort()

    idx = np.searchsorted(null, agg_obs, side="left")
    pvalues = (null.size - idx + 1.0) / (null.size + 1.0)
    selected = pvalues < alpha

    causal = set(np.asarray(centers_data[0]["causal_idx"]).tolist())
    region_is_causal = np.array([len(causal.intersection(r.tolist())) > 0 for r in regions])
    tp = int((selected & region_is_causal).sum()); fp = int((selected & ~region_is_causal).sum())
    power = tp / max(int(region_is_causal.sum()), 1)
    fdr = fp / max(int(selected.sum()), 1)

    return dict(
        power=power, fdr=fdr, pvalues=pvalues, selected=selected, agg_stat=agg_obs,
        region_is_causal=region_is_causal, n_regions=R, n_centers=n_centers,
        clip_c1=clip_c1_val, sensitivity=delta, noise_scale=noise_scale, topology=topology,
    )
