"""Region-level SKAT under pure-epsilon Laplace DP: the mechanism of Theorem EC.5.

Center i holds standardised genotypes G*_i (n_i x M) and a phenotype y_i. Three quantities are
FIXED before the data are seen, so that the contribution of an individual depends on nobody else:

  * genotypes are standardised with reference allele frequencies from a public panel
    (dp_gwas_core.simulate_msprime_gwas_data(n_reference=...)), not with the cohort's own;
  * the phenotype is centred and scaled with reference values,  y^c_ij = (y_ij - mu_ref) / sigma_ref;
  * the SKAT weights W = diag(w_m), w_m = Beta(MAF_m; 1, 25)^2, use the panel's MAFs.

The weighted score vector of center i then decomposes over its individuals,

    u_i = W^{1/2} G*_i^T y^c_i = sum_j v_j,      v_j = y^c_ij * W^{1/2} g*_ij  (depends on j only),

and the private release is

    u_i^priv = sum_j v_j * min(1, C1 / ||v_j||_1) + eta,     eta_m ~ Lap(2 C1 K / eps) i.i.d.

Replacing one individual changes exactly one clipped term, so the L1-sensitivity of the clipped
sum is 2 C1 and the Laplace mechanism at this scale is (eps/K)-DP per round, eps-DP over the K
rounds of fresh noise. The region statistics Q_ir = ||u_i^priv[region r]||^2 (minus the
known expectation of the noise term, a public constant) and everything downstream -- the log-linear
belief exchange, the permutation null, Benjamini-Hochberg selection -- are post-processing.

C1 is a hyperparameter fixed in advance: the drivers calibrate it on an independent pilot
simulation (`pilot_clip_constant`), never on the data being released, and report it.
"""
from __future__ import annotations
import numpy as np
from scipy.special import logsumexp
from scipy.stats import beta as _beta


def skat_weights(mafs: np.ndarray, w_max: float = 1.0) -> np.ndarray:
    """Beta(MAF; 1, 25)^2 weights (up-weight rare variants), normalised and clipped to w_max."""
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


def region_starts(regions: list[np.ndarray]) -> np.ndarray:
    """First column of every (contiguous, ordered) region, for np.add.reduceat."""
    starts = np.array([int(r[0]) for r in regions])
    assert all(np.array_equal(r, np.arange(r[0], r[-1] + 1)) for r in regions), "regions must be contiguous"
    assert np.all(np.diff(starts) > 0), "regions must be ordered"
    return starts


# ---------------------------------------------------------------- per-individual contributions
def weighted_genotypes(G_std: np.ndarray, w: np.ndarray) -> np.ndarray:
    """W^{1/2} G*: row j is W^{1/2} g*_j."""
    return G_std * np.sqrt(w)


def contribution_norms(Zw: np.ndarray) -> np.ndarray:
    """||W^{1/2} g*_j||_1 for every individual, so that ||v_j||_1 = |y^c_j| * contribution_norms[j]."""
    return np.abs(Zw).sum(axis=1)


def clip_factors(yc: np.ndarray, g1: np.ndarray, clip_c1: float) -> np.ndarray:
    """min(1, C1 / ||v_j||_1) with ||v_j||_1 = |y^c_j| * ||W^{1/2} g*_j||_1."""
    return np.minimum(1.0, clip_c1 / np.maximum(np.abs(yc) * g1, 1e-300))


def clipped_score_vector(Zw: np.ndarray, yc: np.ndarray, g1: np.ndarray, clip_c1: float) -> tuple[np.ndarray, float]:
    """u~_i = sum_j v_j min(1, C1/||v_j||_1)  (M,), and the fraction of individuals that were clipped."""
    f = clip_factors(yc, g1, clip_c1)
    return Zw.T @ (f * yc), float(np.mean(f < 1.0))


def pilot_clip_constant(Zw: np.ndarray, yc: np.ndarray, quantile: float = 0.95) -> float:
    """C1 = the `quantile` of ||v_j||_1 over an INDEPENDENT pilot cohort (never the released data)."""
    return max(float(np.quantile(np.abs(yc) * contribution_norms(Zw), quantile)), 1e-300)


# ---------------------------------------------------------------- the Laplace release
def sensitivity(clip_c1: float) -> float:
    """L1-sensitivity of the clipped score vector: two clipped terms change, each of L1 norm <= C1."""
    return 2.0 * clip_c1


def noise_scale(clip_c1: float, K: int, epsilon: float) -> float:
    """Laplace scale 2 C1 K / eps per coordinate and per round (eps-DP over the K rounds); 0 if eps = inf."""
    return 0.0 if not np.isfinite(epsilon) else sensitivity(clip_c1) * K / epsilon


def noisy_release(U_clipped: np.ndarray, scale: float, rng: np.random.Generator) -> np.ndarray:
    """u^priv = u~ + Lap(scale) i.i.d. per coordinate, for any leading batch shape (..., M)."""
    return U_clipped if scale <= 0 else U_clipped + rng.laplace(0.0, scale, U_clipped.shape)


def region_statistics(U_priv: np.ndarray, starts: np.ndarray, scale: float, debias: bool = True) -> np.ndarray:
    """Q_ir = ||u_i^priv[r]||^2 for U_priv of shape (..., n_centers, M) -> (..., n_centers, R): the
    region's SKAT quadratic form, which is the center's log-likelihood-ratio statistic (the paper's
    Lambda_i with theta_max = sigma_ref = 1) and therefore grows with the center's sample size, so
    that the equal-weight consensus of the belief exchange pools centers by their evidence. With
    debias=True the expectation of the noise term, 2 scale^2 |r| (a public constant), is subtracted;
    this is post-processing and leaves the privacy guarantee untouched."""
    M = U_priv.shape[-1]
    Q = np.add.reduceat(U_priv ** 2, starts, axis=-1)
    if debias and scale > 0:
        sizes = np.diff(np.append(starts, M))
        Q = Q - 2.0 * scale ** 2 * sizes
    return Q


# ---------------------------------------------------------------- post-processing: belief exchange
def log_belief_init(Q: np.ndarray) -> np.ndarray:
    """Two-state log-beliefs (null, causal) from log-likelihood ratios Q of any shape -> (..., 2)."""
    lb = np.stack([np.zeros_like(Q), Q], axis=-1)
    return lb - logsumexp(lb, axis=-1, keepdims=True)


def log_linear_update(lb: np.ndarray, A: np.ndarray) -> np.ndarray:
    """One log-linear (geometric-average) exchange over A for log-beliefs of shape (..., n, R, 2),
    applied to every leading batch element. Unlike dp_gwas_core._log_linear_update_tensor this does
    not clip the log-beliefs at +-700: the log-sum-exp normalisation is overflow-safe, and a clip
    would saturate the log-odds of centers with large statistics, turning them into a sign."""
    raw = np.tensordot(lb, A, axes=([-3], [1]))           # (..., R, 2, n)
    raw = np.moveaxis(raw, -1, -3)                         # (..., n, R, 2)
    return raw - logsumexp(raw, axis=-1, keepdims=True)


def log_odds_after_exchange(Q: np.ndarray, A: np.ndarray, T: int) -> np.ndarray:
    """Every center's log-odds (causal vs null) after T exchanges over A, for Q of shape (..., n, R)."""
    lb = log_belief_init(Q)
    for _ in range(T):
        lb = log_linear_update(lb, A)
    return lb[..., 1] - lb[..., 0]


# ---------------------------------------------------------------- post-processing: calibration
def studentized_pvals(stat: np.ndarray, null: np.ndarray) -> np.ndarray:
    """Right-tail permutation p-values of the R region statistics `stat` (R,) against `null` (B, R).
    Each region is first standardised by the mean and standard deviation of its own permutation
    null, and the standardised null values are then pooled across regions, so that the pooled
    reference has the resolution of B*R draws without being dominated by the regions with the
    widest null spread (the spread varies across regions with their allele-frequency spectrum).
    Add-one smoothing; all of this is post-processing of the released statistics."""
    mu, sd = null.mean(axis=0), null.std(axis=0) + 1e-12
    z, zn = (stat - mu) / sd, np.sort(((null - mu) / sd).ravel())
    return (zn.size - np.searchsorted(zn, z, side="left") + 1.0) / (zn.size + 1.0)
