"""Multiple-testing helpers shared by the region/GWAS experiment drivers."""

import numpy as np


def bh_reject(pv, q):
    """Benjamini-Hochberg: reject the regions with the largest p-value threshold p_(k) <= (k/m) q."""
    pv = np.asarray(pv); m = len(pv); ps = np.sort(pv)
    ok = np.where(ps <= (np.arange(1, m + 1) / m) * q)[0]
    return (pv <= ps[ok.max()]) if ok.size else np.zeros(m, bool)
