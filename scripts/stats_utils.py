"""Statistical functions used in the paper (same code as in notebooks/03_revision_experiments.ipynb)."""
import numpy as np
from scipy import stats

BOOT_REPS = 999


def nw_auto(n, h):
    """Default number of Newey-West lags."""
    return max(h - 1, int(np.floor(4 * (n / 100) ** (2 / 9))))


def dm_hln(la, lb, h, q=None):
    """Diebold-Mariano test with the small-sample correction of Harvey et al.; a positive statistic favours B."""
    d = la - lb
    n = len(d)
    u = d - d.mean()
    q = nw_auto(n, h) if q is None else max(q, h - 1)
    s = u @ u / n + sum(2 * (1 - k / (q + 1)) * (u[k:] @ u[:-k]) / n for k in range(1, q + 1))
    if not np.isfinite(s) or s <= 1e-20:
        return 0.0, 1.0
    st = d.mean() / np.sqrt(s / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return st, 2 * stats.t.sf(abs(st), n - 1)


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, float)
    adj, running = np.empty(len(p)), 0.0
    for i, j in enumerate(np.argsort(p)):
        running = max(running, (len(p) - i) * p[j])
        adj[j] = min(1.0, running)
    return adj


_COUNTS = {}


def boot_counts(n, block, seed=0):
    """Stationary bootstrap (Politis-Romano). Series of equal length share the resampled indices."""
    if (n, block) not in _COUNTS:
        rng = np.random.default_rng(seed + 7919 * block)
        c = np.zeros((BOOT_REPS, n), np.float32)
        for r in range(BOOT_REPS):
            st = np.nonzero(np.r_[True, rng.random(n - 1) < 1.0 / block])[0]
            ln = np.diff(np.r_[st, n])
            idx = (np.repeat(rng.integers(0, n, len(st)), ln) + np.arange(n) - np.repeat(st, ln)) % n
            c[r] = np.bincount(idx, minlength=n)
        _COUNTS[(n, block)] = c
    return _COUNTS[(n, block)]


def gain(la, lb):
    """Percentage loss reduction of B over A (Eq. 6)."""
    return 100 * (1 - lb.mean() / la.mean())


def boot_ci(la, lb, block=48):
    """95% interval of the gain from the paired stationary bootstrap."""
    c = boot_counts(len(la), block)
    g = 100 * (1 - (c @ lb.astype(np.float32)) / (c @ la.astype(np.float32)))
    return np.percentile(g, [2.5, 97.5])
