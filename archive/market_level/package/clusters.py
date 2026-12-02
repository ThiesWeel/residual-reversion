"""Correlation clusters filtered against the random-matrix noise edge (MacMahon and Garlaschelli style).

The top eigenvector is the market mode. The group modes are the eigenvectors 2 .. k_rmt, those
above the Laloux-corrected Marchenko-Pastur edge; the rest is treated as noise. Stocks are
clustered by k-means on their rows of the group eigenvectors (normalized to unit length), with
as many clusters as group modes.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .factor_residuals import WindowFit, fit_window
from .residuals import mp_edge
from .universe import Panel


def n_group_modes(fit: WindowFit, window: int) -> int:
    edge = (1.0 - fit.lam[0] / len(fit.core)) * mp_edge(len(fit.core), window)
    return max(2, int(np.sum(fit.lam > edge)) - 1)


def cluster_window(fit: WindowFit, window: int, seed: int = 0) -> np.ndarray:
    """Cluster label per core stock; fit.V must hold at least n_group_modes + 1 eigenvectors."""
    n = n_group_modes(fit, window)
    emb = fit.V[:, 1:n + 1]
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    return KMeans(n, n_init=4, random_state=seed).fit_predict(emb)


def monthly_clusters(panel: Panel, window: int = 252, seed: int = 0) -> np.ndarray:
    """Labels (T, N), refitted on the first trading day of each month from the window before it and
    kept for the month. Stocks outside that month's core get -1."""
    x = panel.ret.values - panel.rf.values[:, None]
    elig = panel.eligible.values
    T, N = x.shape
    finite = np.isfinite(x)
    counts = np.vstack([np.zeros(N, dtype=int), np.cumsum(finite, axis=0)])
    labels = np.full((T, N), -1, dtype=np.int16)
    month_start = np.r_[True, panel.ret.index.month[1:] != panel.ret.index.month[:-1]]
    current = np.full(N, -1, dtype=np.int16)
    for t in range(window, T):
        if month_start[t]:
            core = np.flatnonzero(elig[t] & (counts[t] - counts[t - window] == window))
            fit = fit_window(x[t - window:t], core, 60)
            current[:] = -1
            current[core] = cluster_window(fit, window, seed)
        labels[t] = current
    return labels
