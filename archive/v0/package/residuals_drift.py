"""v0: PCA subspace drift features, used only by the archived judge features. Was in residuals.py."""
import numpy as np
import pandas as pd


def subspace_drift(V: np.ndarray, lag: int) -> pd.DataFrame:
    """Projector drift ||P_t - P_{t-lag}||_F and the largest principal angle (degrees).

    Uses ||P_a - P_b||_F^2 = 2k - 2 ||V_a^T V_b||_F^2 and cos(theta_max) = smallest
    singular value of V_a^T V_b, so P itself is never formed.
    """
    T, _, k = V.shape
    drift = np.full(T, np.nan)
    angle = np.full(T, np.nan)
    for t in range(lag, T):
        if np.isnan(V[t - lag, 0, 0]) or np.isnan(V[t, 0, 0]):
            continue
        M = V[t].astype(float).T @ V[t - lag].astype(float)
        drift[t] = np.sqrt(max(2 * k - 2 * np.sum(M ** 2), 0.0))
        sv = np.linalg.svd(M, compute_uv=False)
        angle[t] = np.degrees(np.arccos(np.clip(sv.min(), -1.0, 1.0)))
    return pd.DataFrame({f"proj_drift_{lag}": drift, f"max_angle_{lag}": angle})


def loading_drift(V: np.ndarray, lag: int) -> np.ndarray:
    """Per-stock ||(P_t - P_{t-lag}) e_i||, the change in how stock i is projected."""
    T, N, _ = V.shape
    out = np.full((T, N), np.nan)
    for t in range(lag, T):
        if np.isnan(V[t - lag, 0, 0]) or np.isnan(V[t, 0, 0]):
            continue
        A, B = V[t].astype(float), V[t - lag].astype(float)
        M = A.T @ B
        sq = (A ** 2).sum(1) + (B ** 2).sum(1) - 2 * np.einsum("ik,kl,il->i", A, M, B)
        out[t] = np.sqrt(np.maximum(sq, 0.0))
    return out
