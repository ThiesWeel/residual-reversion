"""Rules for the number of factors k, all computed from the eigenvalues of one window's correlation matrix.

Each rule encodes a different idea of what separates "common" from noise. For a correlation matrix
of N stocks over T days the eigenvalues lam_1 >= lam_2 >= ... sum to N.

  mp_laloux        eigenvalues above the Marchenko-Pastur edge (1 + sqrt(N/T))^2, shrunk by the share
                   of variance in the market mode (Laloux, Cizeau, Bouchaud and Potters 1999). Assumes
                   i.i.d. noise; fat tails and volatility clustering widen the real noise bulk, so it
                   tends to count too many.
  largest_gap      k where the drop lam_k - lam_{k+1} is largest (k >= 2 skips the market gap).
  ahn_horenstein   k maximizing the eigenvalue ratio lam_k / lam_{k+1} (Ahn and Horenstein 2013, ER).
  bai_ng           k minimizing IC_p2(k) = ln V(k) + k (N + T) / (N T) ln min(N, T), with V(k) the mean
                   residual variance after k factors (Bai and Ng 2002).
  onatski          the edge distribution estimator (Onatski 2010): estimates the edge of the noise bulk
                   from the spacing of eigenvalues r_max + 1 .. r_max + 5 and counts the gaps above it.
                   Allows correlated and heteroskedastic noise; tends to miss weak factors.
"""
import numpy as np

from .residuals import mp_edge


def mp_laloux(lam: np.ndarray, n: int, t: int) -> int:
    return int(np.sum(lam > (1.0 - lam[0] / n) * mp_edge(n, t)))


def largest_gap(lam: np.ndarray, k_max: int = 40) -> int:
    gaps = lam[1:k_max] - lam[2:k_max + 1]          # lam_k - lam_{k+1} for k = 2 .. k_max
    return int(np.argmax(gaps)) + 2


def ahn_horenstein(lam: np.ndarray, k_max: int = 40) -> int:
    ratio = lam[:k_max] / np.maximum(lam[1:k_max + 1], 1e-12)
    return int(np.argmax(ratio)) + 1


def bai_ng(lam: np.ndarray, n: int, t: int, k_max: int = 40) -> int:
    ks = np.arange(k_max + 1)
    V = (n - np.r_[0.0, np.cumsum(lam[:k_max])]) / n
    ic = np.log(np.maximum(V, 1e-12)) + ks * (n + t) / (n * t) * np.log(min(n, t))
    return int(np.argmin(ic))


def onatski_detail(lam: np.ndarray, r_max: int = 30, c: float = 2.0, n_pts: int = 5, iters: int = 20):
    """Onatski (2010) edge distribution estimator: (k, delta). lam needs at least r_max + n_pts eigenvalues.

    delta = c |slope| of lam_j .. lam_{j+n_pts-1} on (j-1)^(2/3) .. ; k = the largest i <= r_max with
    lam_i - lam_{i+1} >= delta; j = k + 1; repeat until k is stable. c = 2 and n_pts = 5 are Onatski's
    choices from his simulations, not derived quantities.
    """
    j, r, delta = r_max + 1, 0, np.nan
    gaps = lam[:r_max] - lam[1:r_max + 1]           # lam_i - lam_{i+1}, i = 1 .. r_max
    for _ in range(iters):
        y = lam[j - 1:j - 1 + n_pts]
        x = (j - 1 + np.arange(n_pts)) ** (2.0 / 3.0)
        delta = c * abs(np.polyfit(x, y, 1)[0])
        above = np.flatnonzero(gaps >= delta)
        r = int(above.max()) + 1 if len(above) else 0
        if r + 1 == j:
            break
        j = r + 1
    return r, delta


def onatski(lam: np.ndarray, r_max: int = 30, c: float = 2.0, n_pts: int = 5) -> int:
    """Onatski (2010) edge distribution estimator, with his default tuning."""
    return onatski_detail(lam, r_max, c, n_pts)[0]


def all_counts(lam: np.ndarray, n: int, t: int) -> dict:
    return {"k_mp": mp_laloux(lam, n, t), "k_gap": largest_gap(lam), "k_ah": ahn_horenstein(lam),
            "k_bai_ng": bai_ng(lam, n, t), "k_onatski": onatski(lam)}
