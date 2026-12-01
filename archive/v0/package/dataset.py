"""Assemble (date, ticker) rows with features, the judgement J and the split label."""
import numpy as np
import pandas as pd

from .config import CFG, OUT_DIR, Config
from .data import load_prices, load_rf, simple_returns
from .features import window_features
from .ou import judgement
from .residuals import ResidualResult, loading_drift, rolling_pca_residuals, subspace_drift


def build_residuals(cfg: Config = CFG, cache: bool = True) -> ResidualResult:
    path = OUT_DIR / f"residuals_L{cfg.pca_window}_k{cfg.k}.pkl"
    if cache and path.exists():
        return pd.read_pickle(path)
    prices = load_prices(cfg)
    ret = simple_returns(prices)
    rf = load_rf(ret.index)
    res = rolling_pca_residuals(ret, rf, cfg.pca_window, cfg.k)
    if cache:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(res, path)
    return res


def assign_split(dates: pd.DatetimeIndex, t_pos: np.ndarray, h: int, cfg: Config = CFG) -> np.ndarray:
    """Split by date; a row is embargoed if its target window t+1..t+h crosses a boundary."""
    end_pos = np.minimum(t_pos + h, len(dates) - 1)
    d0, d1 = dates[t_pos], dates[end_pos]
    tr, va = pd.Timestamp(cfg.train_end), pd.Timestamp(cfg.val_end)
    split = np.full(len(t_pos), "embargo", dtype=object)
    split[d1 <= tr] = "train"
    split[(d0 > tr) & (d1 <= va)] = "val"
    split[d0 > va] = "test"
    return split


def build_window_table(res: ResidualResult, W: int, horizons, cfg: Config = CFG) -> dict:
    """Return {h: DataFrame} for one fit window W."""
    dates, tickers = res.Y.index, res.Y.columns
    T = len(dates)
    market = res.market.copy()
    for lag, tag in ((1, "1"), (W, "W")):
        sd = subspace_drift(res.V, lag)
        market[f"proj_drift_{tag}"] = sd[f"proj_drift_{lag}"].values
        market[f"max_angle_{tag}"] = sd[f"max_angle_{lag}"].values
    ld = loading_drift(res.V, W)

    per_h = {h: [] for h in horizons}
    for i, tk in enumerate(tickers):
        Y = res.Y[tk].values
        feats = window_features(Y, res.excess[tk].values, res.dY[tk].values, W, cfg)
        feats["r2_factor"] = res.r2[tk].values
        feats["loading_drift_W"] = ld[:, i]
        base = pd.DataFrame(feats)
        for c in market.columns:
            base[c] = market[c].values
        for h in horizons:
            J, mse_ratio, inv = judgement(Y, W, h)
            df = base.copy()
            df["J_last"] = np.r_[np.full(h, np.nan), J[:-h]]
            df["J"], df["mse_ratio"], df["J_invalid"] = J, mse_ratio, inv
            df["t_pos"] = np.arange(T)
            df = df[np.isfinite(df["J"]) & np.isfinite(df["b_hat"])]
            df.insert(0, "ticker", tk)
            df.insert(0, "date", dates[df["t_pos"].values])
            per_h[h].append(df)

    out = {}
    for h, parts in per_h.items():
        df = pd.concat(parts, ignore_index=True)
        df["J_per_day"] = df["J"] / h
        df["y_bin"] = (df["J"] > 0).astype(int)
        df["split"] = assign_split(dates, df["t_pos"].values, h, cfg)
        float_cols = df.select_dtypes("float64").columns
        df[float_cols] = df[float_cols].astype("float32")
        out[h] = df
    return out


def build_all(cfg: Config = CFG, save: bool = True) -> dict:
    res = build_residuals(cfg)
    tables = {}
    for W in cfg.windows:
        for h, df in build_window_table(res, W, cfg.horizons, cfg).items():
            tables[(W, h)] = df
            if save:
                df.to_parquet(OUT_DIR / f"dataset_W{W}_h{h}.parquet", index=False)
    return tables


def load_table(W: int, h: int) -> pd.DataFrame:
    return pd.read_parquet(OUT_DIR / f"dataset_W{W}_h{h}.parquet")
