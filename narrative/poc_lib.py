"""Shared pieces for the checks on your proof of concept (PoC); set RR_POC_DIR to its folder.

Your PoC code is used, not rewritten: load_poc_defs takes functions and classes
straight from your files (by parsing them, so that importing your scripts does not run their
logging setup, which would overwrite your log files). Used from your PoC:
  build_ff_portfolio_windows.py  load_rf, load_ff_portfolio_csv, build_log_index,
                                 compute_window_diagnostics, zscore_window
  train_phase3_C.py              Phase3CNN, Phase3Dataset (input channels), the split constants
The weights are your models/best_model_phase3_C.pt.

Additions (all checked against your functions in narrative/test_poc.py):
  diagnostics        compute_window_diagnostics for many windows at once (same numbers)
  beyond             OU against the random walk on the H days after each window, parameters frozen
  honest_label       the label fitted on the first part of a window, scored on the rest (4f)
  cnn_scores         your CNN's score for many raw windows
  split_of           which of your train, validation and test sets a window belonged to
"""
import ast
import os
import logging
import pathlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
POC = pathlib.Path(os.environ.get("RR_POC_DIR", HERE.parents[2] / "poc"))   # the PoC folder (not in this repo)
COINT = HERE.parents[1] / "Cointegration-Algorithm"
FF_DIR = POC / "data" / "train_gen_CNN" / "FF5_portfolios"
FF_FACTORS = COINT / "notebooks" / "F-F_Research_Data_5_Factors_2x3_daily.csv"
WINDOWS = POC / "data" / "train_gen_CNN" / "windows"
BUILD_FF = POC / "data" / "train_gen_CNN" / "build_ff_portfolio_windows.py"
BUILD_STOCK = POC / "data" / "train_gen_CNN" / "build_stock_windows.py"
TRAIN = POC / "train_phase3_C.py"
WEIGHTS = POC / "models" / "best_model_phase3_C.pt"
PRIVATE = HERE.parent / "outputs" / "narrative"           # gitignored
N_WIN, STEP, THRESHOLD = 126, 5, 0.03


def load_poc_defs(path: Path, names=(), consts=()) -> dict:
    """Run only the named top level functions, classes and constant assignments of a PoC file."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(getattr(t, "id", None) in consts for t in node.targets):
            keep.append(node)
    missing = (set(names) | set(consts)) - {getattr(n, "name", None) for n in keep} - \
        {t.id for n in keep if isinstance(n, ast.Assign) for t in n.targets}
    if missing:
        raise KeyError(f"not found in {path.name}: {missing}")
    ns = {"np": np, "pd": pd, "pathlib": pathlib, "log": logging.getLogger("poc")}
    if any(isinstance(n, ast.ClassDef) for n in keep):
        import torch
        import torch.nn as nn
        from torch.utils.data import Dataset
        ns.update(torch=torch, nn=nn, Dataset=Dataset)
    exec(compile(ast.Module(keep, type_ignores=[]), str(path), "exec"), ns)
    return ns


def ff_defs() -> dict:
    return load_poc_defs(BUILD_FF, ["load_rf", "load_ff_portfolio_csv", "build_log_index",
                                    "compute_window_diagnostics", "zscore_window"],
                         ["PHI_CLIP", "CNN_WINDOW", "WINDOW_STEP", "DATE_START"])


def train_defs() -> dict:
    return load_poc_defs(TRAIN, ["Phase3CNN", "Phase3Dataset"],
                         ["TEST_CUTOFF", "THRESHOLD", "CLIP_LO", "CLIP_HI", "SERIES_COLS"])


# ── the window fit, many windows at once ──────────────────────────────────────

def diagnostics(Wm: np.ndarray, phi_clip=(0.01, 0.999)) -> dict:
    """compute_window_diagnostics for every row of Wm (n_windows, n): the same detrend, phi and label.

    Also returns the fitted line (c, slope) and the in-window gain in squared error terms.
    """
    Wm = np.asarray(Wm, dtype=float)
    n = Wm.shape[1]
    Tc = np.arange(n, dtype=float) - (n - 1) / 2.0
    den = np.sum(Tc ** 2)
    c = Wm.mean(1)
    slope = Wm @ Tc / den
    resid = Wm - c[:, None] - slope[:, None] * Tc
    sse = np.sum(resid ** 2, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tstat = np.where(sse > 0, slope / np.sqrt(sse / (n - 2) / den), 0.0)
    zbar = resid.mean(1)
    Y = resid - zbar[:, None]
    y0, y1 = Y[:, :-1], Y[:, 1:]
    d0 = np.sum(y0 ** 2, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi_raw = np.sum(y0 * y1, 1) / d0
    phi = np.clip(phi_raw, *phi_clip)
    e_rw, e_ou = y1 - y0, y1 - phi[:, None] * y0
    mae_rw, mae_ou = np.abs(e_rw).mean(1), np.abs(e_ou).mean(1)
    s2_rw, s2_ou = (e_rw ** 2).mean(1), (e_ou ** 2).mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        label = np.where(mae_rw > 1e-14, (mae_rw - mae_ou) / mae_rw, 0.0)
        label_mse = np.where(s2_rw > 0, (s2_rw - s2_ou) / s2_rw, 0.0)
    ok = np.isfinite(Wm).all(1) & (d0 >= 1e-14)
    return {"c": c, "slope": slope, "zbar": zbar, "trend_tstat": tstat, "phi_raw": phi_raw, "phi": phi,
            "label": label, "label_mse": label_mse, "hit_rate": np.mean(np.abs(y1) < np.abs(y0), 1), "ok": ok}


def beyond(F: np.ndarray, d: dict, n: int) -> dict:
    """OU against the random walk on the days after each window, with the window's parameters frozen.

    F (n_windows, H + 1): the levels Y_{n-1} .. Y_{n-1+H}, i.e. the last level of the window and the H
    levels after it. d: diagnostics() of the windows. H one step forecasts per window.
      label    the PoC label formula on the days after the window: the detrended series with the
               line carried forward, OU (phi Z_k) against the random walk of the detrended series
               (in levels: a random walk with the window's drift). Relative MAE gain.
      d2a      levels, OU around the line frozen at the window end, against Y_{k+1} = Y_k
      d2b      levels, OU around the line carried forward, against Y_{k+1} = Y_k
    For each: rel_mae = (MAE_rw - MAE_ou) / MAE_rw and skill = 1 - sum e_ou^2 / sum e_rw^2.
    """
    F = np.asarray(F, dtype=float)
    H = F.shape[1] - 1
    k = np.arange(n - 1, n + H, dtype=float) - (n - 1) / 2.0
    line = d["c"][:, None] + d["slope"][:, None] * k[None, :] + d["zbar"][:, None]
    phi = d["phi"][:, None]
    out = {}
    Z = F - line
    variants = {
        "label": (Z[:, 1:] - phi * Z[:, :-1], Z[:, 1:] - Z[:, :-1]),
        "d2a": (F[:, 1:] - (line[:, :1] + phi * (F[:, :-1] - line[:, :1])), F[:, 1:] - F[:, :-1]),
        "d2b": (F[:, 1:] - (line[:, 1:] + phi * (F[:, :-1] - line[:, :-1])), F[:, 1:] - F[:, :-1]),
    }
    for name, (e_ou, e_rw) in variants.items():
        m_rw, m_ou = np.abs(e_rw).mean(1), np.abs(e_ou).mean(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"{name}_rel_mae"] = np.where(m_rw > 1e-14, (m_rw - m_ou) / m_rw, np.nan)
            out[f"{name}_skill"] = 1 - (e_ou ** 2).sum(1) / (e_rw ** 2).sum(1)
    return out


def honest_label(Wm: np.ndarray, m: int = 100) -> np.ndarray:
    """4f: fit the PoC detrend and phi on the first m days of each window, then score the one step
    forecasts on the remaining days with the PoC label formula (line carried forward)."""
    d = diagnostics(Wm[:, :m])
    return beyond(Wm[:, m - 1:], d, m)["label_rel_mae"]


def windows_of(X: np.ndarray, n: int = N_WIN, step: int = STEP, H: int = 0):
    """Start indices and the (n + H)-long blocks of a series, as the PoC slides its windows."""
    starts = np.arange(0, len(X) - n + 1, step)
    starts = starts[starts + n + H <= len(X)] if H else starts
    idx = starts[:, None] + np.arange(n + H)[None, :]
    return starts, X[idx]


# ── the CNN ───────────────────────────────────────────────────────────────────

_MODEL = {}


def cnn_inputs(raw: np.ndarray) -> np.ndarray:
    """Your Phase3Dataset input from raw windows: z-scored window, its difference, the difference squared."""
    raw = np.asarray(raw, dtype=float)
    sd = raw.std(1, keepdims=True)
    s = np.where(sd > 1e-12, (raw - raw.mean(1, keepdims=True)) / np.where(sd > 1e-12, sd, 1), 0.0).astype(np.float32)
    dd = np.zeros_like(s)
    dd[:, 1:] = np.diff(s, axis=1)
    return np.stack([s, dd, dd ** 2], axis=1)


def cnn_scores(raw: np.ndarray, batch: int = 4096) -> np.ndarray:
    import torch
    if "m" not in _MODEL:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = train_defs()["Phase3CNN"]()
        model.load_state_dict(torch.load(WEIGHTS, map_location=dev, weights_only=True))
        _MODEL["m"], _MODEL["dev"] = model.to(dev).eval(), dev
    model, dev = _MODEL["m"], _MODEL["dev"]
    X = cnn_inputs(raw)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.from_numpy(X[i:i + batch]).to(dev)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


# ── the PoC split ─────────────────────────────────────────────────────────────

def poc_split_sets():
    """Your train_phase3_C.py split: tickers of both window files in their order, shuffled with seed 42."""
    st = pd.read_parquet(WINDOWS / "stock_windows.parquet", columns=["ticker"]).ticker
    ff = pd.read_parquet(WINDOWS / "ff_portfolio_windows.parquet", columns=["ticker"]).ticker
    tickers = np.array(pd.concat([st, ff], ignore_index=True).unique())
    rng = np.random.default_rng(42)
    rng.shuffle(tickers)
    n = len(tickers)
    return set(tickers[:int(0.8 * n)]), set(tickers[int(0.8 * n):int(0.9 * n)]), set(tickers[int(0.9 * n):])


def split_of(ticker: str, mid: pd.Series, sets, cutoff="2020-01-01") -> np.ndarray:
    """train, val or test as in train_phase3_C.py; unused for windows the PoC left out of all three."""
    tr, va, te = sets
    pre = (pd.to_datetime(mid) < pd.Timestamp(cutoff)).values
    if ticker in tr:
        return np.where(pre, "train", "unused")
    if ticker in va:
        return np.where(pre, "val", "unused")
    return np.where(pre, "unused", "test")


def ff_portfolio_series():
    """Yield (ticker, log index) for each FF portfolio, exactly as your build_ff_portfolio_windows.main."""
    f = ff_defs()
    rf = f["load_rf"](FF_FACTORS)
    for csv in sorted(FF_DIR.glob("*.csv")):
        port = f["load_ff_portfolio_csv"](csv)
        if port.empty:
            continue
        common = port.index.intersection(rf.index)
        port, rfa = port.loc[common], rf.loc[common]
        for col in port.columns:
            s = port[col].dropna()
            if len(s) < 252 + N_WIN + 10:
                continue
            excess = s - rfa.reindex(s.index).fillna(0.0)
            yield f"{csv.stem}__{col.strip()}", f["build_log_index"](excess).dropna()
