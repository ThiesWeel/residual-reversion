"""The proof-of-concept CNN (repo proposalPoC, Phase 3-C) used as a window selector.

Input: the 126-day window of the residual index, Z-scored with its own mean and std,
as three channels (level, increment, squared increment), exactly as in
build_stock_windows.py / train_phase3_C.py. Output: predicted in-window relative
MAE improvement of OU over RW; the PoC called a window admissible above 0.03.

The CNN was trained on FF5 residuals of overlapping stocks, with windows centred
before 2020-01-01 for 80% of tickers. `cnn_split` reconstructs which tickers were in
its train, val and test sets so evaluations can be restricted to unseen data.
"""
from pathlib import Path

import numpy as np
import os
import pandas as pd
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view

POC = Path(os.environ.get("POC_DIR", "never_give_up"))  # set POC_DIR to the proof of concept folder
WEIGHTS = POC / "models" / "best_model_phase3_C.pt"
CNN_WINDOW = 126
THRESHOLD = 0.03
TRAIN_CUTOFF = pd.Timestamp("2020-01-01")  # window_mid cutoff used in training


class Phase3CNN(nn.Module):
    """Identical to train_phase3_C.py."""

    def __init__(self):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=4, padding="same"), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=8, padding="same"), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=16, padding="same"), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=8, padding="same", dilation=2), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.head(self.pool(self.convs(x))).squeeze(-1)


def load_model(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = Phase3CNN()
    model.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True))
    return model.to(device).eval(), device


def to_input(windows: np.ndarray) -> np.ndarray:
    """(n, 126) raw windows -> (n, 3, 126) CNN input, as in the PoC."""
    sd = windows.std(1, keepdims=True)
    s = ((windows - windows.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1.0)).astype(np.float32)
    d = np.zeros_like(s)
    d[:, 1:] = np.diff(s, axis=1)
    return np.stack([s, d, d ** 2], axis=1)


@torch.no_grad()
def score_series(model, device, Y: np.ndarray, batch: int = 4096) -> np.ndarray:
    """CNN score for the window ending at every t (NaN where the window is incomplete)."""
    T = len(Y)
    out = np.full(T, np.nan, dtype=np.float32)
    if T < CNN_WINDOW:
        return out
    win = sliding_window_view(Y, CNN_WINDOW)
    ok = np.isfinite(win).all(1)
    idx = np.arange(CNN_WINDOW - 1, T)[ok]
    X = to_input(win[ok])
    preds = []
    for k in range(0, len(X), batch):
        preds.append(model(torch.from_numpy(X[k:k + batch]).to(device)).cpu().numpy())
    out[idx] = np.concatenate(preds) if preds else []
    return out


def cnn_split() -> dict:
    """Reconstruct the PoC ticker split (same files, same order, rng 42)."""
    w = POC / "data" / "train_gen_CNN" / "windows"
    tickers = pd.concat([pd.read_parquet(w / "stock_windows.parquet", columns=["ticker"]),
                         pd.read_parquet(w / "ff_portfolio_windows.parquet", columns=["ticker"])],
                        ignore_index=True)["ticker"].unique()
    tickers = np.array(tickers)
    np.random.default_rng(42).shuffle(tickers)
    n = len(tickers)
    return {"train": set(tickers[:int(0.8 * n)]), "val": set(tickers[int(0.8 * n):int(0.9 * n)]),
            "test": set(tickers[int(0.9 * n):])}
