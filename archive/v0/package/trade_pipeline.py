"""Shared setup for the trade studies: trades on the Jensen-corrected index plus entry features."""
from .config import CFG
from .data import load_ohlcv, load_vix
from .dataset import build_residuals
from .trade_features import entry_features
from .trades import build_trades, jensen_corrected


def trade_table(W=60, entry=1.5, exit=0.5, cap=60, cfg=CFG):
    res = build_residuals(cfg)
    Yc = jensen_corrected(res)
    tr = build_trades(Yc, W=W, entry=entry, exit=exit, cap=cap).reset_index(drop=True)
    F = entry_features(tr, Yc, res, load_ohlcv(list(Yc.columns), Yc.index), load_vix(Yc.index), W, cfg)
    tr["ret"] = tr["ret_vol_frozen"]
    tr["win"] = tr["win_frozen"]
    return tr, F
