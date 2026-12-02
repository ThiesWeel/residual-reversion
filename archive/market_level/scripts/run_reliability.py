"""Reliability of reversion as a latent state, a smoothed training target, and cost-aware trading.

1. Monthly reversal labels L (docs/label_definitions.md) with their noise variances, for the whole
   universe (market) and each of the 12 FF12 industries (fixed membership, so each has a history).
2. A state-space model per series (residual_reversion/reliability.py) with the noise variance known month by
   month, parameters fitted on 2000 to 2014. Filter: causal, a predictor. Smoother: uses later
   months too, a training target S only.
   (A version on the daily scores was tried first and rejected: it fitted a fast AR(1) with no
   slow part at market level, so its smoothed target equalled the raw label.)
3. Models trained on L or on S, all scored on the raw L of the next month: out-of-sample R^2
   against the training mean, 12-month block bootstrap intervals.
4. Trading the one-group PCA-residual reversal book. Turnover variants (holding period, deviation
   threshold) are chosen on 2000 to 2014 by net Sharpe and judged on 2015 onwards. Then a month-level
   gate on the chosen variant: trade only when the predicted gross return exceeds the average
   monthly cost (both mapped on training months); switching costs 10 bp extra.
Writes outputs/crsp/reliability_*.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from residual_reversion.config import OUT_DIR
from residual_reversion.data import load_vix
from residual_reversion.decorrelation import chosen_k
from residual_reversion.labels import MIN_GROUP, stock_reversal_terms
from residual_reversion.reliability import fit, kalman
from residual_reversion.reversal import backtest, summarize
from residual_reversion.universe import FF12_NAMES, load_panel

rng = np.random.default_rng(0)
TRAIN_END, VAL_END = pd.Period("2014-12", "M"), pd.Period("2018-12", "M")
panel = load_panel()
K = chosen_k()
res = pd.read_pickle(OUT_DIR / f"residuals_daily_k{K}.pkl")
dY, spec = res["dY"], res["spectrum"]
first = dY.index.searchsorted(pd.Timestamp("2000-01-01"))
dates = dY.index[first:]
D = dY.values[first:].astype(float)
E = panel.eligible.values[first:]
IND = panel.industry[first:].astype(np.int16)
month = dates.to_period("M")

# 1. daily scores, then monthly labels with their noise variance
t_mkt = stock_reversal_terms(D, E, np.zeros(D.shape, dtype=np.int16))
t_ind = stock_reversal_terms(D, E, IND)


def group_mean(T, mask):
    X = np.where(mask & np.isfinite(T), T, np.nan)
    n = np.isfinite(X).sum(1)
    with np.errstate(invalid="ignore"):
        return np.where(n >= MIN_GROUP, np.nansum(X, 1) / np.maximum(n, 1), np.nan)


daily = {"market": group_mean(t_mkt, np.ones(D.shape, bool))}
for g, name in enumerate(FF12_NAMES):
    daily[name] = group_mean(t_ind, IND == g)
labels = {}
for name, rho in daily.items():
    s = pd.Series(rho, dates).groupby(month)
    lab = pd.DataFrame({"L": s.mean(), "noise_var": s.var() / s.count(), "n": s.count()})
    labels[name] = lab[lab.n >= 10]
print("labels done", flush=True)

# 2. monthly state-space model per series, fitted on training months
params, states = {}, {}
for name, lab in labels.items():
    lab = lab.reindex(pd.period_range(lab.index.min(), lab.index.max(), freq="M"))
    y, r = lab.L.values, lab.noise_var.values
    tr = lab.index <= TRAIN_END
    p = fit(y[tr], r_known=r[tr])
    a_f, p_f, a_s, p_s, _ = kalman(y, p["m"], p["phi"], p["q"], np.where(np.isfinite(r), r, np.nan))
    params[name] = p
    states[name] = pd.DataFrame({"L": y, "noise_var": r, "filt": a_f, "filt_sd": np.sqrt(p_f),
                                 "S": a_s, "S_sd": np.sqrt(p_s),
                                 "forecast": p["m"] + p["phi"] * (a_f - p["m"])}, lab.index)
pd.DataFrame(params).T.to_csv(OUT_DIR / "reliability_params.csv")
pd.concat(states, names=["series", "month"]).to_parquet(OUT_DIR / "reliability_states.parquet")
print(pd.DataFrame(params).T[["m", "phi", "half_life", "signal_share", "converged"]].round(4).to_string(), flush=True)

# 3. monthly rows: target month m, predictors known at the end of month m - 1
mk = panel.market.iloc[first:]
vix = load_vix(dates).where(lambda s: s.index <= pd.Timestamp("2025-10-09"))
sp = spec.iloc[first:]
disp = pd.Series(np.nanstd(D, axis=1), dates)
last = pd.Series(np.arange(len(dates)), dates).groupby(month).max()
mstate = pd.DataFrame(index=last.index + 1)
mstate["mkt_ret21"] = [mk.iloc[max(0, i - 20):i + 1].add(1).prod() - 1 for i in last]
mstate["mkt_vol21"] = [mk.iloc[max(0, i - 20):i + 1].std() for i in last]
mstate["vix"] = vix.iloc[last.values].values
mstate["disp21"] = [disp.iloc[max(0, i - 20):i + 1].mean() for i in last]
mstate["lam1_share"] = (sp["lam1"] / sp["n_core"]).iloc[last.values].values
mstate["k_rmt"] = sp["k_rmt"].iloc[last.values].values
mkt_st = states["market"]
mstate["mkt_forecast"] = mkt_st["forecast"].reindex(mstate.index - 1).values

rows = []
for g, name in enumerate(["market", *FF12_NAMES]):
    st = states[name]
    f = mstate.copy()
    f["own_forecast"] = st["forecast"].reindex(f.index - 1).values      # filter at m - 1, one step ahead
    f["own_filt_sd"] = st["filt_sd"].reindex(f.index - 1).values
    f["own_L_last"] = st["L"].reindex(f.index - 1).values
    if name != "market":
        idx = g - 1
        dsp = pd.Series(np.nanstd(np.where(IND == idx, D, np.nan), axis=1), dates)
        f["own_disp21"] = [dsp.iloc[max(0, i - 20):i + 1].mean() for i in last]
        f["own_size"] = ((IND == idx) & E).sum(1)[last.values]
    rows.append(f.join(st[["L", "S"]], how="inner").assign(series=name).reset_index(names="month"))
monthly = pd.concat(rows, ignore_index=True)
monthly["split"] = np.where(monthly.month <= TRAIN_END, "train", np.where(monthly.month <= VAL_END, "val", "test"))
monthly = monthly.dropna(subset=["L", "S", "own_forecast"]).reset_index(drop=True)
monthly.to_parquet(OUT_DIR / "reliability_monthly.parquet")

MARKET_X = ["mkt_ret21", "mkt_vol21", "vix", "disp21", "lam1_share", "k_rmt"]
FEATS = {"market": MARKET_X + ["own_forecast", "own_filt_sd", "own_L_last"],
         "industry": MARKET_X + ["mkt_forecast", "own_forecast", "own_filt_sd", "own_L_last", "own_disp21", "own_size"]}


def r2(y, p, base):
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - base) ** 2)


def boot(d, col, base, n=2000):
    months = np.sort(d.month.unique())
    by = {m: g for m, g in d.groupby("month")}
    starts = np.arange(max(1, len(months) - 11))
    out = []
    for _ in range(n):
        pick = np.concatenate([months[s:s + 12] for s in rng.choice(starts, max(1, len(months) // 12))])
        x = pd.concat([by[m] for m in pick])
        out.append(r2(x.L.values, x[col].values, base))
    return np.percentile(out, [2.5, 97.5])


results, preds = [], []
for level in ("market", "industry"):
    d = monthly[(monthly.series == "market") == (level == "market")].copy().reset_index(drop=True)
    X = FEATS[level]
    tr, va = d.split == "train", d.split == "val"
    Xf = d[X].fillna(d.loc[tr, X].median())
    base = d.loc[tr, "L"].mean()
    d["pred_mean"] = base
    d["pred_state_forecast"] = d["own_forecast"]                         # the filter's own forecast, no fitting
    for target in ("L", "S"):
        ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30))).fit(Xf[tr], d.loc[tr, target])
        d[f"pred_ridge_{target}"] = ridge.predict(Xf)
        gbm = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.01, num_leaves=4, min_child_samples=20,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
        gbm.fit(Xf[tr], d.loc[tr, target], eval_set=[(Xf[va], d.loc[va, "L"])],
                callbacks=[lgb.early_stopping(100, verbose=False)])
        d[f"pred_lgbm_{target}"] = gbm.predict(Xf)
    for sp_name in ("val", "test"):
        e = d[d.split == sp_name]
        for model in ("mean", "state_forecast", "ridge_L", "ridge_S", "lgbm_L", "lgbm_S"):
            lo, hi = boot(e, f"pred_{model}", base)
            results.append({"level": level, "split": sp_name, "model": model, "n": len(e),
                            "r2_on_raw_label": r2(e.L.values, e[f"pred_{model}"].values, base), "lo": lo, "hi": hi,
                            "corr": e.L.corr(e[f"pred_{model}"]) if model != "mean" else np.nan})
    preds.append(d.assign(level=level))
res_df = pd.DataFrame(results)
res_df.to_csv(OUT_DIR / "reliability_models.csv", index=False)
pd.concat(preds).to_parquet(OUT_DIR / "reliability_preds.parquet")
pd.set_option("display.width", 220)
print(res_df.round(4).to_string(index=False), flush=True)

# 4a. turnover variants of the market book, chosen on 2000 to 2014
R, Eall, dYall = panel.ret.values, panel.eligible.values, dY.values.astype(float)
one = np.zeros(R.shape, dtype=np.int16)
variants = []
for hold in (3, 5, 10, 21):
    for p in (0.0, 0.02, 0.04):
        bt = backtest(dYall, R, Eall, one, panel.ret.index, w=5, hold=hold, p=p, cost_bp=5.0,
                      start="2000-01-01", end="2025-12-31")
        for per, (a, b) in {"train": ("2000", "2014-12-31"), "later": ("2015", "2025-12-31")}.items():
            x = bt.loc[a:b]
            variants.append({"hold": hold, "p": p, "period": per, "turnover_per_year": 252 * x.turnover.mean(),
                             **{f"gross_{k}": v for k, v in summarize(x.gross).items()},
                             **{f"net_{k}": v for k, v in summarize(x.net).items()}})
        if hold == 3 and p == 0.0:
            book = {"base": bt}
        book[(hold, p)] = bt
var = pd.DataFrame(variants)
var.to_csv(OUT_DIR / "reliability_turnover_variants.csv", index=False)
best = var[var.period == "train"].sort_values("net_sharpe").iloc[-1]
choice = (int(best.hold), float(best.p))
print(var.round(3).to_string(index=False))
print(f"chosen on training net Sharpe: hold {choice[0]} days, threshold {choice[1]}", flush=True)

# 4b. month-level gate on the chosen variant
bt = book[choice]
mon = bt.groupby(bt.index.to_period("M")).agg(gross=("gross", "sum"), net=("net", "sum"))
mon["cost"] = mon.gross - mon.net
mp = preds[0].set_index("month").join(mon, how="inner")
tr = mp.split == "train"
slope = np.polyfit(mp.loc[tr, "L"], mp.loc[tr, "gross"], 1)
hurdle = mp.loc[tr, "cost"].mean()
rows = []
for gate in ("always", "state_forecast", "ridge_L", "ridge_S", "lgbm_S"):
    on = np.ones(len(mp), bool) if gate == "always" else np.polyval(slope, mp[f"pred_{gate}"].values) > hurdle
    switches = np.r_[on[0], on[1:] != on[:-1]].astype(float)
    ret = np.where(on, mp.net, 0.0) - switches * 10e-4
    for sp_name in ("train", "val", "test", "val+test"):
        sel = mp.split.isin(sp_name.split("+")).values
        r = ret[sel]
        rows.append({"variant": f"hold {choice[0]}, p {choice[1]}", "gate": gate, "period": sp_name,
                     "months_on": on[sel].mean(), "ann_net": 12 * r.mean(),
                     "sharpe_net": np.sqrt(12) * r.mean() / r.std() if r.std() > 0 else np.nan})
trade = pd.DataFrame(rows)
trade.to_csv(OUT_DIR / "reliability_trading.csv", index=False)
print(f"map: gross = {slope[1]:.4f} + {slope[0]:.3f} L per month; monthly cost hurdle {hurdle:.4f}")
print(trade.round(4).to_string(index=False))
