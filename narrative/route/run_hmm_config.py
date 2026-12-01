"""The HMM rerun driven by a config file (hmm_config.yaml format). Written by Claude.

Every setting comes from the config: the clean screen (clean_screen.apply_config), the spreads, the
walk-forward, the HMM (hmm_general.py, a port of your hmm_level.py that reproduces it exactly with the
Rerun 3 settings), the baselines, the tests and the decision rule (locked to R3-9).

  python narrative/route/run_hmm_config.py --config narrative/route/hmm_config_rerun4.yaml [--workers 3]
      [--pairs A_B,C_D] [--max-folds N] [--summary-only]

Per config <name> (the file name without hmm_config_): daily scores per task in
outputs/narrative/hmm_cfg/<name>/ (private, resumable), aggregates in results/narrative/route/cfg_<name>/
(the screen, hmm_summary.csv, hmm_rule.csv, hmm_per_pair.csv, hmm_fold_params.csv). A config that differs
from Rerun 3 is first recorded in HMM_DESIGN.md with its changes and reasons.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent)]
import hmm_cfg  # noqa: E402

PRIVATE_ROOT = ROOT / "outputs" / "narrative" / "hmm_cfg"
RES_ROOT = ROOT / "results" / "narrative" / "route"


def config_name(path) -> str:
    stem = Path(path).stem
    return stem[len("hmm_config_"):] if stem.startswith("hmm_config_") else stem


# ── data ──────────────────────────────────────────────────────────────────────

def pair_data(cfg, row) -> pd.DataFrame:
    import duckdb
    import clean_screen as cs
    cs.apply_config(cfg)
    con = duckdb.connect(str(cs.DB), read_only=True)
    j = pd.concat([cs.leg(con, row["ticker_a"]), cs.leg(con, row["ticker_b"])], axis=1, join="inner").dropna()
    con.close()
    j.columns = ["a", "b"]
    return j


def spread(cfg, j_test, row, variant, train_sl=None) -> np.ndarray:
    a, b = j_test.a.values, j_test.b.values
    if variant == "a":
        return a - b
    if cfg["hedge_ratio_b"] == "screen_ols_fixed":
        return a - row["alpha"] - row["beta"] * b
    if cfg["hedge_ratio_b"] == "per_fold_ols":
        X = np.column_stack([np.ones(train_sl.stop - train_sl.start), b[train_sl]])
        al, be = np.linalg.lstsq(X, a[train_sl], rcond=None)[0]
        return a - al - be * b
    raise ValueError(f"unknown hedge_ratio_b {cfg['hedge_ratio_b']}")


# ── one fold ──────────────────────────────────────────────────────────────────

def fold_scores(cfg, st, u_raw, train_end, fold):
    import hmm_general as hg
    import hmm_lib as hl
    import run_hmm_step3 as r3
    T, step = cfg["train_days"], cfg["step_days"]
    hl.H["fit_garch"].__defaults__ = (cfg["baseline_garch_restarts"],)
    if cfg["fold_seed"] == "fold_index":
        np.random.seed(fold)
    if cfg["centring"] != "training_mean":
        raise ValueError("only training_mean centring is implemented")
    tr = slice(train_end - T, train_end)
    u = u_raw - float(np.mean(u_raw[tr]))
    u_tr, u_te = u[tr], u[train_end:train_end + step]
    res, extra = {}, {}
    for base in cfg["baselines"]:
        if base == "ar1_garch":
            res[base] = hl.ar1_garch_days(u_tr, u_te)
        elif base == "ar1_trend_garch":
            res[base] = hl.ar1_trend_garch_days(u_tr, u_te)
        elif base == "ar1_localmean_garch":
            L = cfg["local_mean_days"]
            res[base] = hl.local_mean_garch_days(u[max(0, train_end - T - L):train_end], min(T, train_end - L), u_te, L=L)
        elif base == "rw_garch":
            res[base] = hl.rw_garch_days(u_tr, u_te)
        elif base == "ar1_tgarch":
            continue                                   # after the HMM, with its own seed (as in Rerun 3)
        else:
            raise ValueError(f"unknown baseline {base}")
    hm = hg.hmm_days(u_tr, u_te, st, cfg["forecast_variance"], hl.crps_mixture)
    names = ["hmm", "hmm_corrected"]
    for name, form in zip(names, cfg["forecast_variance"]):
        res[name] = hm[form][:2]
    f = hm["fit"]
    extra["hmm"] = {"mu": f["mu"].tolist(), "phi": f["phi"].tolist(), "garch": [list(map(float, g)) for g in f["garch"]],
                    "nu": f["nu"].tolist(), "A": f["A"].tolist(), "state_share": f["gamma"].mean(1).tolist(),
                    "log_ll": float(f["log_ll"]), "restarts": f["restarts"]}
    if "ar1_tgarch" in cfg["baselines"]:
        np.random.seed(cfg["tgarch_seed_offset"] + fold)
        ls, cr, nu = r3.ar1_tgarch_days(u_tr, u_te, cfg["tgarch_restarts"], cfg["tgarch_nu_bounds"])
        res["ar1_tgarch"] = (ls, cr)
        extra["tgarch_nu"] = nu
    return res, extra


def run_task(task) -> str:
    import hmm_general as hg
    cfg, row, variant, private, max_folds = task
    out = private / f"{row['pair']}_{variant}_s{cfg['step_days']}.parquet"
    if out.exists():
        return f"{out.name} exists"
    t0 = time.time()
    st = hg.Settings(cfg)
    j = pair_data(cfg, row).loc[cfg["test_start"]:]
    T, step = cfg["train_days"], cfg["step_days"]
    n = len(j)
    rows, params = [], []
    u_fixed = spread(cfg, j, row, variant) if (variant == "a" or cfg["hedge_ratio_b"] != "per_fold_ols") else None
    for fold, train_end in enumerate(range(T, n - 2, step)):
        if max_folds is not None and fold >= max_folds:
            break
        n_test = min(step, n - train_end)
        if n_test < cfg["min_fold_days"]:
            break
        u_raw = u_fixed if u_fixed is not None else spread(cfg, j, row, variant, slice(train_end - T, train_end))
        try:
            r, extra = fold_scores(cfg, st, u_raw, train_end, fold)
        except Exception as e:
            rows.append(pd.DataFrame({"fold": [fold], "model": ["error"], "day": [-1], "ls": [np.nan], "crps": [np.nan],
                                      "note": [repr(e)[:200]]}))
            continue
        for m, (ls, cr) in r.items():
            note = f"nu={extra['tgarch_nu']:.2f}" if m == "ar1_tgarch" else ""
            rows.append(pd.DataFrame({"fold": fold, "model": m, "day": train_end + np.arange(len(ls)), "ls": ls, "crps": cr, "note": note}))
        params.append({"pair": row["pair"], "variant": variant, "fold": fold, "date": str(j.index[train_end].date()),
                       "hmm": json.dumps(extra["hmm"]), "tgarch_nu": extra.get("tgarch_nu")})
    d = pd.concat(rows, ignore_index=True)
    d["date"] = pd.to_datetime(np.asarray(j.index)[np.clip(d.day.values, 0, n - 1)])
    d["pair"], d["variant"], d["step"] = row["pair"], variant, step
    private.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out)
    pd.DataFrame(params).to_parquet(private / f"params_{row['pair']}_{variant}.parquet")
    return f"{out.name} {time.time() - t0:.0f}s"


# ── summary (Rerun 3's format) ────────────────────────────────────────────────

def summarize(cfg, private, res_dir):
    import hmm_lib as hl
    import hmm_summary as hs
    import hmm_summary3 as h3
    hs.BASES = tuple(b for b in cfg["baselines"])
    hs.AR_BASES = tuple(cfg["best_ar_from"])
    per, errors = [], 0
    files = sorted(f for f in private.glob("*.parquet") if not f.name.startswith("params_"))
    for f in files:
        d = pd.read_parquet(f)
        errors += int((d.model == "error").sum())
        d = d[d.model != "error"]
        meta = d.iloc[0]
        for r in hs.pair_tests(d):
            per.append({"pair": meta.pair, "variant": meta.variant, "step": int(meta.step), **r})
    per = pd.DataFrame(per)
    z = {0.90: 1.645, 0.95: 1.96}[cfg["interval_level"]]
    out = []
    rng = np.random.default_rng(0)
    per = per.assign(base_kind=per.baseline.str.split(":").str[0])
    for (variant, step, hmm, base, metric), g in per.groupby(["variant", "step", "hmm", "base_kind", "metric"]):
        rej = hl.bh(g.p.values, cfg["bh_q"])
        better, worse = rej & (g.dm_z.values > 0), rej & (g.dm_z.values < 0)
        lo, hi = hl.wilson(int(better.sum()), len(g), z)
        boot = [np.median(rng.choice(g.lift.values, len(g))) for _ in range(2000)]
        out.append({"variant": variant, "step": step, "hmm": hmm, "baseline": base, "metric": metric, "pairs": len(g),
                    "share_hmm_better_bh": better.mean(), "share_lo90": lo, "share_hi90": hi, "share_hmm_worse_bh": worse.mean(),
                    "median_lift": np.median(g.lift), "median_lift_lo90": np.percentile(boot, 5),
                    "median_lift_hi90": np.percentile(boot, 95)})
    s = pd.DataFrame(out)
    rule = h3.rule(per) if {"ar1_garch", "ar1_tgarch"} <= set(cfg["baselines"]) else pd.DataFrame()
    res_dir.mkdir(parents=True, exist_ok=True)
    per.to_csv(res_dir / "hmm_per_pair.csv", index=False)
    s.to_csv(res_dir / "hmm_summary.csv", index=False)
    rule.to_csv(res_dir / "hmm_rule.csv", index=False)
    pf = sorted(private.glob("params_*.parquet"))
    if pf:
        pd.concat([pd.read_parquet(f) for f in pf]).to_csv(res_dir / "hmm_fold_params.csv", index=False)
    print(f"{len(files)} task files, {errors} failed folds")
    print(s[s.hmm == "hmm"].round(4).to_string(index=False))
    print(rule.to_string(index=False))
    return s, rule


# ── recording a new rerun ─────────────────────────────────────────────────────

def record_design(cfg_path, name):
    design = HERE / "HMM_DESIGN.md"
    title = f"## {name.capitalize() if name.startswith('rerun') else name}: config {Path(cfg_path).name}"
    text = design.read_text(encoding="utf-8")
    if title in text:
        return
    head = hmm_cfg.header(cfg_path)
    body = [f"\n{title}\n", f"*Recorded by run_hmm_config.py before the run, {time.strftime('%Y-%m-%d %H:%M')}. Everything not "
            "listed is Rerun 3's; the decision rule (R3-9) is unchanged.*\n"]
    body += [f"* {l.strip()}" for l in head if l.strip().startswith(tuple("abcdefghijklmnopqrstuvwxyz_"))]
    design.write_text(text + "\n".join(body) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "hmm_config.yaml"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--pairs", default="")
    ap.add_argument("--max-folds", type=int, default=None)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--name", default="", help="output folder name (default: from the config file name)")
    a = ap.parse_args()
    cfg, _ = hmm_cfg.load(a.config)
    hmm_cfg.check_locked(cfg)
    name = a.name or config_name(a.config)
    private, res_dir = PRIVATE_ROOT / name, RES_ROOT / f"cfg_{name}"
    changed = hmm_cfg.diff(cfg)
    if changed and not a.summary_only:
        record_design(a.config, name)
    if not a.summary_only:
        import clean_screen as cs
        cs.apply_config(cfg)
        cs.main(out_dir=res_dir, quiet=True)
        # read the test set back from the written file, as Rerun 3 did: the CSV round trip rounds alpha and beta in
        # the last digit, and the fits are sensitive enough to that to change daily scores (see OVERNIGHT.md)
        pairs = pd.read_csv(res_dir / "clean_pairs.csv")
        if a.pairs:
            pairs = pairs[pairs.pair.isin(a.pairs.split(","))]
        tasks = [(cfg, r, v, private, a.max_folds) for r in pairs[["pair", "ticker_a", "ticker_b", "alpha", "beta"]].to_dict("records")
                 for v in cfg["spread_variants"]]
        print(f"config {name}: {len(pairs)} pairs, {len(tasks)} tasks; {len(changed)} settings differ from Rerun 3", flush=True)
        if len(pairs) < cfg["rule_min_pairs"] and not a.pairs:
            print(f"only {len(pairs)} pairs pass: too thin to conclude (rule_min_pairs = {cfg['rule_min_pairs']})", flush=True)
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            for msg in pool.imap_unordered(run_task, tasks):
                print(msg, flush=True)
    summarize(cfg, private, res_dir)


if __name__ == "__main__":
    main()
