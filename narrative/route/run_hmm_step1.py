"""Step 1 of HMM_DESIGN.md: diagnose the original run of hmm_level.py (16 April 2026), no rerun.

Written by Claude, on your code and your result files. Writes aggregates to results/narrative/route/:
  hmm_step1_hedge.csv            hedge ratios of the three original pairs: the screen's, Engle Granger
                                 full period, and rolling 504 day windows (median, 10th, 90th percentile)
  hmm_step1_level_following.csv  per pair: correlations of the OU states' unconditional means with the
                                 training window's drift and with its recent level, per fold
  hmm_level_following_<pair>.png one figure per pair, per fold aggregates only
  hmm_step1_crps.csv             your mixture CRPS against a Monte Carlo CRPS, and the stored folds
  python narrative/route/run_hmm_step1.py
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import hmm_lib as hl

OUT = HERE.parents[1] / "results" / "narrative" / "route"
PAIRS = [("EQR_ESS", "EQR", "ESS"), ("CPT_MAA", "CPT", "MAA"), ("COP_DVN", "COP", "DVN")]
STEP_ORIG = 63


def hedge_ratios(con) -> pd.DataFrame:
    flags = pd.read_csv(hl.COINT / "data" / "parquets" / "coint_flags.csv").set_index("pair")
    rows = []
    for pair, ta, tb in PAIRS:
        _, la, lb = hl.load_pair(con, f"pp_cointegrated_{pair}_2006_2024", ta, tb)
        X = np.column_stack([np.ones(len(lb)), lb])
        full = np.linalg.lstsq(X, la, rcond=None)[0][1]
        roll = [np.linalg.lstsq(X[e - 504:e], la[e - 504:e], rcond=None)[0][1] for e in range(504, len(la) + 1, 21)]
        rows.append({"pair": pair, "screen_beta": flags.loc[pair, "beta"], "screen_coint_pass": bool(flags.loc[pair, "coint_pass"]),
                     "eg_beta_full": full, "eg_beta_rolling_median": np.median(roll), "eg_beta_rolling_p10": np.percentile(roll, 10),
                     "eg_beta_rolling_p90": np.percentile(roll, 90), "rolling_windows": len(roll), "hedge_ratio_used_in_hmm_level": 1.0})
    return pd.DataFrame(rows)


def level_following(con) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(HERE.parent))
    import figstyle
    figstyle.style()
    rows = []
    for pair, ta, tb in PAIRS:
        dates, la, lb = hl.load_pair(con, f"pp_cointegrated_{pair}_2006_2024", ta, tb)
        u = la - lb
        res = pd.read_csv(hl.COINT / "results" / f"hmm_level_{pair}_20260416_2149.csv")
        rec = []
        for r in res.itertuples():
            te = 504 + int(r.fold) * STEP_ORIG
            tr = u[te - 504:te]
            m = tr.mean()
            slope = np.polyfit(np.arange(504), tr, 1)[0]
            rec.append({"fold": r.fold, "date": pd.Timestamp(dates[te - 1]), "date_in_file": r.train_end,
                        "ucm_0": r.ucm_0, "ucm_2": r.ucm_2, "phi_0": r.phi_0, "phi_2": r.phi_2,
                        "end_line_level": slope * 251.5,             # the training line at the window end, centered
                        "recent_mean_gap": tr[-63:].mean() - m,       # last 63 training days, centered
                        "last_level": tr[-1] - m, "train_mean_change": np.nan})
        d = pd.DataFrame(rec)
        d["train_mean_change"] = [np.nan] + [u[504 + int(f) * STEP_ORIG - 504:504 + int(f) * STEP_ORIG].mean()
                                             - u[504 + int(g) * STEP_ORIG - 504:504 + int(g) * STEP_ORIG].mean()
                                             for g, f in zip(d.fold[:-1], d.fold[1:])]
        ok = d[np.abs(d.ucm_0) < 1] if True else d                   # drop exploding unconditional means (phi near 1)
        dates_match = float((pd.to_datetime(d.date_in_file).dt.date == d.date.dt.date).mean())
        for s in ("ucm_0", "ucm_2"):
            g = d[np.isfinite(d[s]) & (np.abs(d[s]) < 1)]
            rows.append({"pair": pair, "state": s, "folds": len(d), "folds_used": len(g), "fold_dates_match": dates_match,
                         "corr_with_end_line_level": g[[s, "end_line_level"]].corr().iloc[0, 1],
                         "corr_with_recent_mean_gap": g[[s, "recent_mean_gap"]].corr().iloc[0, 1],
                         "corr_with_last_level": g[[s, "last_level"]].corr().iloc[0, 1],
                         "share_phi_at_bound": float((d[s.replace("ucm", "phi")] >= 0.9999).mean())})
        fig, ax = plt.subplots(figsize=(8, 3.4))
        for col, color, name in (("ucm_0", figstyle.REAL, "OU state A: equilibrium"), ("ucm_2", figstyle.FOURTH, "OU state B: equilibrium"),
                                 ("recent_mean_gap", figstyle.NULL, "last 63 training days: mean"),
                                 ("end_line_level", figstyle.THIRD, "training trend line at the window end")):
            y = d[col].where(np.abs(d[col]) < 1)
            ax.plot(d.date, y, "-o", color=color, label=name, markersize=4)
        ax.axhline(0, color=figstyle.TEXT2, linewidth=0.8)
        ax.set_ylabel("level relative to the training mean")
        ax.set_title(f"{pair.replace('_', '/')}: where the HMM's OU states put their equilibrium, per fold", loc="left")
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        fig.savefig(OUT / f"hmm_level_following_{pair}.png", dpi=130)
        plt.close(fig)
    return pd.DataFrame(rows)


def crps_check() -> pd.DataFrame:
    rows = []
    cases = [([1.0], [0.0], [1.0], 0.3), ([0.5, 0.5], [0.0, 0.0], [1.0, 1.0], 0.0), ([0.5, 0.3, 0.2], [0.0, 0.5, -1.0], [0.3, 0.2, 0.6], 0.1),
             ([0.6, 0.3, 0.1], [0.0, 0.002, -0.003], [0.01, 0.012, 0.03], 0.004)]
    for w, mu, sig, y in cases:
        rows.append({"case": f"w={w} mu={mu} sigma={sig} y={y}",
                     "monte_carlo": hl.crps_monte_carlo(y, w, mu, sig),
                     "corrected_formula": hl.crps_mixture(y, w, mu, sig),
                     "hmm_level_formula": float(hl.H["crps_gaussian_mixture"](y, np.array(w), np.array(mu), np.array(sig)))})
    t = pd.DataFrame(rows)
    stored = []
    for pair, _, _ in PAIRS:
        r = pd.read_csv(hl.COINT / "results" / f"hmm_level_{pair}_20260416_2149.csv")
        stored.append({"case": f"stored folds {pair}", "folds": len(r), "share_cr_hmm_negative": float((r.cr_hmm < 0).mean()),
                       "mean_cr_hmm": r.cr_hmm.mean(), "mean_cr_ar1garch": r.cr_ar1garch.mean(),
                       "ratio_hmm_to_ar1garch": r.cr_hmm.mean() / r.cr_ar1garch.mean()})
    return pd.concat([t, pd.DataFrame(stored)], ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(hl.DB), read_only=True)
    h = hedge_ratios(con); h.to_csv(OUT / "hmm_step1_hedge.csv", index=False); print(h.round(3).to_string(index=False))
    l = level_following(con); l.to_csv(OUT / "hmm_step1_level_following.csv", index=False); print(l.round(3).to_string(index=False))
    con.close()
    c = crps_check(); c.to_csv(OUT / "hmm_step1_crps.csv", index=False); print(c.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
