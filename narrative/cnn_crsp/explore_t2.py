"""Target 2 (closure): search for a setup where the CNN beats the closure baseline. 1 December 2026.

  python narrative/cnn_crsp/explore_t2.py run      (resumable: finished variants are skipped)
Development data only for the comparison: training and validation stocks, windows whose last scored day is on or
before 2018-12-31; 5 fold cross validation grouped by stock (seed 0); early stopping on 10% of the training folds'
stocks (seed 1). Real and sign flip null use the same stocks and folds. Two architectures on the same variants and
folds: the CNN (Phase3CNN) and a TCN (added 1 December 2026: dilated causal convolutions in residual blocks). After
the variants, the pick rule is applied to every CNN and TCN row; a qualifying pick is run once on the test period with
DESIGN.md's evaluation and decision rule.
Private (per window, CRSP derived): outputs/narrative/cnn_crsp/v2/explore/. Aggregates:
results/narrative/cnn_crsp/v2/explore/*.json and narrative/cnn_crsp/EXPLORE.md.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
import build2 as b2  # noqa: E402
import cnn2lib as c2  # noqa: E402
import cnnlib as cl  # noqa: E402
import train2 as t2  # noqa: E402

t2.PATIENCE, t2.HUBER_D = 3, 1.0
c2.STEP = 20
PRIV = c2.PRIVATE / "explore"
RES = c2.RES / "explore"
MD = HERE / "EXPLORE.md"
STATE = RES / "state.json"
KFOLD, T95_4 = 5, 2.1318                     # t quantile for a 90% interval from 5 folds
SKIP = {"screen_none"}                        # Thies, 1 December 2026: skipped
SKIP_ROWS = {("tcn", "h5"): "dropped before running, for time (Thies, 1 December 2026: the CNN with H 5 was the weakest row)"}

BASE = dict(N=126, H=10, screen="hl10", inputs="vol", scalars="none")
VARIANTS = [
    ("base", "Base (126 days, H 10, half life < 10, volatility aware)", {}),
    ("closure_scalars", "Closure baseline, phi and gap as extra scalars", dict(scalars="closure")),
    ("n60", "Window 60 days (fit 1 to 50), H 10", dict(N=60)),
    ("h5", "H 5", dict(H=5)),
    ("h20", "H 20", dict(H=20)),
    ("screen_none", "Screen: none", dict(screen="none")),
    ("screen_al", "Screen: A&L, tau < 30", dict(screen="al")),
    ("screen_hl5", "Screen: half life < 5", dict(screen="hl5")),
    ("shape", "Input: shape only", dict(inputs="shape")),
    ("context", "Input: plus context (turnover, cap rank, dispersion)", dict(scalars="context")),
]


_MAKE_CNN = c2.make_cnn
TCN_CH, TCN_K, TCN_DIL = 96, 3, (1, 2, 4, 8, 16)


def make_tcn(in_ch: int = 3, n_ctx: int = 0):
    """TCN: a 1x1 input convolution to 96 channels, five residual blocks (dilations 1, 2, 4, 8, 16), each two causal
    convolutions of kernel 3 with batch norm and ReLU, the output at the last fit day, and Phase3CNN's head. Receptive
    field 1 + 2 (3 - 1)(1 + 2 + 4 + 8 + 16) = 125 days, covering the 116 fit days."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    C, K = TCN_CH, TCN_K

    class Block(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.pad = (K - 1) * d
            self.c1, self.b1 = nn.Conv1d(C, C, K, dilation=d), nn.BatchNorm1d(C)
            self.c2, self.b2 = nn.Conv1d(C, C, K, dilation=d), nn.BatchNorm1d(C)

        def forward(self, x):
            h = F.relu(self.b1(self.c1(F.pad(x, (self.pad, 0)))))
            h = F.relu(self.b2(self.c2(F.pad(h, (self.pad, 0)))))
            return F.relu(x + h)

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(in_ch, C, 1)
            self.blocks = nn.Sequential(*[Block(d) for d in TCN_DIL])
            self.head = nn.Sequential(nn.Linear(C + n_ctx, 64), nn.ReLU(), nn.Dropout(0.2),
                                      nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x, ctx=None):
            h = self.blocks(self.inp(x))[:, :, -1]
            if n_ctx:
                h = torch.cat([h, ctx], 1)
            return self.head(h).squeeze(-1)

    return TCN()


def n_params(m) -> int:
    return int(sum(q.numel() for q in m.parameters()))


def screen_of(phi, which):
    if which == "none":
        return np.ones(len(phi), bool)
    if which == "hl5":
        hl = c2.half_life(phi)
        return (hl < 5) & (hl >= 1)
    return c2.screen(phi, which)


def build(cfg: dict, sample: str, D: dict, extra: bool = False) -> dict:
    """Windows of one setup and sample, for development (train and val stocks, last day by 2018) and test.
    extra=True (the checks, added 1 December 2026) also stores the target and the closure baseline over days M+2 to
    M+H (y_skip1, closure_skip1), cached under a separate name."""
    N, H, scr = cfg["N"], cfg["H"], cfg["screen"]
    key = f"N{N}_H{H}_{scr}_{sample}" + ("_x" if extra else "")
    f = PRIV / f"{key}.npz"
    if f.exists():
        return dict(np.load(f, allow_pickle=True))
    c2.N = N
    M = N - H
    V, dates, perm = D["V"], D["dates"], D["perm"]
    sp = b2.split_stocks(V, perm)
    out, cnt = {}, np.zeros(3, np.int64)
    for j, p in enumerate(perm):
        p = int(p)
        if p not in sp:
            continue
        inc = V[:, j].astype(np.float64)
        for s0, L in cl.stretches(np.isfinite(inc)):
            st = c2.starts_of(L)
            if not len(st):
                continue
            x = cl.transform(inc[s0:s0 + L], sample, (p, int(s0)))
            w = c2.window_block(x, st, H)
            Y = np.cumsum(x)[st[:, None] + np.arange(N)[None, :]]
            Y = Y - Y[:, :M].mean(1)[:, None]
            y = (np.abs(Y[:, M - 1]) - np.abs(Y[:, M:]).mean(1)) / w["sig_pre"]
            ok = w["ok"] & np.isfinite(y)
            keep = ok & w["jump_ok"] & screen_of(w["phi"], scr)
            g0 = s0 + st
            dlast = dates[g0 + N - 1]
            dev = (sp[p] != "test") & (dlast <= c2.VAL_END)
            test = (sp[p] == "test") & (dates[g0 + M] >= c2.TEST_START)
            cnt += [int((ok & dev).sum()), int((ok & w["jump_ok"] & dev).sum()), int((keep & dev).sum())]
            keep &= dev | test
            if not keep.any():
                continue
            cx = c2.context_block(g0[keep], M, D["mvol"], D["disp"], D["turn"][:, j], D["cap"][:, j])
            gap = np.abs(Y[keep, M - 1]) / w["sig_pre"][keep]
            phi = w["phi"][keep]
            rec = {"sid": np.full(keep.sum(), p), "stock_part": np.full(keep.sum(), sp[p]), "d1": dates[g0[keep]],
                   "dscore": dates[g0[keep] + M], "dlast": dlast[keep], "dev": dev[keep], "y": y[keep],
                   "closure": gap * (1 - np.mean(phi[:, None] ** np.arange(1, H + 1)[None, :], 1)), "gap": gap,
                   "sig_pre": w["sig_pre"][keep], "Wf": w["Wf"][keep], "mvr": cx["mvr"],
                   **{k: w[k][keep] for k in ("phi", "hit_rate", "zero_crossings", "tabs", "drift_sd")},
                   **{k: cx[k] for k in c2.CTX}}
            if extra:
                Yk = Y[keep]
                rec["y_skip1"] = (np.abs(Yk[:, M - 1]) - np.abs(Yk[:, M + 1:]).mean(1)) / w["sig_pre"][keep]
                rec["closure_skip1"] = gap * (1 - np.mean(phi[:, None] ** np.arange(2, H + 1)[None, :], 1))
                # from day M+1: the closure from the level after the first day, so the day 1 move is left out entirely
                rec["y_from1"] = (np.abs(Yk[:, M]) - np.abs(Yk[:, M + 1:]).mean(1)) / w["sig_pre"][keep]
                rec["closure_from1"] = gap * (phi - np.mean(phi[:, None] ** np.arange(2, H + 1)[None, :], 1))
            for k, v in rec.items():
                out.setdefault(k, []).append(v)
    c2.N = 126
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["part"] = c2.part_of(out["stock_part"], out["d1"], out["dscore"], out["dlast"]).astype(str)
    out["stock_part"] = out["stock_part"].astype(str)
    out["counts_dev"] = cnt
    PRIV.mkdir(parents=True, exist_ok=True)
    np.savez(f, **out)
    return out


def scalars_of(W: dict, kind: str):
    if kind == "none":
        return None
    if kind == "closure":
        return np.column_stack([W["closure"], W["phi"], W["gap"]]).astype(float)
    return np.column_stack([W[k] for k in c2.CTX]).astype(float)


def train_eval(W: dict, tr: np.ndarray, es: np.ndarray, ev: np.ndarray, cfg: dict):
    """Train on rows tr (early stopping on es), predict rows ev. Returns predictions and epochs."""
    y = W["y"]
    lo, hi = np.percentile(y[tr], [1, 99])
    sd = float(np.clip(y[tr], lo, hi).std())
    C = scalars_of(W, cfg["scalars"])
    Z = None
    if C is not None:
        rows = np.concatenate([tr, es, ev])
        Zall, _, _ = c2.standardize(C[rows], np.arange(len(tr)))
        Z = {"tr": Zall[:len(tr)], "es": Zall[len(tr):len(tr) + len(es)], "ev": Zall[len(tr) + len(es):]}
    take = lambda i, z: {"Wf": W["Wf"][i], "sig": W["sig_pre"][i].astype(np.float32),
                         "mvr": np.nan_to_num(W["mvr"][i], nan=1.0).astype(np.float32),
                         "y": (np.clip(y[i], lo, hi) / sd).astype(np.float32), "ctx": z}
    n_ctx = 0 if Z is None else 3
    c2.make_cnn = make_tcn if cfg.get("arch", "cnn") == "tcn" else _MAKE_CNN
    try:
        model, hist, predict = t2.train_model(take(tr, Z and Z["tr"]), take(es, Z and Z["es"]), cfg["inputs"], n_ctx,
                                              verbose=False)
    finally:
        c2.make_cnn = _MAKE_CNN
    p = predict(take(ev, Z and Z["ev"]))
    import torch
    del model
    torch.cuda.empty_cache()
    return p, {"epochs_run": len(hist), "best_epoch": int(np.argmin([h["val_loss"] for h in hist])) + 1}


def rho(a, b):
    from scipy.stats import rankdata
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def folds_of(Ws: dict):
    dev_st = np.unique(np.concatenate([W["sid"][W["dev"]] for W in Ws.values()]))
    rng = np.random.default_rng(0)
    rng.shuffle(dev_st)
    return {int(s): i % KFOLD for i, s in enumerate(dev_st)}


def cv(name: str, cfg: dict, D: dict) -> dict:
    t0 = time.time()
    res = {"name": name, "cfg": cfg, "arch": cfg.get("arch", "cnn"), "folds": []}
    Ws = {s: build(cfg, s, D) for s in ("real", "sign_flip")}
    fold = folds_of(Ws)                              # the same stock folds for real and null
    for s, W in Ws.items():
        res[f"counts_{s}"] = {"windows": int(W["counts_dev"][0]), "pass_jump": int(W["counts_dev"][1]),
                              "pass_jump_and_screen": int(W["counts_dev"][2]),
                              "stocks": int(len(np.unique(W["sid"][W["dev"]])))}
    for k in range(KFOLD):
        row = {"fold": k}
        for s, W in Ws.items():
            dev = np.flatnonzero(W["dev"])
            fk = np.array([fold.get(int(x), -1) for x in W["sid"][dev]])
            ev = dev[fk == k]
            trall = dev[(fk != k) & (fk >= 0)]
            st = np.unique(W["sid"][trall])
            es_st = np.random.default_rng(1 + k).choice(st, max(1, len(st) // 10), replace=False)
            m = np.isin(W["sid"][trall], es_st)
            p, ep = train_eval(W, trall[~m], trall[m], ev, cfg)
            row[f"{s}_cnn"] = rho(p, W["y"][ev])
            row[f"{s}_closure"] = rho(W["closure"][ev], W["y"][ev])
            row[f"{s}_n_eval"] = int(len(ev))
            row[f"{s}_n_train"] = int((~m).sum())
            row[f"{s}_epochs"] = ep
        row["cnn_minus_closure_real"] = row["real_cnn"] - row["real_closure"]
        row["cnn_minus_closure_null"] = row["sign_flip_cnn"] - row["sign_flip_closure"]
        row["cnn_real_minus_null"] = row["real_cnn"] - row["sign_flip_cnn"]
        row["closure_real_minus_null"] = row["real_closure"] - row["sign_flip_closure"]
        res["folds"].append(row)
        print(f"  {name} fold {k}: cnn-closure {row['cnn_minus_closure_real']:+.4f}, real-null {row['cnn_real_minus_null']:+.4f}",
              flush=True)
    F = pd.DataFrame(res["folds"])
    res["summary"] = {c: summ(F[c]) for c in ("real_cnn", "real_closure", "sign_flip_cnn", "sign_flip_closure",
                                              "cnn_minus_closure_real", "cnn_minus_closure_null", "cnn_real_minus_null",
                                              "closure_real_minus_null")}
    res["epochs"] = {s: [r[f"{s}_epochs"]["epochs_run"] for r in res["folds"]] for s in Ws}
    res["seconds"] = round(time.time() - t0)
    return res


def summ(x):
    x = np.asarray(x, float)
    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    return {"mean": m, "lo90": m - T95_4 * se, "hi90": m + T95_4 * se}


# ------------------------------------------------------------------ the pick on the test period
def test_pick(name: str, cfg: dict, D: dict) -> dict:
    from sklearn.linear_model import LinearRegression
    import report2 as r2
    out = {"name": name, "cfg": cfg}
    S = {}
    for s in ("real", "sign_flip"):
        W = build(cfg, s, D)
        tr, va, te = (np.flatnonzero(W["part"] == q) for q in ("train", "val", "test"))
        p, ep = train_eval(W, tr, va, te, cfg)
        F = np.nan_to_num(np.column_stack([W[f] for f in c2.FEATS]).astype(float))
        lo, hi = np.percentile(W["y"][tr], [1, 99])
        b2p = LinearRegression().fit(F[tr], np.clip(W["y"][tr], lo, hi)).predict(F[te])
        S[s] = {"target": W["y"][te], "cnn": p, "closure": W["closure"][te], "baseline2_linear": b2p,
                "tabs": W["tabs"][te], "drift_sd": W["drift_sd"][te],
                "month": pd.to_datetime(W["dscore"][te]).to_period("M").astype(str).to_numpy()}
        out[f"{s}_counts"] = {q: {"windows": int(len(i)), "stocks": int(len(np.unique(W["sid"][i])))}
                              for q, i in (("train", tr), ("val", va), ("test", te))}
        out[f"{s}_epochs"] = ep
    import report_t2 as rt
    cols = ["target", "cnn", "closure", "baseline2_linear", "tabs", "drift_sd"]
    point = {s: rt.metrics(S[s]) for s in S}
    months = sorted(set(S["real"]["month"]) | set(S["sign_flip"]["month"]))
    idx = {s: {m: np.flatnonzero(S[s]["month"] == m) for m in months} for s in S}
    rng = np.random.default_rng(0)
    boot = {s: [] for s in S}
    for _ in range(2000):
        draw = rng.choice(months, len(months))
        for s in S:
            i = np.concatenate([idx[s][m] for m in draw])
            boot[s].append(rt.metrics({c: S[s][c][i] for c in cols}))
    boot = {s: pd.DataFrame(v) for s, v in boot.items()}
    out["metrics"] = {s: {k: [v, *r2.ci(boot[s][k])] for k, v in point[s].items()} for s in S}

    def diff(sa, ka, sb, kb):
        return [point[sa][ka] - point[sb][kb], *r2.ci(boot[sa][ka].values - boot[sb][kb].values)]

    d = {"cnn real minus null": diff("real", "cnn_spearman", "sign_flip", "cnn_spearman"),
         "cnn real minus null, given trend": diff("real", "cnn_partial_trend", "sign_flip", "cnn_partial_trend"),
         "cnn minus closure, real": diff("real", "cnn_spearman", "real", "closure_spearman"),
         "cnn minus closure, null": diff("sign_flip", "cnn_spearman", "sign_flip", "closure_spearman"),
         "cnn minus four features, real": diff("real", "cnn_spearman", "real", "baseline2_linear_spearman"),
         "closure real minus null": diff("real", "closure_spearman", "sign_flip", "closure_spearman")}
    out["differences"] = d
    v = {"beats_closure": d["cnn minus closure, real"][1] > 0, "beats_four_features": d["cnn minus four features, real"][1] > 0,
         "beats_null": d["cnn real minus null"][1] > 0, "beats_null_given_trend": d["cnn real minus null, given trend"][1] > 0}
    v["counts"] = all(v.values())
    out["verdict"] = {k: bool(x) for k, x in v.items()}
    return out


# ------------------------------------------------------------------ EXPLORE.md
def fm(s, k=3):
    return f"{s['mean']:+.{k}f} ({s['lo90']:+.{k}f} to {s['hi90']:+.{k}f})"


def f0(s, k=3):
    return f"{s['mean']:+.{k}f}"


def rows_all(state):
    """(variant, label, arch, result) for every finished row."""
    out = []
    for name, label, _ in VARIANTS:
        for arch in ("cnn", "tcn"):
            r = state.get(arch, {}).get(name)
            if r is not None:
                out.append((name, label, arch, r))
    return out


def qualifies(r) -> bool:
    S = r["summary"]
    return S["cnn_minus_closure_real"]["mean"] > S["cnn_minus_closure_null"]["mean"] and S["cnn_real_minus_null"]["lo90"] > 0


def pattern(state) -> str:
    R = rows_all(state)
    if not R:
        return ""
    n = len(R)
    beat = sum(r["summary"]["cnn_minus_closure_real"]["lo90"] > 0 for *_, r in R)
    more_real = [(v, a) for v, _, a, r in R
                 if r["summary"]["cnn_minus_closure_real"]["mean"] > r["summary"]["cnn_minus_closure_null"]["mean"]]
    rmn = [(v, a) for v, _, a, r in R if r["summary"]["cnn_real_minus_null"]["lo90"] > 0]
    q = [(v, a) for v, _, a, r in R if qualifies(r)]
    best = max(R, key=lambda x: x[3]["summary"]["cnn_minus_closure_real"]["mean"])
    names = lambda L: ", ".join(f"{a.upper()} `{v}`" for v, a in L) or "none"
    both = [(t, state["cnn"][v]) for v, _, a, t in R if a == "tcn" and v in state["cnn"]]
    s = [f"*Automatic summary after {n} rows ({time.strftime('%H:%M')}).* The model beats the closure baseline on real "
         f"data (interval above 0) in {beat} of {n} rows; the largest gap is {best[2].upper()} `{best[0]}` "
         f"({fm(best[3]['summary']['cnn_minus_closure_real'])}).",
         f"The gap over the closure baseline is larger on real data than on the null in: {names(more_real)}.",
         f"Real minus null has an interval above 0 in: {names(rmn)}.",
         f"Rows meeting the pick rule so far: {names(q)}."]
    if both:
        d = np.mean([t["summary"]["cnn_minus_closure_real"]["mean"] - c["summary"]["cnn_minus_closure_real"]["mean"]
                     for t, c in both])
        s.append(f"Across the {len(both)} variants run with both models, the TCN's gap over the closure baseline on real data "
                 f"differs from the CNN's by {d:+.3f} on average.")
    return " ".join(s)


def write_md(state: dict):
    P = state.get("params", {})
    L = ["# The CNN with target 2 (closure): search for a better setup", "",
         f"*Written by `explore_t2.py`, updated {time.strftime('%d %B %Y %H:%M')} after each variant. Instructions: "
         "Thies, 1 December 2026. Development data only for the comparison: training and validation stocks, windows whose "
         "last day is on or before 2018-12-31; 5 fold cross validation grouped by stock (seed 0), training on 4 folds with "
         "early stopping on 10% of their stocks, evaluation on the held out fold; real and sign flip null with the same "
         "stocks and folds. Each variant changes one thing from the base. Numbers: mean over the 5 folds, 90% interval "
         "mean $\\pm t_{0.95,4}\\,s/\\sqrt 5$ from the fold spread. Closure baseline: "
         "$\\frac{|\\tilde Y_M|}{\\sigma_{\\text{pre}}}\\left(1 - \\tfrac{1}{H}\\sum_{k=1}^{H}\\hat\\phi^{k}\\right)$ for each "
         "variant's own window, $H$ and screen. Aggregates: `results/narrative/cnn_crsp/v2/explore/`.*", "",
         "*Run history:* the first run (11:06) was stopped by Claude Code for low system memory after 4 variants. It was "
         "resumed with the memory stop disabled, 'screen: none' skipped, and a TCN added as a second architecture with "
         f"the same training settings: {P.get('tcn', 0):,} parameters against Phase3CNN's {P.get('cnn', 0):,}; dilations 1, "
         "2, 4, 8, 16, kernel 3, two causal convolutions per residual block, receptive field 125 days. The TCN with "
         "$H = 5$ was dropped before running, for time (Thies: the CNN with $H = 5$ was the weakest row, so the TCN version "
         "was unlikely to change the pick).", "",
         "## Summary", "",
         "Rank correlation with the target. \"Minus closure\" is the model's rank correlation minus the closure baseline's "
         "on the same windows; \"real minus null\" is the model's.", "",
         "| Variant | Windows (dev, real / null) | Closure real / null | CNN real / null | **CNN minus closure, real** | CNN minus closure, null | CNN real minus null | TCN real / null | **TCN minus closure, real** | TCN minus closure, null | TCN real minus null |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, label, _ in VARIANTS:
        c, tc = state["cnn"].get(name), state["tcn"].get(name)
        if name in SKIP:
            L.append(f"| {label} | skipped | | | | | | | | | |")
            continue
        if c is None and tc is None:
            L.append(f"| {label} | not run yet | | | | | | | | | |")
            continue
        r0 = c or tc
        S0 = r0["summary"]
        cells = [label, f"{r0['counts_real']['pass_jump_and_screen']:,} / {r0['counts_sign_flip']['pass_jump_and_screen']:,}",
                 f"{f0(S0['real_closure'])} / {f0(S0['sign_flip_closure'])}"]
        for r, a in ((c, "cnn"), (tc, "tcn")):
            if r is None:
                cells += [SKIP_ROWS.get((a, name), "not run yet"), "", "", ""]
                continue
            S = r["summary"]
            cells += [f"{f0(S['real_cnn'])} / {f0(S['sign_flip_cnn'])}", f"**{fm(S['cnn_minus_closure_real'])}**",
                      fm(S["cnn_minus_closure_null"]), fm(S["cnn_real_minus_null"])]
        L.append("| " + " | ".join(cells) + " |")
    L += ["", "## Pattern", "", state.get("pattern_text") or pattern(state), ""]
    if state.get("pick_note"):
        L += ["## The pick", "", state["pick_note"], ""]
    if state.get("test"):
        T = state["test"]
        f3 = lambda v: f"{v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})"
        A = T.get("arch", "cnn").upper()
        L += ["## Test period result of the pick", "",
              f"{A}, variant `{T['name']}`. Test stocks, windows from 2019; evaluation and decision rule of `DESIGN.md` (90% "
              f"intervals from 2,000 bootstrap resamples of test months). Test windows: real {T['real_counts']['test']['windows']:,} "
              f"({T['real_counts']['test']['stocks']} stocks), null {T['sign_flip_counts']['test']['windows']:,}. Epochs: real "
              f"{T['real_epochs']['epochs_run']} (best {T['real_epochs']['best_epoch']}), null {T['sign_flip_epochs']['epochs_run']} "
              f"(best {T['sign_flip_epochs']['best_epoch']}).", "",
              "| | Real | Null |", "|---|---|---|"]
        for k, lab in (("cnn_spearman", A), ("closure_spearman", "closure baseline"),
                       ("baseline2_linear_spearman", "four window features"), ("cnn_partial_trend", f"{A}, given trend")):
            L.append(f"| {lab} | {f3(T['metrics']['real'][k])} | {f3(T['metrics']['sign_flip'][k])} |")
        L += ["", "| Difference | Value |", "|---|---|"]
        L += [f"| {k.replace('cnn', A)} | {f3(v)} |" for k, v in T["differences"].items()]
        L += ["", f"**Decision rule:** beats closure {T['verdict']['beats_closure']}, beats four features "
              f"{T['verdict']['beats_four_features']}, beats null {T['verdict']['beats_null']}, given trend "
              f"{T['verdict']['beats_null_given_trend']}: **{'counts' if T['verdict']['counts'] else 'does not count'}**.", ""]
    L += ["## Details per row", ""]
    for name, label, arch, r in rows_all(state):
        c, n = r["counts_real"], r["counts_sign_flip"]
        L.append(f"* **{arch.upper()}, {label}** ({r['seconds']} s): development windows real {c['windows']:,}, after the jump "
                 f"filter {c['pass_jump']:,}, after the screen {c['pass_jump_and_screen']:,} ({c['stocks']:,} stocks); null after "
                 f"the screen {n['pass_jump_and_screen']:,}. Epochs real {r['epochs']['real']}, null {r['epochs']['sign_flip']}. "
                 f"Closure real minus null {fm(r['summary']['closure_real_minus_null'])}.")
    MD.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    RES.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"start": time.time()}
    if "variants" in state:                                  # the first run's CNN rows
        state["cnn"] = state.pop("variants")
    state.setdefault("cnn", {})
    state.setdefault("tcn", {})
    state["params"] = {"cnn": n_params(_MAKE_CNN(3, 0)), "tcn": n_params(make_tcn(3, 0))}
    save = lambda: STATE.write_text(json.dumps(state, indent=1, default=float), encoding="utf-8")
    save()
    write_md(state)
    D = b2.load_inputs()
    first = ["base", "closure_scalars", "n60", "h5"]          # the CNN rows of the first run
    order = [(n, a) for n, _, _ in VARIANTS if n not in SKIP and n not in first for a in ("cnn", "tcn")]
    order += [(n, "tcn") for n in first]
    order = [x for x in order if (x[1], x[0]) not in SKIP_ROWS]
    for name, arch in order:
        if name in state[arch]:
            continue
        change = dict(VARIANTS[[v[0] for v in VARIANTS].index(name)][2])
        print(f"{arch} {name}", flush=True)
        r = cv(name, {**BASE, **change, "arch": arch}, D)
        state[arch][name] = r
        (RES / f"{arch}_{name}.json").write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
        save()
        write_md(state)
        print(f"{arch} {name} done in {r['seconds']} s: minus closure {fm(r['summary']['cnn_minus_closure_real'], 4)}", flush=True)
    if "test" not in state and "pick_note" not in state:
        q = [x for x in rows_all(state) if qualifies(x[3])]
        if not q:
            state["pick_note"] = ("**No row qualifies.** The rule: the model's gap over the closure baseline must be larger on "
                                  "real data than on the null (means over folds), and its real minus null interval must lie "
                                  "above 0. No CNN or TCN row meets both, so the test period was not opened.")
        else:
            name, label, arch, r = max(q, key=lambda x: x[3]["summary"]["cnn_minus_closure_real"]["mean"])
            S = r["summary"]
            state["pick_note"] = (f"**Picked on the development data, before the test run:** {arch.upper()}, `{name}` ({label}): "
                                  f"minus closure {fm(S['cnn_minus_closure_real'])} on real against {fm(S['cnn_minus_closure_null'])} "
                                  f"on the null, real minus null {fm(S['cnn_real_minus_null'])}. Qualifying rows: "
                                  + ", ".join(f"{a.upper()} `{v}`" for v, _, a, _ in q)
                                  + "; the pick has the largest gap over the closure baseline on real data among them. "
                                  f"Recorded at {time.strftime('%H:%M')}; the test run follows.")
            save()
            write_md(state)
            change = dict(VARIANTS[[v[0] for v in VARIANTS].index(name)][2])
            state["test"] = {**test_pick(name, {**BASE, **change, "arch": arch}, D), "arch": arch}
            (RES / "test_pick.json").write_text(json.dumps(state["test"], indent=1, default=float), encoding="utf-8")
        save()
        write_md(state)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
