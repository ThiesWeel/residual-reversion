"""Target 2 (DESIGN.md, "Target 2"), step 2: build the CRSP windows for one sample. Claude, 1 December 2026.

  python narrative/cnn_crsp/build_t2.py SAMPLE        SAMPLE: real | sign_flip
Windows every 20 days, H = 10 (fit days 1 to 116), no detrending, the 8 sigma_pre jump filter and the half life
under 10 days screen on the fit days; target 2 (closure in sigma_pre units), the closure baseline, the four features
and the trend strength. Same stocks, stretches, split and sign flips as build2.py.
Writes to outputs/narrative/cnn_crsp/v2/ (private, CRSP derived): t2_meta_<SAMPLE>.npz (windows passing the jump
filter and the screen, with `counts` of every stage), t2_Wf_<SAMPLE>.npy and t2_mvr_<SAMPLE>.npy (float32).
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
import build2 as b2  # noqa: E402
import cnn2lib as c2  # noqa: E402
import cnnlib as cl  # noqa: E402
import prechecks_t2 as pt  # noqa: E402

H, M = pt.H, pt.M
c2.STEP = pt.STEP2           # windows every 20 days (starts_of reads the module's STEP)


def build(sample: str):
    t0 = time.time()
    D = b2.load_inputs()
    V, dates, perm = D["V"], D["dates"], D["perm"]
    sp = b2.split_stocks(V, perm)
    meta, Wl, Ml = {}, [], []
    cnt = {"windows": 0, "pass_jump": 0, "pass_jump_and_screen": 0}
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
            Wfull = np.cumsum(x)[st[:, None] + np.arange(c2.N)[None, :]]
            y = pt.target2(Wfull, w["sig_pre"])
            ok = w["ok"] & np.isfinite(y)
            keep = ok & w["jump_ok"] & c2.screen(w["phi"], "hl10")
            cnt["windows"] += int(ok.sum())
            cnt["pass_jump"] += int((ok & w["jump_ok"]).sum())
            cnt["pass_jump_and_screen"] += int(keep.sum())
            if not keep.any():
                continue
            g0 = (s0 + st)[keep]
            cx = c2.context_block(g0, M, D["mvol"], None, None, None)
            Wk = w["Wf"][keep]
            Wl.append(Wk)
            Ml.append(cx["mvr"])
            rec = {"sid": np.full(len(g0), p, dtype=np.int64), "g0": g0, "d1": dates[g0], "dscore": dates[g0 + M],
                   "dlast": dates[g0 + c2.N - 1], "stock_part": np.full(len(g0), sp[p]), "y": y[keep],
                   "closure": pt.closure_baseline(Wk.astype(float), w["sig_pre"][keep], w["phi"][keep]),
                   "sig_pre": w["sig_pre"][keep], **{k: w[k][keep] for k in ("phi", "hit_rate", "zero_crossings", "tabs", "drift_sd")}}
            for k, v in rec.items():
                meta.setdefault(k, []).append(v)
    meta = {k: np.concatenate(v) for k, v in meta.items()}
    meta["part"] = c2.part_of(meta["stock_part"], meta["d1"], meta["dscore"], meta["dlast"]).astype(str)
    meta["stock_part"] = meta["stock_part"].astype(str)
    meta["counts"] = np.array([cnt["windows"], cnt["pass_jump"], cnt["pass_jump_and_screen"]])
    np.save(c2.PRIVATE / f"t2_Wf_{sample}.npy", np.concatenate(Wl))
    del Wl
    np.save(c2.PRIVATE / f"t2_mvr_{sample}.npy", np.concatenate(Ml))
    del Ml
    np.savez(c2.PRIVATE / f"t2_meta_{sample}.npz", **meta)
    print(f"{sample}: {cnt}; parts {dict(zip(*np.unique(meta['part'], return_counts=True)))}; "
          f"{len(np.unique(meta['sid'])):,} stocks ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    s = sys.argv[1]
    if (c2.PRIVATE / f"t2_meta_{s}.npz").exists():
        print("done before")
        sys.exit(0)
    if b2.free_gb() < b2.MIN_FREE_GB:
        print(f"paused: {b2.free_gb():.1f} GB free", flush=True)
        sys.exit(3)
    build(s)
