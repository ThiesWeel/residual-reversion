"""The search's holdout (SEARCH.md): the test stocks' windows that end by 2018, built like the search set.
5 December 2026.

  python narrative/cnn_assess/holdout.py          the holdout
  python narrative/cnn_assess/holdout.py late     confirmation 2 of try 12 (SEARCH.md): the search stocks' (train and
                                                  val stocks') windows scored from 2019 on, which explore_t2.build drops

Loops as explore_t2.build (N 126, H 10, the A&L screen, the same sign flip seeds) but keeps only the test stocks'
windows whose last day is by 2018, which explore_t2.build drops. Writes the cache style file
outputs/narrative/cnn_crsp/v2/explore/holdout_N126_H10_al_<SAMPLE>.npz, then build.build adds a, A, B, C and Bch and
writes outputs/narrative/cnn_assess/win_holdout_<SAMPLE>.npz (private, CRSP derived).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "narrative" / "cnn_crsp"), str(ROOT)]
import build2 as b2  # noqa: E402
import cnn2lib as c2  # noqa: E402
import cnnlib as cl  # noqa: E402
import build  # noqa: E402

N, H = 126, 10
M = N - H
SAMPLES = ("real", "sign_flip")


def windows(sample: str, D: dict, which: str = "holdout") -> dict:
    V, dates, perm = D["V"], D["dates"], D["perm"]
    sp = b2.split_stocks(V, perm)
    out = {}
    for j, p in enumerate(perm):
        p = int(p)
        if (sp.get(p) != "test") if which == "holdout" else (sp.get(p) not in ("train", "val")):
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
            g0 = s0 + st
            dlast = dates[g0 + N - 1]
            when = (dlast <= c2.VAL_END) if which == "holdout" else (dates[g0 + M] >= c2.TEST_START)
            keep = w["ok"] & np.isfinite(y) & w["jump_ok"] & c2.screen(w["phi"], "al") & when
            if not keep.any():
                continue
            cx = c2.context_block(g0[keep], M, D["mvol"], D["disp"], D["turn"][:, j], D["cap"][:, j])
            gap = np.abs(Y[keep, M - 1]) / w["sig_pre"][keep]
            phi = w["phi"][keep]
            rec = {"sid": np.full(keep.sum(), p), "stock_part": np.full(keep.sum(), sp[p]), "d1": dates[g0[keep]],
                   "dscore": dates[g0[keep] + M], "dlast": dlast[keep], "dev": np.zeros(keep.sum(), bool),
                   "y": y[keep], "closure": gap * (1 - np.mean(phi[:, None] ** np.arange(1, H + 1)[None, :], 1)),
                   "gap": gap, "sig_pre": w["sig_pre"][keep], "Wf": w["Wf"][keep], "mvr": cx["mvr"],
                   **{k: w[k][keep] for k in ("phi", "hit_rate", "zero_crossings", "tabs", "drift_sd")}}
            for k, v in rec.items():
                out.setdefault(k, []).append(v)
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["part"] = np.full(len(out["y"]), which)
    return out


def main(which: str = "holdout"):
    D = b2.load_inputs()
    c2.N = N
    for s in SAMPLES:
        W = windows(s, D, which)
        np.savez(build.CACHE / f"{which}_N126_H10_al_{s}.npz", **W)
        print(s, which, "windows", len(W["y"]), "stocks", len(np.unique(W["sid"])), "scored", W["dscore"].min(),
              "to", W["dscore"].max(), flush=True)
        del W
        build.build(s, src=f"{which}_N126_H10_al_{s}.npz", dst=f"win_{which}_{s}.npz")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "holdout")
