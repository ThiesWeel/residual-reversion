"""Phase 3 preparation: the judges' extra signals for the 1985 to 1998 windows, built as for 1999 to 2025. 6 December 2026.

  python narrative/cnn_assess/early_signals.py check       the PCA redone per date against the stored early residuals
  python narrative/cnn_assess/early_signals.py env         A: outside the model (environment/e1_features.py's stock
                                                           features and the 21 day cross sectional dispersion)
  python narrative/cnn_assess/early_signals.py features    B: the residualization (features.build on the early panel)
  python narrative/cnn_assess/early_signals.py windows     adds a, A, B, C, Bch and E to win_early_<SAMPLE>.npz

Every step uses the same code as for 1999 to 2025 (envlib.stock_features, features.build, build.ou_scalars,
build_place.beta_of) on the early panel (outputs/crsp/panel_top25_1984_1998.pkl, residuals_early_k18.pkl).
Writes, private (CRSP derived, per stock): outputs/narrative/cnn_assess/early/ and
outputs/narrative/cnn_assess/win_early_all_<SAMPLE>.npz. Prints only counts and coverage. No model is trained or
scored here.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "narrative" / "cnn_crsp"), str(ROOT / "environment"), str(ROOT)]
import build as bd  # noqa: E402
import build_place as bp  # noqa: E402
import cnn2lib as c2  # noqa: E402
import features as fe  # noqa: E402
from residual_reversion.config import CRSP_DB_PATH, OUT_DIR  # noqa: E402

EARLY = bd.PRIV / "early"
PANEL = OUT_DIR / "panel_top25_1984_1998.pkl"
RESID = OUT_DIR / "residuals_early_k18.pkl"
FIELDS = {"dlyprc": "prc", "dlyvol": "vol", "dlyhigh": "high", "dlylow": "low", "dlybid": "bid",
          "dlyask": "ask", "dlyopen": "open", "shrout": "shrout"}
A_FEATS = ("rv21", "turn5", "spread5", "amihud21", "corr21")


def load_D():
    """features.load on the early panel."""
    p = pd.read_pickle(PANEL)
    r = p["ret"].values
    x = (r - p["rf"].values[:, None]).astype(np.float64)
    D = {"x": x, "r": r, "rf": p["rf"].values, "elig": p["eligible"].values.astype(bool),
         "dates": p["ret"].index.values, "perm": np.asarray(p["ret"].columns).astype(np.int64)}
    del p
    dY = pd.read_pickle(RESID)["dY"]
    assert np.array_equal(np.asarray(dY.columns).astype(np.int64), D["perm"])
    D["dY"] = dY.values.astype(np.float32)
    del dY
    D["finite"] = np.isfinite(D["x"])
    D["counts"] = np.vstack([np.zeros(x.shape[1], dtype=np.int32), np.cumsum(D["finite"], axis=0, dtype=np.int32)])
    return D


def env():
    """Group A as environment/e1_features.py, for the early panel."""
    import duckdb
    import envlib
    t0 = time.time()
    EARLY.mkdir(parents=True, exist_ok=True)
    p = pd.read_pickle(PANEL)
    ret, elig, market = p["ret"], p["eligible"], p["market"]
    del p
    dates, cols = ret.index, ret.columns
    T, N = ret.shape
    out = {n: np.lib.format.open_memmap(EARLY / f"feat_{n}.npy", "w+", np.float32, (T, N)) for n in A_FEATS}
    con = duckdb.connect(str(CRSP_DB_PATH), read_only=True)
    try:
        for c0 in range(0, N, 600):
            sub = cols[c0:c0 + 600]
            df = con.execute(f"""select permno, dlycaldt, {', '.join(FIELDS)} from dsf_v2
                                 where permno in (select unnest(?)) and dlycaldt between ? and ?""",
                             [[int(x) for x in sub], str(dates[0].date()), str(dates[-1].date())]).df()
            df["dlycaldt"] = pd.to_datetime(df["dlycaldt"])
            raw = {name: df.pivot_table(index="dlycaldt", columns="permno", values=f, aggfunc="last")
                   .reindex(index=dates, columns=sub).astype(float) for f, name in FIELDS.items()}
            feats = envlib.stock_features(raw, ret[sub], market)
            for n in A_FEATS:
                out[n][:, c0:c0 + 600] = feats[n].values.astype(np.float32)
            print(f"  stocks {c0 + len(sub)}/{N}  {time.time() - t0:.0f}s", flush=True)
    finally:
        con.close()
    for m in out.values():
        m.flush()
    xs = ret.where(elig).std(axis=1)
    disp21 = envlib.rolling_mean(xs.to_frame(), 21).iloc[:, 0]
    pd.DataFrame({"disp21": disp21}).to_csv(EARLY / "market.csv")
    print(f"env done ({time.time() - t0:.0f}s)", flush=True)


def windows():
    """build.build and build_place.build for the early windows (their code, the early axes)."""
    p = pd.read_pickle(PANEL)
    dates = p["ret"].index.values.astype("datetime64[D]")
    perm = np.asarray(p["ret"].columns).astype(np.int64)
    rf = p["rf"].values
    x = p["ret"].values - rf[:, None]
    m = p["market"].values - rf
    ind = p["industry"]
    del p
    order = np.argsort(perm)
    feat = {n: np.load(EARLY / f"feat_{n}.npy", mmap_mode="r") for n in A_FEATS}
    disp = pd.read_csv(EARLY / "market.csv", index_col=0)["disp21"].to_numpy()
    mk = np.load(EARLY / "market_B.npz", allow_pickle=True)
    assert np.array_equal(mk["dates"].astype("datetime64[D]"), dates) and len(disp) == len(dates)
    per = {n: np.load(EARLY / f"{n}.npy", mmap_mode="r") for n in ("r2f", "ldrift", "leak")}
    for sample in ("real", "sign_flip"):
        W = dict(np.load(bd.PRIV / f"win_early_{sample}.npz", allow_pickle=True))
        g0 = np.searchsorted(dates, W["d1"].astype("datetime64[D]"))
        assert np.array_equal(dates[g0], W["d1"].astype("datetime64[D]"))
        j = order[np.searchsorted(perm[order], W["sid"].astype(np.int64))]
        assert np.array_equal(perm[j], W["sid"].astype(np.int64))
        gl = g0 + bd.M - 1                                                  # the last fit day
        C, phi = bd.ou_scalars(W["Wf"], W["gap"], W["closure"], W["hit_rate"], W["zero_crossings"], W["tabs"])
        assert np.allclose(phi, W["phi"], atol=1e-6), "phi differs from the windows"
        A = np.column_stack([bd.positive_log(feat["rv21"][gl, j]), feat["turn5"][gl, j].astype(np.float64),
                             bd.positive_log(feat["spread5"][gl, j]), feat["amihud21"][gl, j].astype(np.float64),
                             feat["corr21"][gl, j].astype(np.float64), disp[gl]])
        blocks = [mk["s50"][gl - 50 * (4 - b)] for b in range(5)]
        B = np.column_stack([*blocks, mk["top18"][gl], mk["mismatch"][gl], per["r2f"][gl, j], per["ldrift"][gl, j],
                             per["leak"][gl, j], mk["rescorr20"][gl]])
        fit = g0[:, None] + np.arange(bd.M)[None, :]
        Bch = np.stack([mk["s20"][fit], mk["drift20"][fit]], 1).astype(np.float32)
        code = ind[gl, j].astype(int)
        E = np.zeros((len(gl), len(bp.E_NAMES)))
        okc = (code >= 0) & (code < bp.N_IND)
        E[np.flatnonzero(okc), code[okc]] = 1.0
        E[:, -1] = bp.beta_of(x, m, gl, j)
        W.update(A=A.astype(np.float32), B=B.astype(np.float32), C=C.astype(np.float32), Bch=Bch,
                 E=E.astype(np.float32), A_names=bd.A_NAMES, B_names=bd.B_NAMES, C_names=bd.C_NAMES,
                 Bch_names=bd.BCH_NAMES, E_names=bp.E_NAMES)
        np.savez(bd.PRIV / f"win_early_all_{sample}.npz", **W)                       # private (CRSP)
        cover = {n: round(float(np.isfinite(v).mean()), 3) for n, v in
                 [*zip(bd.A_NAMES, A.T), *zip(bd.B_NAMES, B.T), *zip(bd.C_NAMES, C.T), ("beta252", E[:, -1])]}
        print(sample, "windows", len(gl), "share finite:", cover, flush=True)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "check":
        D = load_D()
        T = D["x"].shape[0]
        for t in (fe.WIN + 10, T // 2, T - 5):
            print(t, str(D["dates"][t])[:10], "max abs diff", fe.residual_check(D, t), flush=True)
    elif what == "env":
        env()
    elif what == "features":
        EARLY.mkdir(parents=True, exist_ok=True)
        fe.PRIV = EARLY
        fe.build(load_D())
    elif what == "windows":
        windows()
