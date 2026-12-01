"""The config driven rerun reproduces Rerun 3 exactly, and the config rules hold (Claude)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import hmm_cfg  # noqa: E402

STORED = HERE.parents[1] / "outputs" / "narrative" / "hmm3"


def test_rerun3_config_equals_the_working_config_and_rule_is_locked():
    cfg, meta = hmm_cfg.load(hmm_cfg.RERUN3)
    assert hmm_cfg.diff(cfg) == []
    bad = dict(cfg, rule_share=0.3)
    with pytest.raises(ValueError):
        hmm_cfg.check_locked(bad)


def test_save_refuses_without_reasons(tmp_path):
    # start from the frozen Rerun 3 config: the working hmm_config.yaml may already hold changes (30 Nov: spread b only)
    cfg, meta = hmm_cfg.load(hmm_cfg.RERUN3)
    cfg["restarts"] = 5
    with pytest.raises(ValueError):
        hmm_cfg.save_rerun(cfg, meta, {}, tmp_path / "x.yaml")
    p = hmm_cfg.save_rerun(cfg, meta, {"restarts": "check restart stability"}, tmp_path / "x.yaml")
    new, _ = hmm_cfg.load(p)
    assert new["restarts"] == 5 and [k for k, _, _ in hmm_cfg.diff(new)] == ["restarts"]


@pytest.mark.skipif(not (STORED / "PSX_VLO_a_s63.parquet").exists(), reason="Rerun 3 scores not on this machine")
def test_config_runner_reproduces_rerun3_scores_on_two_folds(tmp_path):
    import run_hmm_config as rc
    cfg, _ = hmm_cfg.load(hmm_cfg.RERUN3)
    pairs = pd.read_csv(HERE.parents[1] / "results" / "narrative" / "route" / "clean_pairs.csv").set_index("pair")
    for variant in ("a", "b"):
        row = {"pair": "PSX_VLO", "ticker_a": "PSX", "ticker_b": "VLO", "alpha": pairs.loc["PSX_VLO", "alpha"],
               "beta": pairs.loc["PSX_VLO", "beta"]}
        rc.run_task((cfg, row, variant, tmp_path, 2))
        new = pd.read_parquet(tmp_path / f"PSX_VLO_{variant}_s63.parquet")
        old = pd.read_parquet(STORED / f"PSX_VLO_{variant}_s63.parquet")
        old = old[old.fold < 2]
        m = old.merge(new, on=["fold", "model", "day"], suffixes=("_old", "_new"))
        assert len(m) == len(old) == len(new)
        assert np.array_equal(m.ls_old.values, m.ls_new.values)
        assert np.array_equal(m.crps_old.values, m.crps_new.values)
