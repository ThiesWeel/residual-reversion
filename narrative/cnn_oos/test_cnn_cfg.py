"""The CNN config rules hold, and run 1's config sets the run 1 values (Claude)."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
import cnn_cfg  # noqa: E402


def test_run1_equals_the_working_config_and_the_rule_is_locked():
    cfg, _ = cnn_cfg.load(cnn_cfg.RUN1)
    assert cnn_cfg.diff(cfg) == []
    with pytest.raises(ValueError):
        cnn_cfg.check_locked(dict(cfg, rule_main_variant="v3"))


def test_save_needs_a_reason_per_change(tmp_path):
    cfg, meta = cnn_cfg.load()
    cfg["torch_seed"] = 1
    with pytest.raises(ValueError):
        cnn_cfg.save_run(cfg, meta, {}, tmp_path / "c.yaml")
    p = cnn_cfg.save_run(cfg, meta, {"torch_seed": "seed spread"}, tmp_path / "c.yaml")
    assert cnn_cfg.load(p)[0]["torch_seed"] == 1


def test_run1_config_sets_the_module_defaults():
    import build as b
    import train as tr
    cfg, _ = cnn_cfg.load(cnn_cfg.RUN1)
    before = (b.N, b.M, b.STEP, b.V2_CAP, b.V3_PRE, tr.BATCH, tr.MAX_EPOCHS, tr.HUBER_D, tuple(tr.CLIP_PCT), tr.SEED)
    b.apply_config(cfg)
    tr.apply_config(cfg)
    assert (b.N, b.M, b.STEP, b.V2_CAP, b.V3_PRE, tr.BATCH, tr.MAX_EPOCHS, tr.HUBER_D, tuple(tr.CLIP_PCT), tr.SEED) == before
