"""Load, compare and save configs of the CNN on an out-of-sample target (cnn_config.yaml). Written by Claude.

Each setting maps to {value, does, original, chosen_by}. load() gives a flat dict of values and the comments;
diff() compares with run 1 (cnn_config_run1.yaml, read only); save_run() writes a new config only with a reason
for every changed setting and refuses a change to the decision rule (rule_* settings).
"""
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
BASE = HERE / "cnn_config.yaml"
RUN1 = HERE / "cnn_config_run1.yaml"
LOCKED = ("rule_metric", "rule_main_variant", "rule_conditions")


def load(path=BASE):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {k: v["value"] for k, v in raw.items()}, {k: {f: v.get(f, "") for f in ("does", "original", "chosen_by")}
                                                     for k, v in raw.items()}


def run_name(path) -> str:
    stem = Path(path).stem
    return stem[len("cnn_config_"):] if stem.startswith("cnn_config_") else "run1"


def diff(cfg, ref=None) -> list:
    ref = ref if ref is not None else load(RUN1)[0]
    keys = list(ref) + [k for k in cfg if k not in ref]
    return [(k, ref.get(k, "(not in run 1)"), cfg.get(k, "(missing)")) for k in keys if cfg.get(k) != ref.get(k)]


def table(cfg, meta, ref=None) -> pd.DataFrame:
    ref = ref if ref is not None else load(RUN1)[0]
    return pd.DataFrame([{"setting": k, "value": v, "differs_from_run1": "yes" if ref.get(k) != v else "",
                          "does": meta.get(k, {}).get("does", ""), "original (your PoC)": meta.get(k, {}).get("original", ""),
                          "chosen by": meta.get(k, {}).get("chosen_by", ""), "locked": "locked" if k in LOCKED else ""}
                         for k, v in cfg.items()])


def check_locked(cfg, ref=None):
    ref = ref if ref is not None else load(RUN1)[0]
    bad = [k for k in LOCKED if cfg.get(k) != ref.get(k)]
    if bad:
        raise ValueError(f"the decision rule is locked; these settings differ from run 1: {bad}")


def save_run(cfg, meta, reasons, path, name="Run 2") -> Path:
    check_locked(cfg)
    d = diff(cfg)
    missing = [k for k, _, _ in d if not str(reasons.get(k, "")).strip()]
    if missing:
        raise ValueError(f"give a reason for every changed setting; missing: {missing}")
    if not d:
        raise ValueError("nothing differs from run 1; there is nothing to rerun")
    lines = [f"# {name}: a config saved from notebooks/cnn_procedure/cnn_procedure.ipynb on {date.today()}.",
             "# Changes against run 1 (cnn_config_run1.yaml), each with your reason:"]
    lines += [f"#   {k}: {old} -> {new}   reason: {reasons[k]}" for k, old, new in d]
    lines.append("# Every other setting is run 1's. The decision rule is unchanged.")
    body = {}
    for k, v in cfg.items():
        m = dict(meta.get(k, {"does": "", "original": "", "chosen_by": ""}))
        if any(k == x for x, _, _ in d):
            m["chosen_by"] = f"you ({name}: {reasons[k]})"
        body[k] = {"value": v, **m}
    Path(path).write_text("\n".join(lines) + "\n" + yaml.safe_dump(body, sort_keys=False, allow_unicode=True, width=200),
                          encoding="utf-8")
    return Path(path)


def paths(cfg_path):
    """Where a run's private files and aggregates go: run 1 keeps the original folders."""
    root = HERE.parents[1]
    name = run_name(cfg_path)
    priv = root / "outputs" / "narrative" / "cnn_oos"
    res = root / "results" / "narrative" / "cnn_oos"
    if name != "run1":
        priv, res = priv / name, res / name
    return name, priv, res
