"""Load, compare and save HMM configs (hmm_config.yaml). Written by Claude.

A config file maps each setting to {value, does, original, chosen_by}. load() returns the values (a flat
dict: cfg["states"] = [...]) and the comments; diff() compares values with Rerun 3's
(hmm_config_rerun3.yaml, read only); save_rerun() writes a new config only with a reason for every changed
setting, and refuses any change to the decision rule (R3-9, the rule_* settings).
"""
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
BASE = HERE / "hmm_config.yaml"
RERUN3 = HERE / "hmm_config_rerun3.yaml"
LOCKED = ("rule_metric", "rule_model", "rule_baselines", "rule_share", "rule_both_variants", "rule_min_pairs",
          "dm_newey_west_lag")


def load(path=BASE):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = {k: v["value"] for k, v in raw.items()}
    meta = {k: {f: v.get(f, "") for f in ("does", "original", "chosen_by")} for k, v in raw.items()}
    return cfg, meta


def diff(cfg: dict, ref: dict | None = None) -> list:
    """[(setting, Rerun 3 value, current value)] for every setting that differs (or is new or missing)."""
    ref = ref if ref is not None else load(RERUN3)[0]
    keys = list(ref) + [k for k in cfg if k not in ref]
    return [(k, ref.get(k, "(not in Rerun 3)"), cfg.get(k, "(missing)")) for k in keys if cfg.get(k) != ref.get(k)]


def table(cfg: dict, meta: dict, ref: dict | None = None) -> pd.DataFrame:
    ref = ref if ref is not None else load(RERUN3)[0]
    rows = []
    for k, v in cfg.items():
        m = meta.get(k, {})
        rows.append({"setting": k, "value": v, "differs_from_rerun3": "yes" if ref.get(k) != v else "",
                     "does": m.get("does", ""), "original (hmm_level.py)": m.get("original", ""), "chosen by": m.get("chosen_by", ""),
                     "locked": "locked" if k in LOCKED else ""})
    return pd.DataFrame(rows)


def check_locked(cfg: dict, ref: dict | None = None):
    ref = ref if ref is not None else load(RERUN3)[0]
    changed = [k for k in LOCKED if cfg.get(k) != ref.get(k)]
    if changed:
        raise ValueError(f"the decision rule (R3-9) is locked; these settings differ from Rerun 3: {changed}")


def save_rerun(cfg: dict, meta: dict, reasons: dict, path: Path, name: str = "Rerun 4") -> Path:
    """Write a config for a new rerun: refuses without a reason for every changed setting, or with a changed rule."""
    check_locked(cfg)
    d = diff(cfg)
    missing = [k for k, _, _ in d if not str(reasons.get(k, "")).strip()]
    if missing:
        raise ValueError(f"give a reason for every changed setting; missing: {missing}")
    if not d:
        raise ValueError("nothing differs from Rerun 3; there is nothing to rerun")
    lines = [f"# {name}: a config saved from notebooks/hmm_procedure/hmm_procedure.ipynb on {date.today()}.",
             "# Changes against Rerun 3 (hmm_config_rerun3.yaml), each with your reason:"]
    for k, old, new in d:
        lines.append(f"#   {k}: {old} -> {new}   reason: {reasons[k]}")
    lines.append("# Every other setting is Rerun 3's. The decision rule (R3-9) is unchanged.")
    body = {}
    for k, v in cfg.items():
        m = dict(meta.get(k, {"does": "", "original": "", "chosen_by": ""}))
        if any(k == x for x, _, _ in d):
            m["chosen_by"] = f"you ({name}: {reasons[k]})"
        body[k] = {"value": v, **m}
    text = "\n".join(lines) + "\n" + yaml.safe_dump(body, sort_keys=False, allow_unicode=True, width=200)
    Path(path).write_text(text, encoding="utf-8")
    return Path(path)


def header(path) -> list:
    """The '#' header lines of a saved config (its changes and reasons)."""
    return [l[2:] for l in Path(path).read_text(encoding="utf-8").splitlines() if l.startswith("# ")]
