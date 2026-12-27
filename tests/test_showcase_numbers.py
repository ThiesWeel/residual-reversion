"""The public README and notebooks are private and clean.

The README and the notebooks below are edited directly; their builders were removed on 6 December 2026, so the
checks that compared them with a template are gone. What stays: no local home path and no en or em dash in the
README or a notebook, every figure the README shows exists in figures/, and every notebook ran without an error.
"""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8") + "\n" + (ROOT / "WRITEUP.md").read_text(encoding="utf-8")
LOCAL_PATH = re.compile(r"[A-Za-z]:(\\\\|\\|/)Users(\\\\|\\|/)")
NOTEBOOKS = ["01_methods.ipynb", "01b_effect_of_regime_history.ipynb", "02_assessing_ou.ipynb"]


def test_readme_figures_exist_and_are_local():
    figures = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", README)
    assert figures, "the README shows no figures"
    for f in figures:
        assert f.startswith("figures/") and (ROOT / f).exists(), f


def test_readme_is_private_and_dash_free():
    assert not LOCAL_PATH.search(README)
    assert not re.search("[–—]", README)


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_executed_cleanly_and_private(name):
    nb = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    outs = [o for c in nb["cells"] if c["cell_type"] == "code" for o in c.get("outputs", [])]
    assert not [o for o in outs if o.get("output_type") == "error" or o.get("name") == "stderr"]
    assert all(c.get("execution_count") for c in nb["cells"] if c["cell_type"] == "code")
    text = json.dumps(nb, ensure_ascii=False)
    assert not LOCAL_PATH.search(text), "a local home path in the notebook"
    assert not re.search("[–—]", re.sub(r'"image/png": "[^"]*"', "", text))
