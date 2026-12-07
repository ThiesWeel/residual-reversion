"""The HMM notebook states only numbers that match their source files.

Each markdown cell of notebooks/03_hmm.ipynb is rebuilt from its template in the
builder (narrative/route/make_hmm_presentation.py) with the numbers
the builder computes now from the public results files, and must equal the notebook: a changed result, or a number
edited by hand in the notebook, fails here. The templates may not contain a decimal or a percentage outside math (those
must come from a placeholder). The notebooks must be executed, without errors, local paths or dashes.
"""
import importlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILDERS = {"hmm": ("narrative/route", "make_hmm_presentation")}   # cnn_tcn merged into 02_assessing_ou by hand
LOCAL_PATH = re.compile(r"[A-Za-z]:(\\\\|\\|/)Users(\\\\|\\|/)")
# The HMM numbers use the models of a private repository next to this one (narrative/route/hmm_lib.py), so the
# check that recomputes them runs only where that repository is present, not on GitHub's runners.
NEEDS = {"hmm": ROOT.parent / "Cointegration-Algorithm" / "scripts" / "hmm_level.py"}


def builder(name):
    folder, module = BUILDERS[name]
    sys.path.insert(0, str(ROOT / folder))
    return importlib.import_module(module)


def numbers(b):
    return b.numbers() if hasattr(b, "numbers") else b.show.numbers()


def notebook(b):
    return json.loads(b.OUT.read_text(encoding="utf-8"))


def strip_math(t):
    return re.sub(r"\$\$.*?\$\$|\$[^$]*\$", " ", t, flags=re.S)


@pytest.mark.parametrize("name", list(BUILDERS))
def test_markdown_matches_the_current_numbers(name):
    if name in NEEDS and not NEEDS[name].exists():
        pytest.skip(f"needs {NEEDS[name].relative_to(ROOT.parent).as_posix()}, a private repository")
    b = builder(name)
    N = numbers(b)
    expected = [b.render(s, N) for kind, s in b.CELLS if kind == "md"]
    got = ["".join(c["source"]) for c in notebook(b)["cells"] if c["cell_type"] == "markdown"]
    assert got == expected, f"rebuild the notebook from {BUILDERS[name][1]}.py"


@pytest.mark.parametrize("name", list(BUILDERS))
def test_no_literal_results_in_the_text(name):
    b = builder(name)
    for kind, s in b.CELLS:
        if kind == "md":
            m = re.search(r".{0,40}(\d+\.\d+|\d+\s?%).{0,20}", b.PLACEHOLDER.sub(" ", strip_math(s)))
            assert m is None, m.group(0)


@pytest.mark.parametrize("name", list(BUILDERS))
def test_code_lines_fit_the_page(name):
    b = builder(name)
    long = [line for kind, s in b.CELLS if kind == "code" for line in s.splitlines() if len(line) > 100]
    assert not long, long


@pytest.mark.parametrize("name", list(BUILDERS))
def test_executed_cleanly_and_private(name):
    nb = notebook(builder(name))
    outs = [o for c in nb["cells"] if c["cell_type"] == "code" for o in c.get("outputs", [])]
    assert not [o for o in outs if o.get("output_type") == "error" or o.get("name") == "stderr"]
    assert all(c.get("execution_count") for c in nb["cells"] if c["cell_type"] == "code")
    text = json.dumps(nb, ensure_ascii=False)
    assert not LOCAL_PATH.search(text), "a local home path in the notebook"
    assert not re.search("[–—]", re.sub(r'"image/png": "[^"]*"', "", text))
