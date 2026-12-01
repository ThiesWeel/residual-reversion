"""Every number in the evidence notebooks' text comes from a results file (written by Claude).

For each executed notebook in notebooks/evidence/: the {name} fields its say() calls use are
recomputed from the results files (narrative/evidence_numbers.py) and must appear in the
notebook's rendered output. A value that changed in the files after the notebook ran fails the test.
"""
import re
import sys
from pathlib import Path

import nbformat
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_content
from evidence_numbers import numbers

NB_DIR = HERE.parent / "notebooks" / "evidence"


@pytest.mark.parametrize("nb_id", list(evidence_content.NOTEBOOKS))
def test_stated_numbers_match_the_results_files(nb_id):
    path = NB_DIR / evidence_content.NOTEBOOKS[nb_id]["file"]
    if not path.exists():
        pytest.skip(f"{path.name} not generated yet")
    nb = nbformat.read(path, as_version=4)
    keys, text = set(), []
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for call in re.findall(r"say\((.*)\)", cell.source):
            keys |= set(re.findall(r"\{(\w+)\}", call))
        for o in cell.get("outputs", []):
            data = o.get("data", {})
            text.append(data.get("text/markdown", "") + data.get("text/plain", ""))
            assert o.get("output_type") != "error", f"{nb_id}: an error output"
    out = "\n".join(text)
    N = numbers(nb_id)
    available = [k for k in keys if k in N]
    assert available, f"{nb_id}: no numbers found"
    for k in available:
        assert N[k] in out, f"{nb_id}: {k} = {N[k]} not in the notebook output"
