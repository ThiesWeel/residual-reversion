"""Generate and execute the evidence notebooks (notebooks/evidence/E0 to E7). Written by Claude.

Structure of every notebook (your overnight brief, and the 30 November rework):
  the question; where this sits in the project (when, what came before, what was believed and on
  which numbers, what this notebook checks, what came next); what is being tested (real or synthetic
  examples: the OU fit with its equilibrium and a +/- 1 sd band, the forecasts after the window and
  their errors); every ingredient defined before use; the method as a numbered list; the main result
  with how to read it and what you would see if it worked (the positive control drawn in where one
  exists); each alternative explanation: why it could be true, the evidence, the verdict; the
  verdict and the limitations last; a line pointing to the next notebook in the reading order
  (evidence_content.READING_ORDER).
E7 has three parts (cointegration, the pairs layer, the HMM), each with its own question, data
section, example, definitions, result, alternatives and verdict. E0 adds "where each later notebook
relies on this".
Content: narrative/evidence_content.py; figures: evidence_figs.py (results), evidence_examples.py
(examples and definitions), evidence_pairs.py (E7's pair data), evidence_synthetic.py (E0); numbers
in the text: evidence_numbers.py, computed from results files.

  python narrative/make_evidence_notebooks.py [E0 E7 ...]     (default: all, in reading order)
"""
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE)]
import evidence_content as content

NB_DIR = ROOT / "notebooks" / "evidence"
NL = "\n"

SETUP = """import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parents[1]
sys.path[:0] = [str(ROOT / "narrative"), str(ROOT / "narrative" / "route"), str(ROOT)]
import pandas as pd
from IPython.display import Markdown, display
import evidence_figs as ef
import evidence_examples as ex
import evidence_pairs as ep
import evidence_synthetic as es
from evidence_numbers import numbers
pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 250)
N = numbers({nb!r})

def say(text):
    \"\"\"Render text whose numbers come from the results files (narrative/evidence_numbers.py).\"\"\"
    try:
        display(Markdown(text.format(**N)))
    except KeyError as e:
        display(Markdown(f"*(number {{e}} not available: its results file is missing)*"))

def show(fn, caption=""):
    import matplotlib.pyplot as plt
    try:
        fn()
        plt.show()
        if caption:
            display(Markdown(f"*{{caption}}*"))
    except ef.MissingInput as e:
        display(Markdown(f"*Figure not available yet: missing input `{{e}}`.*"))"""


def _figs(items):
    return NL.join(f"show({fn}, {cap!r})" for fn, cap in items)


def _body(c, md, code, h="##"):
    """The data, tested, definitions, method, main result and alternatives sections of a notebook or a part."""
    for cell in c.get("data", []):
        if "md" in cell:
            md(cell["md"])
        elif "say" in cell:
            code(f"say({cell['say']!r})")
        else:
            code(cell["code"])
    md(f"{h} What is being tested{NL}{NL}{c['tested_intro']}")
    code(_figs(c["tested"]))
    md(f"{h} Definitions{NL}{NL}{c['definitions']}")
    if c.get("definition_figs"):
        code(_figs(c["definition_figs"]))
    md(f"{h} The method{NL}{NL}" + NL.join(f"{i}. {s}" for i, s in enumerate(c["method"], 1))
       + (f"{NL}{NL}{c['method_note']}" if c.get("method_note") else ""))
    heading = c.get("hero_heading", "The main result")
    label = c.get("if_label", "What you would see if OU worked")
    worked = c.get("if_worked", c.get("if_ou_worked"))
    md(f"{h} {heading}{NL}{NL}**How to read it.** {c['hero_read']}{NL}{NL}**{label}.** {worked}")
    run = f"say({c['hero_run']!r}){NL}" if c.get("hero_run") else ""
    code(f"{run}show({c['hero']}, {c['hero_caption']!r}){NL}say({c['hero_say']!r})")
    md(f"{h} {c.get('alternatives_heading', 'Alternative explanations')}{NL}{NL}"
       "For each: why it could be true, the evidence, and the verdict (ruled out, not ruled out, or partly).")
    for alt in c["alternatives"]:
        body = [f"say({('**' + alt['name'] + '.** *Why it could be true:* ' + alt['why'])!r})"]
        if alt.get("run"):
            body.append(f"say({alt['run']!r})")
        if alt.get("fig"):
            body.append(f"show({alt['fig']}, {alt.get('caption', '')!r})")
        if alt.get("table"):
            body.append(alt["table"])
        body.append(f"say({alt['say']!r})")
        code(NL.join(body))


def build(nb_id: str) -> nbformat.NotebookNode:
    c = content.NOTEBOOKS[nb_id]
    cells = []
    md = lambda t: cells.append(nbformat.v4.new_markdown_cell(t.strip()))
    code = lambda t: cells.append(nbformat.v4.new_code_cell(t.strip()))
    missing = content.missing_inputs(nb_id)
    head = f"# {c['title']}{NL}{NL}"
    if missing:
        head += ("**Inputs still missing when this notebook was generated** (the affected parts say so where they appear):" + NL
                 + NL.join(f"* `{m}`" for m in missing) + NL + NL)
    head += f"## The question{NL}{NL}{c['question']}{NL}{NL}*Scope:* {c['scope']}"
    md(head)
    if c.get("context_say"):            # the context quotes numbers, so the setup cell comes first (E0)
        code(SETUP.format(nb=nb_id))
        md(f"## Where this sits in the project{NL}{NL}{c['context']}")
        code(f"say({c['context_say']!r})")
    else:
        md(f"## Where this sits in the project{NL}{NL}{c['context']}")
        code(SETUP.format(nb=nb_id))
    if c.get("parts"):
        md("This notebook has three parts, each with its own question, data, definitions, result and verdict: "
           + "; ".join(f"**{p['title']}**" for p in c["parts"]) + ".")
        for part in c["parts"]:
            md(f"---{NL}{NL}## {part['title']}{NL}{NL}*{part['when']}*{NL}{NL}**The question.** {part['question']}")
            _body(part, md, code, h="###")
            md("### Verdict")
            code(f"say({part['verdict']!r})")
        md(f"---{NL}{NL}## Overall verdict")
    else:
        _body(c, md, code)
        md("## Verdict")
    code(f"say({c['verdict']!r})")
    if c.get("relies"):
        md(f"## (f) Where each later notebook relies on this{NL}{NL}" + NL.join(f"* **{nb}:** {t}" for nb, t in c["relies"]))
    if c.get("claims"):
        md("## Claims in later notebooks, and what in E0 supports them")
        code(f"say({c['claims']!r})")
    md(f"## Limitations{NL}{NL}{c['limitations']}{NL}{NL}## Who built what{NL}{NL}{c['who']}{NL}{NL}"
       f"## Status for the narrative{NL}{NL}{c['status']}")
    if c.get("appendix"):
        md("## Appendix: the numbers behind the plots")
        code(c["appendix"])
    md(c["next"])
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def run(nb_id: str) -> Path:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    nb = build(nb_id)
    path = NB_DIR / content.NOTEBOOKS[nb_id]["file"]
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB_DIR)}})
    nbformat.write(nb, path)
    errors = [o for cell in nb.cells if cell.cell_type == "code" for o in cell.get("outputs", [])
              if o.get("output_type") == "error" or o.get("name") == "stderr"]
    shows = sum(sum(cell.source.count(f"show({m}.") for m in ("ef", "ex", "ep", "es"))
                for cell in nb.cells if cell.cell_type == "code")
    images = sum(1 for cell in nb.cells if cell.cell_type == "code" for o in cell.get("outputs", []) if "image/png" in o.get("data", {}))
    if errors:
        raise RuntimeError(f"{nb_id}: {len(errors)} error or stderr outputs")
    print(f"{nb_id}: {len(nb.cells)} cells, {images} images for {shows} figure calls", flush=True)
    return path


if __name__ == "__main__":
    for i in sys.argv[1:] or content.READING_ORDER:
        print(run(i), flush=True)
