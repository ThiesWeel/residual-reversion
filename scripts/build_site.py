"""Prepare docs/ for the website: the README as the home page, WRITEUP.md as the full write-up, the figures, the three notebooks and the source pages.

  python scripts/build_site.py && mkdocs build        (or mkdocs serve to look at it locally)

The README, figures and notebooks stay where they are; this copies them into docs/ (git ignores the copies) and turns
links to code files into links to the files on GitHub.
"""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
GH = "https://github.com/ThiesWeel/residual-reversion"
NOTEBOOKS = ["01_methods.ipynb", "01b_effect_of_regime_history.ipynb", "02_assessing_ou.ipynb"]
# (file, page, one line) for the source pages under docs/code/; keep in step with the Code section of mkdocs.yml
SOURCES = [
    ("residual_reversion/universe.py", "universe", "The point-in-time universe, the largest 25% of US common stocks at each previous close, delisted stocks included."),
    ("residual_reversion/factor_residuals.py", "factor_residuals", "The two-stage rolling PCA residuals for a changing universe."),
    ("residual_reversion/residualizers.py", "residualizers", "The 16 residualization methods compared in Methods."),
    ("residual_reversion/factor_count.py", "factor_count", "The rules that count the number of factors."),
    ("residual_reversion/reversion.py", "reversion", "OU fits, half lives and reversion measures."),
    ("residual_reversion/synthetic.py", "synthetic", "Synthetic markets with planted factors and OU reversion."),
    ("residual_reversion/config.py", "config", "The run settings."),
    ("narrative/power_check.py", "power_check", "The null test and its power on simulated markets with planted reversion."),
    ("narrative/detrend.py", "detrend", "OU fits with and without a trend."),
    ("narrative/regime_history/run_paths.py", "run_paths", "The path run of the regime history notebook."),
    ("narrative/cnn_crsp/cnn2lib.py", "cnn2lib", "The CNN, the windows and the closure target."),
    ("narrative/cnn_crsp/explore_t2.py", "explore_t2", "The TCN and the search over setups for the closure networks."),
    ("narrative/cnn_assess/features.py", "features", "The judge's signals from the residualization and OU's fit."),
    ("narrative/cnn_assess/search.py", "search", "The logged search of judges and the paired test."),
    ("narrative/cnn_assess/confirm_early.py", "confirm_early", "The paired test on 1985 to 1998."),
]


def to_github(m):
    text, target = m.group(1), m.group(2)
    if target.startswith(("http", "#", "notebooks/", "figures/")):
        return m.group(0)
    kind = "tree" if target.endswith("/") or "." not in Path(target).name else "blob"
    return f"[{text}]({GH}/{kind}/main/{target})"


def main():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme = re.sub(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)", to_github, readme)
    (DOCS / "index.md").write_text(readme, encoding="utf-8")
    writeup = (ROOT / "WRITEUP.md").read_text(encoding="utf-8")
    writeup = re.sub(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)", to_github, writeup)
    (DOCS / "writeup.md").write_text(writeup, encoding="utf-8")
    shutil.copytree(ROOT / "figures", DOCS / "figures", dirs_exist_ok=True)
    (DOCS / "notebooks").mkdir(exist_ok=True)
    for nb in NOTEBOOKS:
        shutil.copy2(ROOT / "notebooks" / nb, DOCS / "notebooks" / nb)
    (DOCS / "code").mkdir(exist_ok=True)
    for path, page, line in SOURCES:
        src = (ROOT / path).read_text(encoding="utf-8")
        (DOCS / "code" / f"{page}.md").write_text(
            f"# `{path}`\n\n{line} [On GitHub]({GH}/blob/main/{path}).\n\n```python\n{src.rstrip()}\n```\n", encoding="utf-8")
    print("docs/ ready:", ", ".join(["index.md", "writeup.md", "figures/"] + [f"notebooks/{n}" for n in NOTEBOOKS]))


if __name__ == "__main__":
    main()
