"""Copy the aggregate result tables into results/ and draw the README figures.

Reads only outputs/crsp/ (filled by the run_* scripts); needs no CRSP access.
"""
from residual_reversion.report import build_results

missing = build_results()
print("results/ written" + (f"; missing from outputs: {missing}" if missing else ""))
