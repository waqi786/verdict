"""Summarise the PMLB hold-out extension (results/holdout_pmlb_runs.csv).

Same statistics as analyze_holdout_v2.py, on the six PMLB datasets added after the
original 14: pooled false discovery proportion (invalid / accepted), per-dataset FDP,
and paired Wilcoxon tests over matched (dataset, n, seed) cells, family 'all' only.
Output: printed to stdout (copy into the paper's supplementary table).
"""
import os
import sys

import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PATH = os.path.join(ROOT, "results", "holdout_pmlb_runs.csv")
METHODS = ["VERDICT", "VERDICT-IS", "Deequ rules (port)", "Heuristic profiling"]

d = pd.read_csv(PATH)
d = d[d["family"] == "all"]
print("runs:", len(d), "datasets:", d["dataset"].nunique(), "seeds:", d["seed"].nunique())

pooled = d.groupby("method").agg(accepted=("accepted", "sum"), invalid=("invalid", "sum"))
pooled["FDP_%"] = (100 * pooled["invalid"] / pooled["accepted"]).round(2)
print("\nPooled FDP:\n", pooled.loc[METHODS].to_string())

per = d.groupby(["dataset", "method"]).apply(
    lambda x: 100 * x["invalid"].sum() / max(1, x["accepted"].sum()), include_groups=False
).unstack()[METHODS].round(2)
print("\nFDP % per dataset:\n", per.to_string())

cells = d.pivot_table(index=["dataset", "n", "seed"], columns="method", values="fdp")
for a, b in [("VERDICT", "Deequ rules (port)"), ("VERDICT", "Heuristic profiling"),
             ("Deequ rules (port)", "VERDICT-IS")]:
    x = cells[[a, b]].dropna()
    p = wilcoxon(x[b], x[a], alternative="greater").pvalue
    print(f"{a} lower FDP than {b}: {int((x[a] < x[b]).sum())}/{len(x)} cells, one-sided Wilcoxon p={p:.2e}")
