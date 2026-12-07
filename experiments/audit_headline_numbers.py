"""Recompute the headline hold-out numbers from the raw CSV and attach dataset-level 95% CIs.

Resampling unit: dataset (14 populations), 10,000 bootstrap draws, seed 1.
Counts are summed over runs of the same dataset within each draw.
Default source: results/holdout_v2_runs.csv (14 datasets, correlation on). Use
--src results/holdout_v3_runs.csv for the 20-dataset run with correlation off by default.
VERDICT-IS still includes correlation candidates in both runs.
"""
import argparse
import os
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--src", default=os.path.join(ROOT, "results", "holdout_v2_runs.csv"))
args = ap.parse_args()
d = pd.read_csv(args.src)
print("source:", os.path.relpath(args.src, ROOT), "datasets:", d.dataset.nunique())
x = d[d.family == "all"]
per = x.groupby(["dataset", "method"]).agg(inv=("invalid", "sum"), acc=("accepted", "sum")).reset_index()
piv_inv = per.pivot(index="dataset", columns="method", values="inv")
piv_acc = per.pivot(index="dataset", columns="method", values="acc")
ds = piv_inv.index.to_numpy()
rng = np.random.default_rng(1)

def ratio_ci(a, b):
    """1 - a/b over datasets, with bootstrap CI."""
    point = 1 - a.sum() / b.sum()
    boots = []
    for _ in range(10000):
        idx = rng.integers(0, len(ds), len(ds))
        boots.append(1 - a[idx].sum() / b[idx].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, lo, hi

claims = {
    "fewer invalid than in-sample (VERDICT vs VERDICT-IS)": ("VERDICT", "VERDICT-IS"),
    "fewer invalid than Deequ-style port (VERDICT vs Deequ rules (port))": ("VERDICT", "Deequ rules (port)"),
    "fewer invalid than heuristic profiling (VERDICT vs Heuristic profiling)": ("VERDICT", "Heuristic profiling"),
}
for label, (m, base) in claims.items():
    p, lo, hi = ratio_ci(piv_inv[m].to_numpy(float), piv_inv[base].to_numpy(float))
    print(f"{label}: {100*p:.1f}% (95% CI {100*lo:.1f} to {100*hi:.1f}, {len(ds)} datasets)")
print("pooled invalid / accepted:")
for m in piv_inv.columns:
    print(f"  {m}: {piv_inv[m].sum()} / {piv_acc[m].sum()} = {100*piv_inv[m].sum()/piv_acc[m].sum():.2f}%")
