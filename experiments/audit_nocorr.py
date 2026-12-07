"""Fair in-sample comparison: VERDICT vs in-sample validation with and without correlation candidates.

Reads results/holdout_v3_runs.csv and results/holdout_is_nocorr_runs.csv (family == 'all'),
prints pooled FDP and dataset-level 95% bootstrap intervals (10,000 draws, seed 1).
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
v3 = pd.read_csv(os.path.join(ROOT, "results", "holdout_v3_runs.csv"))
nc = pd.read_csv(os.path.join(ROOT, "results", "holdout_is_nocorr_runs.csv"))
cols = ["dataset", "n", "seed", "method", "accepted", "invalid"]
x = pd.concat([v3[v3.family == "all"][cols], nc[nc.family == "all"][cols]])
tot = x.groupby("method").agg(acc=("accepted", "sum"), inv=("invalid", "sum"))
tot["fdp_pct"] = (100 * tot.inv / tot.acc).round(2)
print(tot)
per = x.groupby(["dataset", "method"])["invalid"].sum().reset_index().pivot(index="dataset", columns="method", values="invalid")
rng = np.random.default_rng(1)
ds = per.index.to_numpy()
for base in ["VERDICT-IS (no correlation)", "VERDICT-IS", "Deequ rules (port)"]:
    a = per["VERDICT"].to_numpy(float); b = per[base].to_numpy(float)
    point = 100 * (1 - a.sum() / b.sum())
    boots = [1 - a[i].sum() / b[i].sum() for i in (rng.integers(0, len(ds), len(ds)) for _ in range(10000))]
    lo, hi = np.percentile(boots, [2.5, 97.5]) * 100
    print(f"VERDICT vs {base}: {point:.1f}% fewer invalid (95% CI {lo:.1f} to {hi:.1f}, {len(ds)} datasets)")
