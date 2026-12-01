"""Summaries of results/holdout_v2_runs.csv used in the manuscript (prints all reported numbers)."""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "holdout_v2_runs.csv")
d = pd.read_csv(path)
a = d[d.family == "all"]
M = ["Heuristic profiling", "Deequ-style suggestion", "SmallDQ in-sample", "VERDICT"]
pd.set_option("display.width", 220)

print("runs per method", a.groupby("method").size().to_dict(), "datasets", a.dataset.nunique())


def band(lo, hi):
    s = a[(a.n >= lo) & (a.n <= hi)]
    g = s.groupby("method").agg(acc=("accepted", "sum"), inv=("invalid", "sum"), alarm=("alarm_rate", "mean"),
                                valid=("valid", "mean"), det_rec=("det_recall", "mean"),
                                det_fa=("det_false_alarm", "mean"), det_f1=("det_f1", "mean"))
    g["fdp"] = g.inv / g.acc
    return g.loc[M].round(4)


for lo, hi in [(20, 500), (20, 50), (59, 92), (100, 500)]:
    print(f"\n== n in [{lo},{hi}]")
    print(band(lo, hi))

print("\n== by rule type (accepted / invalid)")
t = d[d.family.str.startswith("type:")].groupby(["family", "method"])[["accepted", "invalid"]].sum().unstack()
print(t.to_string())

print("\n== paired one-sided Wilcoxon: VERDICT better than X")
p = a.pivot_table(index=["dataset", "n", "seed"], columns="method", values=["fdp", "alarm_rate", "invalid", "det_f1", "det_false_alarm"])
for other in ["Heuristic profiling", "Deequ-style suggestion", "SmallDQ in-sample"]:
    for col, better_low in [("invalid", True), ("fdp", True), ("alarm_rate", True), ("det_false_alarm", True), ("det_f1", False)]:
        x, y = p[col][other], p[col]["VERDICT"]
        if better_low:
            w, l = int((y < x).sum()), int((y > x).sum())
            pv = wilcoxon(x, y, alternative="greater").pvalue if (x != y).any() else 1.0
        else:
            w, l = int((y > x).sum()), int((y < x).sum())
            pv = wilcoxon(y, x, alternative="greater").pvalue if (x != y).any() else 1.0
        print(f"  vs {other:24s} {col:16s} better {w:4d} worse {l:4d} p={pv:.1e}")

print("\n== per dataset (pooled FDP, mean alarm)")
rows = []
for ds, s in a.groupby("dataset"):
    r = {"dataset": ds}
    for m in M:
        q = s[s.method == m]
        r[m[:6] + "_fdp"] = q.invalid.sum() / max(q.accepted.sum(), 1)
        r[m[:6] + "_alarm"] = q.alarm_rate.mean()
    rows.append(r)
print(pd.DataFrame(rows).round(3).to_string())

print("\n== error detection by type, n >= 100")
s = a[a.n >= 100]
print(s.groupby("method")[["recall_missing", "recall_outlier", "recall_unseen_category", "recall_swap"]].mean().loc[M].round(3))
print("\n== error detection by n (F1)")
print(a.groupby(["n", "method"]).det_f1.mean().unstack()[M].round(3))
print("\n== valid rules by n")
print(a.groupby(["n", "method"]).valid.mean().unstack()[M].round(1))
print("\n== mean seconds", a.groupby("method").seconds.mean().round(3).to_dict())

v1p = os.path.join(ROOT, "results", "holdout_runs.csv")
if os.path.exists(v1p):
    v1 = pd.read_csv(v1p)
    v1 = v1[v1.family == "all"][["dataset", "n", "seed", "method", "accepted", "invalid"]]
    m = v1.merge(a[["dataset", "n", "seed", "method", "accepted", "invalid"]], on=["dataset", "n", "seed", "method"], suffixes=("_v1", "_v2"))
    same = ((m.accepted_v1 == m.accepted_v2) & (m.invalid_v1 == m.invalid_v2)).mean()
    print(f"\n== reproducibility vs original benchmark: {len(m)} matched runs, identical share {same:.4f}")
