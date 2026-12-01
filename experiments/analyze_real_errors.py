"""Prints the numbers of the paper's real-error table and the VERDICT+D hold-out rows."""
import os

import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = ["Heuristic profiling", "Deequ-style suggestion", "SmallDQ in-sample", "VERDICT", "VERDICT + domains"]
pd.set_option("display.width", 220)

d = pd.read_csv(os.path.join(ROOT, "results", "real_error_runs.csv"))
y = d[d.n >= 100]
for src in ["clean", "dirty"]:
    x = y[y.source == src]
    print(f"== rules mined from {src} rows ({len(x) // len(M)} runs per method, n >= 100)")
    print(x.groupby(["dataset", "method"])["f1"].mean().unstack()[M].round(3).to_string())
    print(x.groupby("method")[["f1", "precision", "recall", "clean_flagged"]].mean().loc[M].round(3).to_string())
    w = x.pivot_table(index=["dataset", "n", "seed"], columns="method", values="f1")
    for o in M[:-1]:
        print(f"  VERDICT+D vs {o}: two-sided Wilcoxon p={wilcoxon(w['VERDICT + domains'], w[o]).pvalue:.3f}")

h = pd.concat([pd.read_csv(os.path.join(ROOT, "results", "holdout_v2_runs.csv")),
               pd.read_csv(os.path.join(ROOT, "results", "holdout_v2_verdict_domain.csv"))])
a = h[h.family == "all"]
for lab, sel in [("all", a), ("59-92", a[(a.n >= 59) & (a.n <= 92)]), (">=100", a[a.n >= 100])]:
    g = sel.groupby("method").agg(acc=("accepted", "sum"), inv=("invalid", "sum"), alarm=("alarm_rate", "mean"),
                                  valid=("valid", "mean"))
    g["fdp_%"] = 100 * g.inv / g.acc
    g["alarm"] *= 100
    print(f"\n== hold-out, {lab}\n{g.loc[M].round(2).to_string()}")
b = a[a.n >= 100]
cols = ["recall_missing", "recall_outlier", "recall_unseen_category", "recall_swap", "det_recall",
        "det_false_alarm", "det_precision", "det_f1"]
print("\n== detection, n >= 100\n", b.groupby("method")[cols].mean().loc[M].round(3).to_string())
t = h[(h.method == "VERDICT + domains") & (h.family == "type:domain")]
print(f"\ncertified domain rules: {t.accepted.sum()}, invalid: {t.invalid.sum()}")
