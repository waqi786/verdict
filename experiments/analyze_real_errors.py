"""Prints the numbers of the paper's real-error table and the VERDICT+D hold-out rows."""
import os

import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = ["Heuristic profiling", "Deequ rules (port)", "VERDICT-IS", "VERDICT", "VERDICT+D", "VERDICT-G+R", "VERDICT-G"]
pd.set_option("display.width", 220)

d = pd.read_csv(os.path.join(ROOT, "results", "real_error_runs.csv"))
y = d[d.n >= 100]
for src in ["clean", "dirty"]:
    x = y[y.source == src]
    print(f"== rules mined from {src} rows ({len(x) // len(M)} runs per method, n >= 100)")
    print(x.groupby(["dataset", "method"])["f1"].mean().unstack()[M].round(3).to_string())
    print(x.groupby("method")[["f1", "precision", "recall", "clean_flagged"]].mean().reindex(M).round(3).to_string())
    w = x.pivot_table(index=["dataset", "n", "seed"], columns="method", values="f1")
    for ref in ["VERDICT+D", "VERDICT-G"]:
        for o in [m for m in M if m != ref]:
            print(f"  {ref} vs {o}: higher {(w[ref] > w[o]).sum()}, lower {(w[ref] < w[o]).sum()}, "
                  f"two-sided Wilcoxon p={wilcoxon(w[ref], w[o]).pvalue:.2e}")

h = pd.concat([pd.read_csv(os.path.join(ROOT, "results", f)) for f in
               ["holdout_v2_runs.csv", "holdout_v2_verdict_domain.csv", "holdout_v2_graded.csv",
                "holdout_v2_graded_precise.csv", "holdout_v2_exactfd.csv"]])
a = h[h.family == "all"]
for lab, sel in [("all", a), ("59-92", a[(a.n >= 59) & (a.n <= 92)]), (">=100", a[a.n >= 100])]:
    g = sel.groupby("method").agg(acc=("accepted", "sum"), inv=("invalid", "sum"), alarm=("alarm_rate", "mean"),
                                  valid=("valid", "mean"))
    g["fdp_%"] = 100 * g.inv / g.acc
    g["alarm"] *= 100
    print(f"\n== hold-out, {lab}\n{g.reindex(M).round(2).to_string()}")
b = a[a.n >= 100]
cols = ["recall_missing", "recall_outlier", "recall_unseen_category", "recall_swap", "det_recall",
        "det_false_alarm", "det_precision", "det_f1"]
print("\n== detection, n >= 100\n", b.groupby("method")[cols].mean().reindex(M).round(3).to_string())
t = h[(h.method == "VERDICT+D") & (h.family == "type:domain")]
print(f"\ncertified domain rules: {t.accepted.sum()}, invalid: {t.invalid.sum()}")

c = pd.read_csv(os.path.join(ROOT, "results", "graded_calibration_precise.csv"))  # VERDICT-G
g = c[c.certificate == "graded"]
print(f"\ngraded rules: {len(g)}, share meeting claim: {(g.holdout_satisfaction >= g.claim).mean():.4f}")
print(g.groupby("rule_type").apply(lambda x: (x.holdout_satisfaction >= x.claim).mean(), include_groups=False).round(4))
s = h[(h.family == "single") & (h.n < 93)].groupby("method").agg(acc=("accepted", "sum"), inv=("invalid", "sum"))
print("\nsingle-column claims failing, n < 93 (%):\n", (100 * s.inv / s.acc).round(2).to_string())
