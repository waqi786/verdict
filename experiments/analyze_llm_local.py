"""Summarise the free local-LLM experiment (results/llm_local_runs.csv).

Prints every number used in the paper's "LLM proposes, VERDICT certifies" subsection:
pooled invalid rules, false-discovery proportion, held-out alarm rate and injected-error
detection F1 per method, plus paired Wilcoxon tests of accept-all vs certified.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "llm_local_runs.csv")
d = pd.read_csv(path)
# all seeds; paired tests pair runs on (dataset, n, seed)
methods = ["LLM (accept all)", "LLM + VERDICT", "Templates + LLM + VERDICT"]
print(f"runs per method: {d.groupby('method').size().to_dict()}")
print(f"datasets: {d['dataset'].nunique()}, sizes: {sorted(d['n'].unique())}")
llm = d[d["method"] == methods[0]]
print(f"LLM rules per call: median {llm['llm_rules'].median():.0f}, total {llm['llm_rules'].sum()}")
if "llm_type_mismatch" in d:
    print(f"type-mismatched (non-executable) LLM rules dropped: {int(llm['llm_type_mismatch'].fillna(0).sum())}")
print(f"LLM seconds per call: median {llm['llm_seconds'].median():.0f}, max {llm['llm_seconds'].max():.0f}")


def pooled(g):
    acc = g["accepted"].sum()
    return pd.Series({"runs": len(g), "accepted": acc, "invalid": g["invalid"].sum(),
                      "valid": g["valid"].sum(), "FDP_pooled": g["invalid"].sum() / acc if acc else 0.0,
                      "alarm": g["alarm_rate"].mean(), "det_F1": g["det_f1"].mean(),
                      "det_precision": g["det_precision"].mean(), "det_recall": g["det_recall"].mean(),
                      "false_alarm": g["det_false_alarm"].mean()})


print("\n== All sizes ==")
print(d.groupby("method").apply(pooled, include_groups=False).loc[methods].round(4).to_string())
for n, g in d.groupby("n"):
    print(f"\n== n = {n} ==")
    print(g.groupby("method").apply(pooled, include_groups=False).reindex(methods).round(4).to_string())

print("\n== Paired tests (per dataset x n) ==")
key = ["dataset", "n", "seed"]
w = d.pivot_table(index=key, columns="method", values=["invalid", "alarm_rate", "det_f1", "det_false_alarm"])
for metric in ["invalid", "alarm_rate", "det_false_alarm", "det_f1"]:
    for m in methods[1:]:
        a, b = w[(metric, methods[0])], w[(metric, m)]
        diff = (a - b).values
        if np.allclose(diff, 0):
            print(f"{metric}: {methods[0]} vs {m}: identical")
            continue
        p = wilcoxon(a, b).pvalue
        print(f"{metric}: {methods[0]} mean {a.mean():.4f} vs {m} mean {b.mean():.4f}; "
              f"better-for-certified in {int((diff > 0).sum())}/{len(diff)}; Wilcoxon p={p:.2e}")

# Compare against the template-only VERDICT runs of the main benchmark on the same samples.
v2 = os.path.join(ROOT, "results", "holdout_v2_runs.csv")
if os.path.exists(v2):
    h = pd.read_csv(v2)
    h = h[(h["method"] == "VERDICT") & (h["family"] == "all") & (h["seed"].isin(d["seed"].unique())) & (h["n"].isin(d["n"].unique()))
          & (h["dataset"].isin(d["dataset"].unique()))]
    if "det_f1" in h:
        hv = h.groupby(["dataset", "n", "seed"])[["det_f1", "alarm_rate"]].mean()
        tl = d[d["method"] == methods[2]].set_index(["dataset", "n", "seed"])[["det_f1", "alarm_rate"]]
        j = hv.join(tl, lsuffix="_templates", rsuffix="_templates_llm").dropna()
        print(f"\nTemplates-only VERDICT vs Templates+LLM+VERDICT on {len(j)} matched cells:")
        print(j.mean().round(4).to_string())
        if len(j) > 5 and not np.allclose(j["det_f1_templates"], j["det_f1_templates_llm"]):
            print(f"det_f1 Wilcoxon p={wilcoxon(j['det_f1_templates'], j['det_f1_templates_llm']).pvalue:.2e}")
