"""Compare Qwen2.5 1.5B, 3B and 7B as rule proposers (same prompts, samples and scoring)."""
import os
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
parts = []
for label, f in [("1.5B", "llm_local_runs.csv"), ("3B", "llm_local_runs_3b.csv"), ("7B", "llm_local_runs_7b.csv")]:
    p = os.path.join(R, f)
    if os.path.exists(p):
        parts.append(pd.read_csv(p).assign(model=label))
d = pd.concat(parts, ignore_index=True)
d.to_csv(os.path.join(R, "llm_scaling_summary_runs.csv"), index=False)
pd.set_option("display.width", 200)
for (model, method), g in d.groupby(["model", "method"]):
    b = g[g.n >= 100]
    print(f"{model:5s} {method:28s} runs {len(g):3d} acc {g.accepted.sum():5d} inv {g.invalid.sum():4d} "
          f"FDP {100 * g.invalid.sum() / max(g.accepted.sum(), 1):5.2f}% | n>=100 intact {100 * b.det_false_alarm.mean():5.2f}% "
          f"F1 {b.det_f1.mean():.3f} | rules/call {g.llm_rules.mean():.1f} sec/call {g.llm_seconds.median():.0f}")
# paired accept-all vs certified per model
for model, g in d.groupby("model"):
    w = g.pivot_table(index=["dataset", "n", "seed"], columns="method", values="invalid")
    a, c = w["LLM (accept all)"], w["LLM + VERDICT"]
    print(model, "invalid accept-all", int(a.sum()), "-> certified", int(c.sum()),
          f"removed {100 * (1 - c.sum() / max(a.sum(), 1)):.1f}%", f"p={wilcoxon(a, c).pvalue:.1e}" if (a != c).any() else "")
