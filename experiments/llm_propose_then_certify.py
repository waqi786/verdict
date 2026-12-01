"""LLM proposes, VERDICT certifies: hold-out experiment (needs an API key).

For each hold-out dataset and sample size, an LLM sees the schema and the n
sampled rows (up to 40 shown) and proposes rules. We then compare
  (a) accepting every LLM rule, and
  (b) passing the LLM rules through VERDICT's certification layer,
on the unseen remainder of the dataset, with the same validity criteria as
experiments/population_holdout_benchmark_v2.py.

Usage (Colab or local, CPU is enough):
    pip install -r requirements.txt openai anthropic
    export OPENAI_API_KEY=...          # or ANTHROPIC_API_KEY with --provider anthropic
    python experiments/llm_propose_then_certify.py --provider openai --seeds 3 \
        --sizes 30 50 100 200 --out results/llm_certify_runs.csv

Cost with gpt-4o-mini for 14 datasets x 4 sizes x 3 seeds (168 calls) is well
under 1 USD at the prices in experiments/llm_baseline.py.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.profiler import profile_dataframe  # noqa: E402
from src.verdict import certify_rules  # noqa: E402
from experiments.llm_baseline import SYSTEM_PROMPT, parse_rules, call_openai, call_anthropic, choose_anthropic_model  # noqa: E402
from experiments.population_holdout_benchmark_v2 import DATASETS, load, valid_on, row_flags, ROW_LEVEL  # noqa: E402
from experiments.population_holdout_benchmark import HOLDOUT_CAP  # noqa: E402


def payload(name, sample):
    shown = sample.head(40)
    schema = [{"column": str(c), "dtype": str(sample[c].dtype), "non_null": int(sample[c].notna().sum())}
              for c in sample.columns]
    return json.dumps({"dataset": name, "n_rows": int(len(sample)), "schema": schema,
                       "sample_rows": json.loads(shown.to_json(orient="records", date_format="iso"))})


def score(accepted, hold, sample):
    bad, alarm = 0, np.zeros(len(hold), dtype=bool)
    for rule in accepted:
        try:
            ok = valid_on(rule, hold)
        except Exception:
            ok = False
        bad += (not ok)
        if rule.get("rule_type") in ROW_LEVEL:
            m = row_flags(rule, hold, sample)
            if m is not None:
                alarm |= m
    return len(accepted), bad, float(alarm.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--provider", choices=["openai", "anthropic"], default="openai")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--sizes", nargs="*", type=int, default=[30, 50, 100, 200])
    p.add_argument("--datasets", nargs="*", default=DATASETS)
    p.add_argument("--out", default=os.path.join(ROOT, "results", "llm_certify_runs.csv"))
    a = p.parse_args()
    model = choose_anthropic_model() if a.provider == "anthropic" else "gpt-4o-mini"
    rows = []
    for name in a.datasets:
        full = load(name)
        for n in a.sizes:
            for seed in range(a.seeds):
                rng = np.random.default_rng(10_000 * seed + n)
                idx = rng.permutation(len(full))
                sample = full.iloc[idx[:n]].reset_index(drop=True)
                hold = full.iloc[idx[n:n + HOLDOUT_CAP]].reset_index(drop=True)
                prompt = SYSTEM_PROMPT + "\n\nDATA:\n" + payload(name, sample)
                t0 = time.time()
                text, tin, tout = (call_openai(prompt) if a.provider == "openai" else call_anthropic(prompt, model))
                rules = [r for r in parse_rules(text) if r.get("column", r.get("columns")) is not None]
                for i, r in enumerate(rules):
                    r.setdefault("rule_id", f"llm_{i:03d}")
                    r.setdefault("params", {})
                cert = certify_rules(rules, sample, profile=profile_dataframe(sample))["accepted_rules"]
                for method, acc in [(f"LLM ({model}) accept all", rules), (f"LLM ({model}) + VERDICT", cert)]:
                    k, bad, alarm = score(acc, hold, sample)
                    rows.append({"dataset": name, "n": n, "seed": seed, "method": method, "accepted": k,
                                 "invalid": bad, "fdp": bad / k if k else 0.0, "alarm_rate": alarm,
                                 "input_tokens": tin, "output_tokens": tout, "latency_s": time.time() - t0})
                print(name, n, seed, len(rules), "->", len(cert), flush=True)
                pd.DataFrame(rows).to_csv(a.out, index=False)
    d = pd.DataFrame(rows)
    g = d.groupby("method").agg(acc=("accepted", "sum"), inv=("invalid", "sum"), alarm=("alarm_rate", "mean"))
    g["fdp"] = g.inv / g.acc
    print(g)


if __name__ == "__main__":
    main()
