"""Score saved LLM responses (from kaggle_generate.py) on the hold-out benchmark.

Usage: python experiments/llm_kit/score_responses.py responses_*.jsonl
Appends to results/llm_scaling_runs.csv with a "model" column.
"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from experiments.llm_local_holdout import score_text  # noqa: E402
from experiments.population_holdout_benchmark_v2 import load  # noqa: E402

out = os.path.join(ROOT, "results", "llm_scaling_runs.csv")
rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
done = {(r["model"], r["dataset"], r["n"], r["seed"]) for r in rows}
cache = {}
for path in sys.argv[1:]:
    for line in open(path):
        rec = json.loads(line)
        name, n, seed = rec["id"].split("|")
        n, seed = int(n), int(seed)
        model = rec["model"].split("/")[-1]
        if (model, name, n, seed) in done:
            continue
        if name not in cache:
            cache[name] = load(name)
        res, k, c = score_text(name, n, seed, rec["text"], rec.get("seconds_per_prompt", float("nan")),
                               {"completion_tokens": rec.get("completion_tokens")}, full=cache[name])
        for r in res:
            r["model"] = model
        rows.extend(res)
        print(f"{model} {name} n={n} seed={seed}: {k} rules -> {c} certified", flush=True)
pd.DataFrame(rows).to_csv(out, index=False)
print("wrote", out, len(rows))
