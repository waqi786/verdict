"""Writes the exact prompts of the hold-out LLM experiment to prompts.jsonl.

The prompts are identical to those of experiments/llm_local_holdout.py (same samples, same
profile text, same system prompt), so responses from any model can be scored with
score_responses.py without re-running the model here.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from experiments.llm_local_holdout import SYSTEM, profile_text  # noqa: E402
from experiments.population_holdout_benchmark_v2 import DATASETS, load  # noqa: E402

out = os.path.join(os.path.dirname(__file__), "prompts.jsonl")
with open(out, "w") as f:
    for name in DATASETS:
        full = load(name)
        for n in (50, 100, 300):
            for seed in (0, 1):
                idx = np.random.default_rng(10_000 * seed + n).permutation(len(full))
                sample = full.iloc[idx[:n]].reset_index(drop=True)
                f.write(json.dumps({"id": f"{name}|{n}|{seed}", "dataset": name, "n": n, "seed": seed,
                                    "system": SYSTEM, "user": profile_text(name, sample)}) + "\n")
print("wrote", out)
