"""Rule-type composition of the local LLM's proposals and of what VERDICT certifies.

Re-issues the exact prompts of experiments/llm_local_holdout.py (greedy decoding, so the
responses are the same) for one sample size and seed, and records, per proposed rule,
its type, whether VERDICT certified it on the n sample rows, and whether it holds on the
unseen rows of the same dataset. Output: results/llm_local_rule_types.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.profiler import profile_dataframe  # noqa: E402
from src.verdict import certify_rules  # noqa: E402
from experiments.population_holdout_benchmark import HOLDOUT_CAP  # noqa: E402
from experiments.population_holdout_benchmark_v2 import DATASETS, load, valid_on  # noqa: E402
from experiments.llm_local_holdout import SYSTEM, executable, parse, profile_text  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/claude/models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "llm_local_rule_types.csv"))
    a = ap.parse_args()
    from llama_cpp import Llama
    llm = Llama(model_path=a.model, n_ctx=8192, n_threads=a.threads, verbose=False, seed=0)
    rows = []
    for name in DATASETS:
        full = load(name)
        rng = np.random.default_rng(10_000 * a.seed + a.n)
        idx = rng.permutation(len(full))
        sample = full.iloc[idx[:a.n]].reset_index(drop=True)
        hold = full.iloc[idx[a.n:a.n + HOLDOUT_CAP]].reset_index(drop=True)
        resp = llm.create_chat_completion(
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": profile_text(name, sample)}],
            temperature=0.0, max_tokens=1100, response_format={"type": "json_object"})
        parsed = parse(resp["choices"][0]["message"]["content"], sample.columns)
        rules = [r for r in parsed if executable(r, sample)]
        cert = certify_rules(rules, sample, profile=profile_dataframe(sample))["accepted_rules"] if rules else []
        cert_ids = {r["rule_id"] for r in cert}
        for r in rules:
            rows.append({"dataset": name, "n": a.n, "seed": a.seed, "rule_id": r["rule_id"],
                         "rule_type": r["rule_type"], "certified": r["rule_id"] in cert_ids,
                         "valid_holdout": bool(valid_on(r, hold))})
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print(f"{name}: {len(rules)} rules, {len(cert_ids)} certified", flush=True)


if __name__ == "__main__":
    main()
