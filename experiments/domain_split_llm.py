"""Re-test LLM-proposed domain rules with the split-sample certificate (Proposition 3).

The fixed-set test used in the LLM experiments treats the values an LLM copies from the
profile as fixed, which ignores that selection. Here each domain rule that the LLM proposed
and that the fixed-set certifier accepted is re-tested with split_domain_pvalue on the same
sample, and checked against the unseen hold-out rows.
Usage: python experiments/domain_split_llm.py responses_7b.jsonl responses_14b.jsonl ...
Writes results/domain_split_llm.csv.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from experiments.llm_local_holdout import (HOLDOUT_CAP, ERROR_ROWS, executable, load, parse,  # noqa: E402
                                           valid_on)
from src.verdict import certify_rules, split_domain_pvalue, profile_dataframe  # noqa: E402

rows = []
for path in sys.argv[1:]:
    model = None
    cache = {}
    for line in open(path):
        rec = json.loads(line)
        name, n, seed = rec["id"].split("|")
        n, seed = int(n), int(seed)
        model = rec["model"].split("/")[-1]
        if name not in cache:
            cache[name] = load(name)
        full = cache[name]
        rng = np.random.default_rng(10_000 * seed + n)
        idx = rng.permutation(len(full))
        sample = full.iloc[idx[:n]].reset_index(drop=True)
        hold = full.iloc[idx[n:n + HOLDOUT_CAP]].reset_index(drop=True)
        llm_rules = [r for r in parse(rec["text"], sample.columns) if executable(r, sample)]
        domains = [r for r in llm_rules if r.get("rule_type") == "domain"]
        if not domains:
            continue
        profile = profile_dataframe(sample)
        accepted = certify_rules(domains, sample, profile=profile)["accepted_rules"]
        for r in accepted:
            col = r["column"]
            p_split, share, nb = split_domain_pvalue(sample[col], seed=seed)
            try:
                ok = bool(valid_on(r, hold))
            except Exception:
                ok = False
            rows.append({"model": model, "dataset": name, "n": n, "seed": seed, "column": col,
                         "n_values": len(r.get("params", {}).get("values", [])),
                         "fixed_set_accepted": True, "holdout_valid": ok,
                         "split_p": p_split, "split_share_in_A": share, "split_certified": p_split < 0.05})
out = os.path.join(ROOT, "results", "domain_split_llm.csv")
pd.DataFrame(rows).to_csv(out, index=False)
print("wrote", out, len(rows))
