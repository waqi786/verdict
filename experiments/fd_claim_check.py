"""Claim-matched evaluation of certified dependencies (VERDICT+D and VERDICT-X).

The hold-out benchmark calls a dependency valid when at least 90% of its held-out groups are
pure, a strict criterion on up to 20,000 rows: one deviating row makes a group impure. The
row-agreement test certifies a different claim, that a later row of a group repeats the
group's value at rate >= pi0. Here every certified dependency is also judged by that claim on
the unseen rows: (i) first-seen agreement rate on the held-out rows and (ii) agreement with
the LHS -> RHS mapping learned from the sample (the mapping used to flag rows).
Output: results/fd_claim_check.csv (one row per certified dependency)
"""
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import experiments.population_holdout_benchmark_v2 as v2  # noqa: E402
from src.verdict import certify_rules, domain_candidates, fd_agreement_pvalue, fd_split_candidates  # noqa: E402


def run_one(args):
    name, n, seed = args
    full = v2.load(name)
    if n >= len(full) - 100:
        return []
    rng = np.random.default_rng(10_000 * seed + n)
    idx = rng.permutation(len(full))
    sample = full.iloc[idx[:n]].reset_index(drop=True)
    hold = full.iloc[idx[n:n + v2.HOLDOUT_CAP]].reset_index(drop=True)
    profile = v2.profile_dataframe(sample)
    base = v2.generate_rules(sample, profile)
    variants = {
        "VERDICT + domains": base + domain_candidates(sample),
        "VERDICT-X (exact dependencies)": [r for r in base if r["rule_type"] != "functional_dependency"]
        + fd_split_candidates(sample) + domain_candidates(sample),
    }
    out = []
    for method, cands in variants.items():
        for r in certify_rules(cands, sample, profile=profile, n_permutations=200)["accepted_rules"]:
            if r["rule_type"] != "functional_dependency":
                continue
            a, b = r["columns"][0], r["columns"][-1]
            _, agree, trials = fd_agreement_pvalue(hold, a, b)
            sub = sample[[a, b]].dropna()
            mapping = sub.groupby(a)[b].agg(lambda x: x.value_counts().index[0])
            exp = hold[a].map(mapping)
            known = exp.notna() & hold[b].notna()
            map_agree = float((hold[b][known] == exp[known]).mean()) if known.any() else np.nan
            out.append({"dataset": name, "n": n, "seed": seed, "method": method, "lhs": a, "rhs": b,
                        "valid_purity": bool(v2.valid_on(r, hold)), "holdout_agreement": agree,
                        "holdout_trials": trials, "mapping_agreement": map_agree})
    return out


def main():
    jobs = [(d, n, s) for d in v2.DATASETS for n in v2.SAMPLE_SIZES for s in range(12)]
    rows = []
    with Pool(2) as pool:
        for res in pool.imap_unordered(run_one, jobs, chunksize=4):
            rows.extend(res)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(ROOT, "results", "fd_claim_check.csv"), index=False)
    for m, g in d.groupby("method"):
        print(f"{m}: {len(g)} certified dependencies; fail purity criterion {100 * (~g.valid_purity).mean():.1f}%; "
              f"held-out agreement < 0.95: {100 * (g.holdout_agreement < 0.95).mean():.1f}%; "
              f"mapping agreement < 0.95: {100 * (g.mapping_agreement < 0.95).mean():.1f}%")


if __name__ == "__main__":
    main()
