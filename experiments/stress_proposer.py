"""Stress test: VERDICT behind proposers of controlled quality.

A synthetic proposer stands in for an unreliable rule generator (an LLM, a profiler, a
person). For each sample it mixes "sound" proposals (min-max ranges, not-null rules, observed
domains, template dependencies and correlations) with "flawed" ones of the kinds that small
samples and language models produce:
  * overfit ranges: central [5%, 95%] sample quantiles presented as 95% rules;
  * overfit domains: the most frequent values covering about 90% of the sample;
  * weak correlations: pairs with sample |r| between 0.4 and 0.7 claimed at |rho| >= 0.7;
  * spurious dependencies: low-cardinality left-hand sides paired with arbitrary columns;
  * shifted ranges: [min, median] presented as a full-range rule.
The share of flawed proposals is set to 0%, 25%, 50% or 75%. Every proposal is judged on the
unseen rows of the same dataset (as in the hold-out benchmark); we compare accepting every
proposal with certifying them with VERDICT on the n sample rows.
Output: results/stress_proposer_runs.csv
"""
import argparse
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
from src.verdict import certify_rules, domain_candidates, _canon_values  # noqa: E402

SIZES = [50, 100, 200, 300]
FLAWED_SHARES = [0.0, 0.25, 0.5, 0.75]


def numeric_cols(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
            and df[c].nunique() > 10]


def sound_pool(sample, profile):
    rules = [r for r in v2.generate_rules(sample, profile)
             if r["rule_type"] in ("range", "not_null", "correlation", "functional_dependency")]
    return rules + domain_candidates(sample)


def flawed_pool(sample, rng):
    rules, k = [], 0
    for c in numeric_cols(sample):
        x = sample[c].dropna()
        if len(x) < 5:
            continue
        lo, hi = float(x.quantile(0.05)), float(x.quantile(0.95))
        if hi > lo:
            rules.append({"rule_id": f"f{k}", "rule_type": "range", "column": c, "params": {"min": lo, "max": hi}})
            k += 1
        med = float(x.median())
        if med > float(x.min()):
            rules.append({"rule_id": f"f{k}", "rule_type": "range", "column": c,
                          "params": {"min": float(x.min()), "max": med}})
            k += 1
    for c in sample.columns:
        s = sample[c].dropna()
        if s.nunique() < 4 or s.nunique() > 120:
            continue
        vc = _canon_values(s).value_counts(normalize=True)
        keep = vc[vc.cumsum() <= 0.90].index.tolist()
        if keep and len(keep) < len(vc):
            rules.append({"rule_id": f"f{k}", "rule_type": "domain", "column": c, "params": {"values": keep}})
            k += 1
    nc = numeric_cols(sample)
    for i, a in enumerate(nc):
        for b in nc[i + 1:]:
            r = sample[[a, b]].dropna().corr().iloc[0, 1]
            if 0.4 <= abs(r) < 0.7:
                rules.append({"rule_id": f"f{k}", "rule_type": "correlation", "columns": [a, b],
                              "params": {"min_correlation": 0.7}})
                k += 1
    low = [c for c in sample.columns if 2 <= sample[c].nunique() <= 30]
    for a in low:
        others = [c for c in sample.columns if c != a]
        if others:
            b = others[rng.integers(len(others))]
            rules.append({"rule_id": f"f{k}", "rule_type": "functional_dependency", "columns": [a, b], "params": {}})
            k += 1
    return rules


def judge(rule, hold):
    try:
        return bool(v2.valid_on(rule, hold))
    except Exception:
        return False


def run_one(args):
    name, n, seed = args
    full = v2.load(name)
    rng = np.random.default_rng(10_000 * seed + n)
    idx = rng.permutation(len(full))
    sample = full.iloc[idx[:n]].reset_index(drop=True)
    hold = full.iloc[idx[n:n + v2.HOLDOUT_CAP]].reset_index(drop=True)
    profile = v2.profile_dataframe(sample)
    sound = sound_pool(sample, profile)
    flawed = flawed_pool(sample, np.random.default_rng(seed + 7))
    for r in sound:
        r["_valid"] = judge(r, hold)
    for r in flawed:
        r["_valid"] = judge(r, hold)
    out = []
    prop_rng = np.random.default_rng(seed * 31 + n)
    total = min(len(sound), 40)
    for share in FLAWED_SHARES:
        n_bad = min(int(round(share * total)), len(flawed))
        n_good = min(total - n_bad, len(sound))
        good = [sound[i] for i in prop_rng.choice(len(sound), size=n_good, replace=False)] if n_good else []
        bad = [flawed[i] for i in prop_rng.choice(len(flawed), size=n_bad, replace=False)] if n_bad else []
        props = [dict(r, rule_id=f"p{i}") for i, r in enumerate(good + bad)]
        if not props:
            continue
        accepted = certify_rules([{k: v for k, v in r.items() if k != "_valid"} for r in props], sample,
                                 profile=profile, n_permutations=200)["accepted_rules"]
        acc_ids = {r["rule_id"] for r in accepted}
        inv_all = sum(not r["_valid"] for r in props)
        inv_cert = sum(not r["_valid"] for r in props if r["rule_id"] in acc_ids)
        out.append({"dataset": name, "n": n, "seed": seed, "flawed_share": share, "proposed": len(props),
                    "flawed_proposed": n_bad, "invalid_proposed": inv_all, "accepted": len(acc_ids),
                    "invalid_accepted": inv_cert,
                    "valid_accepted": len(acc_ids) - inv_cert, "valid_proposed": len(props) - inv_all})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    jobs = [(d, n, s) for d in v2.DATASETS for n in SIZES for s in range(a.seeds)]
    rows = []
    with Pool(a.workers) as pool:
        for res in pool.imap_unordered(run_one, jobs):
            rows.extend(res)
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "stress_proposer_runs.csv"), index=False)
    print("wrote", len(rows), "rows")


if __name__ == "__main__":
    main()
