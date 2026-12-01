"""Population hold-out benchmark for data-derived quality rules.

For each large public dataset we draw a small sample of n rows, let each method
propose and accept rules on that sample only, and then check every accepted
rule on the unseen remainder of the dataset. A rule is counted as valid when it
holds on the held-out population at the level it claims:

* row-level rules (range, not_null, type, positive, regex): satisfaction >= pi0
* uniqueness: held-out distinct ratio >= pi0
* correlation: held-out |r| >= the rule's min_correlation (0.7)
* functional dependency: held-out group purity >= 0.9 (the generator threshold)
* other cross-column rules: held-out satisfaction >= pi0

No author-written labels are involved. Outputs go to results/holdout_*.csv.
"""

import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from src.profiler import profile_dataframe  # noqa: E402
from src.rule_generator import generate_rules  # noqa: E402
from src.statistical_validator import validate_all_rules, evaluate_rule  # noqa: E402
from src.verdict import certify_rules  # noqa: E402
from experiments.baselines.heuristic_baseline import run_heuristic_baseline  # noqa: E402

DATASETS = ["adult_census", "bank_marketing", "california_housing", "bike_sharing_hour",
            "online_shoppers", "air_quality", "mushroom", "abalone"]
SAMPLE_SIZES = [20, 30, 50, 75, 100, 150, 200, 300, 500, 1000]
PI0 = 0.95
HOLDOUT_CAP = 20000
ROW_LEVEL = {"range", "not_null", "type", "positive", "regex"}
SINGLE = ROW_LEVEL | {"unique"}

_CACHE = {}


def load(name):
    if name not in _CACHE:
        _CACHE[name] = pd.read_csv(os.path.join(ROOT, "experiments", "datasets", f"{name}.csv"))
    return _CACHE[name]


def holdout_valid(rule, hold):
    rtype = rule.get("rule_type")
    try:
        score = evaluate_rule(rule, hold)
    except Exception:
        return False
    if rtype == "correlation":
        return score >= float(rule.get("params", {}).get("min_correlation", 0.7))
    if rtype == "functional_dependency":
        return score >= 0.9
    return score >= PI0


def violation_mask(rule, hold):
    rtype = rule.get("rule_type")
    col = rule.get("column")
    if col is None or col not in hold.columns:
        return None
    s = hold[col]
    if rtype == "range":
        p = rule.get("params", {})
        num = pd.to_numeric(s, errors="coerce")
        return (num.notna() & ((num < p["min"]) | (num > p["max"]))).values
    if rtype == "not_null":
        return s.isna().values
    if rtype == "positive":
        num = pd.to_numeric(s, errors="coerce")
        return (num.notna() & (num < rule.get("params", {}).get("min", 0))).values
    if rtype == "regex":
        pat = rule.get("params", {}).get("pattern", "")
        return (s.notna() & ~s.astype(str).str.match(pat)).values
    return None


def score_method(method, accepted, hold):
    rows = []
    alarm = np.zeros(len(hold), dtype=bool)
    for rule in accepted:
        valid = holdout_valid(rule, hold)
        family = "single" if rule.get("rule_type") in SINGLE else "cross"
        rows.append((rule.get("rule_type"), family, valid))
        if rule.get("rule_type") in ROW_LEVEL:
            mask = violation_mask(rule, hold)
            if mask is not None:
                alarm |= mask
    return rows, float(alarm.mean()) if len(hold) else 0.0


def run_one(args):
    name, n, seed, n_perm, methods = args
    full = load(name)
    if n >= len(full) - 100:
        return []
    rng = np.random.default_rng(10_000 * seed + n)
    idx = rng.permutation(len(full))
    sample = full.iloc[idx[:n]].reset_index(drop=True)
    hold = full.iloc[idx[n:n + HOLDOUT_CAP]].reset_index(drop=True)

    profile = profile_dataframe(sample)
    candidates = generate_rules(sample, profile)
    out = []
    runs = []
    if "Heuristic profiling" in methods:
        t0 = time.time()
        heur = run_heuristic_baseline(sample)
        runs.append(("Heuristic profiling", heur, time.time() - t0))
    if "SmallDQ in-sample" in methods:
        t0 = time.time()
        v1 = validate_all_rules(candidates, sample, n_permutations=n_perm, alpha=0.05)["accepted_rules"]
        runs.append(("SmallDQ in-sample", v1, time.time() - t0))
    if "VERDICT" in methods:
        t0 = time.time()
        vd = certify_rules(candidates, sample, profile=profile, n_permutations=n_perm, alpha=0.05)["accepted_rules"]
        runs.append(("VERDICT", vd, time.time() - t0))
    for method, accepted, secs in runs:
        rows, alarm = score_method(method, accepted, hold)
        for family in ["all", "single", "cross"]:
            sel = [r for r in rows if family == "all" or r[1] == family]
            n_acc = len(sel)
            n_bad = sum(1 for r in sel if not r[2])
            out.append({
                "dataset": name, "n": n, "seed": seed, "method": method, "family": family,
                "accepted": n_acc, "valid": n_acc - n_bad, "invalid": n_bad,
                "fdp": (n_bad / n_acc) if n_acc else 0.0,
                "alarm_rate": alarm, "seconds": secs, "candidates": len(candidates),
            })
        for rtype in sorted({r[0] for r in rows}):
            sel = [r for r in rows if r[0] == rtype]
            out.append({
                "dataset": name, "n": n, "seed": seed, "method": method, "family": f"type:{rtype}",
                "accepted": len(sel), "valid": sum(r[2] for r in sel), "invalid": sum(not r[2] for r in sel),
                "fdp": sum(not r[2] for r in sel) / len(sel), "alarm_rate": alarm, "seconds": secs,
                "candidates": len(candidates),
            })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--perm", type=int, default=200)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--sizes", nargs="*", type=int, default=SAMPLE_SIZES)
    parser.add_argument("--methods", nargs="*", default=["Heuristic profiling", "SmallDQ in-sample", "VERDICT"])
    parser.add_argument("--out", default=os.path.join(ROOT, "results", "holdout_runs.csv"))
    parser.add_argument("--merge", action="store_true",
                        help="replace only the listed methods' rows in an existing --out file")
    args = parser.parse_args()
    jobs = [(d, n, s, args.perm, tuple(args.methods)) for d in args.datasets for n in args.sizes for s in range(args.seeds)]
    rows = []
    t0 = time.time()
    with Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(run_one, jobs, chunksize=2)):
            rows.extend(res)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)} jobs, {time.time() - t0:.0f}s", flush=True)
    new = pd.DataFrame(rows)
    if args.merge and os.path.exists(args.out):
        old = pd.read_csv(args.out)
        new = pd.concat([old[~old.method.isin(args.methods)], new], ignore_index=True)
    new.to_csv(args.out, index=False)
    print("wrote", args.out, len(rows), "rows in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
