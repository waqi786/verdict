"""Adds "VERDICT + domains" to the 14-dataset hold-out benchmark.

Same samples, held-out rows and injected errors as population_holdout_benchmark_v2.py;
the only change is that VERDICT also receives data-derived domain candidates
(src.verdict.domain_candidates), certified with the split-sample test of Proposition 3.
Output: results/holdout_v2_verdict_domain.csv (same columns as holdout_v2_runs.csv).
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import experiments.population_holdout_benchmark_v2 as v2  # noqa: E402
from src.verdict import certify_rules, domain_candidates, fd_split_candidates  # noqa: E402

METHOD = "VERDICT + domains"
VARIANTS = {"domains": "VERDICT + domains", "exactfd": "VERDICT-X (exact dependencies)"}
VARIANT = "domains"


def build_candidates(sample, profile):
    base = v2.generate_rules(sample, profile)
    if VARIANT == "exactfd":
        base = [r for r in base if r.get("rule_type") != "functional_dependency"] + fd_split_candidates(sample)
    return base + domain_candidates(sample)


def run_one(args):
    name, n, seed, n_perm = args
    full = v2.load(name)
    if n >= len(full) - 100:
        return []
    rng = np.random.default_rng(10_000 * seed + n)
    idx = rng.permutation(len(full))
    sample = full.iloc[idx[:n]].reset_index(drop=True)
    hold = full.iloc[idx[n:n + v2.HOLDOUT_CAP]].reset_index(drop=True)
    err_rng = np.random.default_rng(99_991 * seed + 7 * n + 1)
    err_base = hold.iloc[:v2.ERROR_ROWS].reset_index(drop=True)
    corrupted, err_mask, err_types = v2.inject_errors(err_base, full, err_rng)
    profile = v2.profile_dataframe(sample)
    candidates = build_candidates(sample, profile)
    t0 = time.time()
    accepted = certify_rules(candidates, sample, profile=profile, n_permutations=n_perm, alpha=0.05)["accepted_rules"]
    secs = time.time() - t0
    alarm = np.zeros(len(hold), dtype=bool)
    det = np.zeros(len(corrupted), dtype=bool)
    records = []
    for rule in accepted:
        try:
            valid = v2.valid_on(rule, hold)
        except Exception:
            valid = False
        rtype = rule.get("rule_type")
        records.append((rtype, "single" if rtype in v2.SINGLE else "cross", valid))
        if rtype in v2.ROW_LEVEL:
            m = v2.row_flags(rule, hold, sample)
            if m is not None:
                alarm |= m
        try:
            f = v2.row_flags(rule, corrupted, sample)
        except Exception:
            f = None
        if f is not None:
            det |= f
    tp = int((det & err_mask).sum()); fp = int((det & ~err_mask).sum()); fn = int((~det & err_mask).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    by_type = {}
    for kind in ("missing", "outlier", "unseen_category", "swap"):
        sel = np.array([t == kind for t in err_types])
        rows_k = np.where(err_mask)[0][sel] if sel.any() else np.array([], dtype=int)
        by_type[f"recall_{kind}"] = float(det[rows_k].mean()) if len(rows_k) else np.nan
    base = {"dataset": name, "n": n, "seed": seed, "method": VARIANTS[VARIANT], "seconds": secs,
            "candidates": len(candidates), "alarm_rate": float(alarm.mean()),
            "det_precision": prec, "det_recall": rec, "det_f1": f1,
            "det_false_alarm": fp / max(int((~err_mask).sum()), 1), **by_type}
    out = []
    for family in ["all", "single", "cross"]:
        sel = [r for r in records if family == "all" or r[1] == family]
        bad = sum(1 for r in sel if not r[2])
        out.append({**base, "family": family, "accepted": len(sel), "valid": len(sel) - bad, "invalid": bad,
                    "fdp": bad / len(sel) if sel else 0.0})
    for rtype in sorted({r[0] for r in records}):
        sel = [r for r in records if r[0] == rtype]
        bad = sum(1 for r in sel if not r[2])
        out.append({**base, "family": f"type:{rtype}", "accepted": len(sel), "valid": len(sel) - bad,
                    "invalid": bad, "fdp": bad / len(sel)})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=12)
    p.add_argument("--perm", type=int, default=200)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--variant", choices=sorted(VARIANTS), default="domains")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    global VARIANT
    VARIANT = a.variant
    if a.out is None:
        a.out = os.path.join(ROOT, "results", "holdout_v2_verdict_domain.csv" if VARIANT == "domains"
                             else f"holdout_v2_{VARIANT}.csv")
    jobs = [(d, n, s, a.perm) for d in v2.DATASETS for n in v2.SAMPLE_SIZES for s in range(a.seeds)]
    rows, t0 = [], time.time()
    with Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(run_one, jobs, chunksize=4)):
            rows.extend(res)
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(jobs)} jobs, {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out, len(rows), "rows in", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
