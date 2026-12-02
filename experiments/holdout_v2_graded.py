"""Adds "VERDICT-G" (graded certificates) to the 14-dataset hold-out benchmark.

Same samples, held-out rows and injected errors as population_holdout_benchmark_v2.py;
candidates are those of VERDICT+D. Single-column rules that cannot be certified at 0.95 are
returned with the coverage the sample certifies (src.verdict.graded_certify, at least 0.75).
A rule is invalid when its held-out satisfaction is below its own claim (0.95 for fully
certified rules, the graded coverage otherwise; cross-column rules as in v2).
Outputs: results/holdout_v2_graded.csv (v2 columns) and results/graded_calibration.csv
(one row per accepted single-column rule: claim and held-out satisfaction).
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
from src.statistical_validator import evaluate_rule  # noqa: E402
from src.verdict import GRADED_TYPES, domain_candidates, graded_certify, nonnegativity_candidates  # noqa: E402

METHOD = "VERDICT-G+R"
MIN_COV = 0.75
NONNEG = False
NO_RANGES = False


def satisfaction(rule, hold):
    if rule.get("rule_type") == "domain":
        s = hold[rule["column"]].dropna()
        return float(v2.canon(s).isin(set(rule["params"]["values"])).mean()) if len(s) else 1.0
    return float(evaluate_rule(rule, hold))


def run_one(args):
    name, n, seed, n_perm = args
    full = v2.load(name)
    if n >= len(full) - 100:
        return [], []
    rng = np.random.default_rng(10_000 * seed + n)
    idx = rng.permutation(len(full))
    sample = full.iloc[idx[:n]].reset_index(drop=True)
    hold = full.iloc[idx[n:n + v2.HOLDOUT_CAP]].reset_index(drop=True)
    err_rng = np.random.default_rng(99_991 * seed + 7 * n + 1)
    err_base = hold.iloc[:v2.ERROR_ROWS].reset_index(drop=True)
    corrupted, err_mask, err_types = v2.inject_errors(err_base, full, err_rng)
    profile = v2.profile_dataframe(sample)
    candidates = v2.generate_rules(sample, profile) + domain_candidates(sample)
    if NONNEG:
        candidates = candidates + nonnegativity_candidates(sample)
    t0 = time.time()
    accepted = graded_certify(candidates, sample, profile=profile, n_permutations=n_perm, alpha=0.05, min_coverage=MIN_COV,
                              graded_types=(GRADED_TYPES - {"range"}) if NO_RANGES else None)["accepted_rules"]
    secs = time.time() - t0
    alarm = np.zeros(len(hold), dtype=bool)
    det = np.zeros(len(corrupted), dtype=bool)
    records = []
    calib = []
    for rule in accepted:
        try:
            if rule.get("rule_type") in GRADED_TYPES:
                sat = satisfaction(rule, hold)
                valid = sat >= rule["claimed_coverage"]
                calib.append({"dataset": name, "n": n, "seed": seed, "rule_type": rule["rule_type"],
                              "certificate": rule["certificate"], "claim": rule["claimed_coverage"],
                              "holdout_satisfaction": sat})
            else:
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
    base = {"dataset": name, "n": n, "seed": seed, "method": METHOD, "seconds": secs,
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
    return out, calib


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=12)
    p.add_argument("--perm", type=int, default=200)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", default=os.path.join(ROOT, "results", "holdout_v2_graded.csv"))
    p.add_argument("--calib", default=os.path.join(ROOT, "results", "graded_calibration.csv"))
    p.add_argument("--min-coverage", type=float, default=0.75)
    p.add_argument("--nonneg", action="store_true")
    p.add_argument("--no-graded-ranges", action="store_true")
    p.add_argument("--method", default="VERDICT-G+R")
    p.add_argument("--sizes", nargs="*", type=int, default=None)
    a = p.parse_args()
    global MIN_COV, NONNEG, METHOD, NO_RANGES
    MIN_COV, NONNEG, METHOD, NO_RANGES = a.min_coverage, a.nonneg, a.method, a.no_graded_ranges
    jobs = [(d, n, s, a.perm) for d in v2.DATASETS for n in (a.sizes or v2.SAMPLE_SIZES) for s in range(a.seeds)]
    rows, calib, t0 = [], [], time.time()
    with Pool(a.workers) as pool:
        for i, (res, cal) in enumerate(pool.imap_unordered(run_one, jobs, chunksize=4)):
            rows.extend(res)
            calib.extend(cal)
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(jobs)} jobs, {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(calib).to_csv(a.calib, index=False)
    print("wrote", a.out, len(rows), "rows in", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
