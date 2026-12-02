"""Trade-off of the graded mode: minimum claimed coverage vs detection and false alarms.

For the real-error tables (Raha) and the hold-out benchmark with injected errors, VERDICT-G
is run once per sample with the lowest threshold (0.75); the rule set at a higher threshold t
is the subset of rules whose claim is at least t (fully certified rules claim 0.95), so every
point of the curve has the same guarantee. t = 0.95 is strict VERDICT+D.
Output: results/graded_threshold_sweep.csv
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
import experiments.real_error_benchmark as rb  # noqa: E402
from src.verdict import GRADED_TYPES, domain_candidates, graded_certify  # noqa: E402

THRESHOLDS = [0.75, 0.80, 0.85, 0.90, 0.925, 0.95]


def flags_for(rules, batch, sample, types):
    det = {t: np.zeros(len(batch), dtype=bool) for t in THRESHOLDS}
    for r in rules:
        if r.get("rule_type") not in types:
            continue
        try:
            f = v2.row_flags(r, batch, sample)
        except Exception:
            f = None
        if f is None:
            continue
        f = np.asarray(f, dtype=bool)
        for t in THRESHOLDS:
            if r["claimed_coverage"] >= t - 1e-12:
                det[t] |= f
    return det


def prf(det, truth):
    tp = int((det & truth).sum()); fp = int((det & ~truth).sum()); fn = int((~det & truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0), fp / max(int((~truth).sum()), 1)


def real_job(args):
    name, n, seed, source = args
    dirty, clean, err = rb.load_pair(name)
    idx = np.random.default_rng(31_337 * seed + n).permutation(len(dirty))
    sample = (clean if source == "clean" else dirty).iloc[idx[:n]].reset_index(drop=True)
    hold_idx = idx[n:n + v2.HOLDOUT_CAP]
    batch = rb.conform(dirty.iloc[hold_idx].reset_index(drop=True), sample)
    truth = err[hold_idx]
    profile = v2.profile_dataframe(sample)
    cands = v2.generate_rules(sample, profile) + domain_candidates(sample)
    rules = graded_certify(cands, sample, profile=profile, graded_types=GRADED_TYPES - {"range"})["accepted_rules"]
    det = flags_for(rules, batch, sample, v2.ROW_LEVEL | {"functional_dependency"})
    out = []
    for t in THRESHOLDS:
        p, r, f, fa = prf(det[t], truth)
        out.append({"benchmark": f"real ({source} mining)", "dataset": name, "n": n, "seed": seed, "threshold": t,
                    "precision": p, "recall": r, "f1": f, "false_alarm": fa})
    return out


def holdout_job(args):
    name, n, seed = args
    full = v2.load(name)
    if n >= len(full) - 100:
        return []
    idx = np.random.default_rng(10_000 * seed + n).permutation(len(full))
    sample = full.iloc[idx[:n]].reset_index(drop=True)
    hold = full.iloc[idx[n:n + v2.HOLDOUT_CAP]].reset_index(drop=True)
    err_rng = np.random.default_rng(99_991 * seed + 7 * n + 1)
    corrupted, err_mask, _ = v2.inject_errors(hold.iloc[:v2.ERROR_ROWS].reset_index(drop=True), full, err_rng)
    profile = v2.profile_dataframe(sample)
    cands = v2.generate_rules(sample, profile) + domain_candidates(sample)
    rules = graded_certify(cands, sample, profile=profile, graded_types=GRADED_TYPES - {"range"})["accepted_rules"]
    det = flags_for(rules, corrupted, sample, set(GRADED_TYPES) | v2.ROW_LEVEL | {"functional_dependency", "correlation", "unique"})
    out = []
    for t in THRESHOLDS:
        p, r, f, fa = prf(det[t], err_mask)
        out.append({"benchmark": "hold-out (injected)", "dataset": name, "n": n, "seed": seed, "threshold": t,
                    "precision": p, "recall": r, "f1": f, "false_alarm": fa})
    return out


def main():
    real = [(d, n, s, src) for src in ("clean", "dirty") for d in rb.DATASETS for n in (100, 200, 300, 500) for s in range(5)]
    hold = [(d, n, s) for d in v2.DATASETS for n in (20, 30, 50, 60, 75, 90) for s in range(12)]
    rows = []
    with Pool(2) as pool:
        for res in pool.imap_unordered(real_job, real):
            rows.extend(res)
        for res in pool.imap_unordered(holdout_job, hold, chunksize=4):
            rows.extend(res)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(ROOT, "results", "graded_threshold_sweep.csv"), index=False)
    print(d.groupby(["benchmark", "threshold"])[["precision", "recall", "f1", "false_alarm"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
