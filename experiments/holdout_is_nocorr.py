"""In-sample validation without correlation candidates (fair arm for VERDICT, which has correlation off).

Same samples, held-out rows and grid as results/holdout_v3_runs.csv (20 datasets, 11 sizes,
12 seeds, 200 permutations). Only the method "VERDICT-IS (no correlation)" is computed.
Output: results/holdout_is_nocorr_runs.csv, with checkpointing to <out>.partial.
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
from experiments.population_holdout_benchmark_v2 import (  # noqa: E402
    DATASETS, SAMPLE_SIZES, SINGLE, ROW_LEVEL, load, valid_on, row_flags, inject_errors)
from experiments.population_holdout_benchmark import HOLDOUT_CAP  # noqa: E402
from src.profiler import profile_dataframe  # noqa: E402
from src.rule_generator import generate_rules  # noqa: E402
from src.statistical_validator import validate_all_rules  # noqa: E402

METHOD = "VERDICT-IS (no correlation)"
ERROR_ROWS = 2000
V3_DATASETS = [d for d in DATASETS] + ["pmlb_spambase", "pmlb_wine_quality_white", "pmlb_phoneme",
                                      "pmlb_page_blocks", "pmlb_satimage", "pmlb_pendigits"]


def run_one(args):
    name, n, seed, n_perm = args
    full = load(name)
    if n >= len(full) - 100:
        return []
    rng = np.random.default_rng(10_000 * seed + n)
    idx = rng.permutation(len(full))
    sample = full.iloc[idx[:n]].reset_index(drop=True)
    hold = full.iloc[idx[n:n + HOLDOUT_CAP]].reset_index(drop=True)
    err_rng = np.random.default_rng(99_991 * seed + 7 * n + 1)
    err_base = hold.iloc[:ERROR_ROWS].reset_index(drop=True)
    corrupted, err_mask, err_types = inject_errors(err_base, full, err_rng)
    profile = profile_dataframe(sample)
    candidates = [r for r in generate_rules(sample, profile) if r.get("rule_type") != "correlation"]
    t0 = time.time()
    accepted = validate_all_rules(candidates, sample, n_permutations=n_perm, alpha=0.05)["accepted_rules"]
    secs = time.time() - t0
    records = []
    alarm = np.zeros(len(hold), dtype=bool)
    det = np.zeros(len(corrupted), dtype=bool)
    for rule in accepted:
        try:
            valid = valid_on(rule, hold)
        except Exception:
            valid = False
        rtype = rule.get("rule_type")
        records.append((rtype, "single" if rtype in SINGLE else "cross", valid))
        if rtype in ROW_LEVEL:
            m = row_flags(rule, hold, sample)
            if m is not None:
                alarm |= m
        try:
            f = row_flags(rule, corrupted, sample)
        except Exception:
            f = None
        if f is not None:
            det |= f
    tp = int((det & err_mask).sum()); fp = int((det & ~err_mask).sum()); fn = int((~det & err_mask).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    base = {"dataset": name, "n": n, "seed": seed, "method": METHOD, "seconds": secs,
            "candidates": len(candidates), "alarm_rate": float(alarm.mean()),
            "det_precision": prec, "det_recall": rec, "det_f1": f1,
            "det_false_alarm": fp / max(int((~err_mask).sum()), 1)}
    out = []
    for family in ["all", "single", "cross"]:
        sel = [r for r in records if family == "all" or r[1] == family]
        bad = sum(1 for r in sel if not r[2])
        out.append({**base, "family": family, "accepted": len(sel), "valid": len(sel) - bad,
                    "invalid": bad, "fdp": bad / len(sel) if sel else 0.0})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=12)
    p.add_argument("--perm", type=int, default=200)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default=os.path.join(ROOT, "results", "holdout_is_nocorr_runs.csv"))
    a = p.parse_args()
    jobs = [(d, n, s, a.perm) for d in V3_DATASETS for n in SAMPLE_SIZES for s in range(a.seeds)]
    rows, t0 = [], time.time()
    if os.path.exists(a.out + ".partial"):
        done = pd.read_csv(a.out + ".partial")
        keys = set(map(tuple, done[["dataset", "n", "seed"]].drop_duplicates().values.tolist()))
        rows = done.to_dict("records")
        jobs = [j for j in jobs if (j[0], j[1], j[2]) not in keys]
        print(f"resuming: {len(keys)} jobs done, {len(jobs)} to go", flush=True)
    with Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(run_one, jobs, chunksize=2)):
            rows.extend(res)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)} jobs, {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(a.out + ".partial", index=False)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out, len(rows), "rows in", round(time.time() - t0), "s", flush=True)
