"""Extended hold-out benchmark: 14 datasets, 4 methods, injected-error detection.

Extends population_holdout_benchmark.py with
* six additional public datasets (diamonds, nyc_taxis, magic, letter, nursery, shuttle)
* a Deequ-style baseline (experiments/baselines/deequ_style_baseline.py)
* an error-detection test: 10% of 2,000 held-out rows receive one injected
  error each (missing value, gross numeric outlier, unseen category, or a swap
  of a low-cardinality value), and every method's row-level rules (plus
  dependency rules, applied with the sample's LHS -> RHS mapping) flag rows.

Samples are drawn with exactly the same seeds as the original benchmark, so the
Heuristic / in-sample / VERDICT rows for the original eight datasets are the
same runs. Output: results/holdout_v2_runs.csv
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
from src.statistical_validator import validate_all_rules  # noqa: E402
from src.verdict import certify_rules  # noqa: E402
from experiments.baselines.heuristic_baseline import run_heuristic_baseline  # noqa: E402
from experiments.baselines.deequ_style_baseline import run_deequ_style_baseline, canon  # noqa: E402
from experiments.population_holdout_benchmark import holdout_valid, violation_mask, PI0, HOLDOUT_CAP  # noqa: E402

ORIGINAL = ["adult_census", "bank_marketing", "california_housing", "bike_sharing_hour",
            "online_shoppers", "air_quality", "mushroom", "abalone"]
NEW = ["diamonds", "nyc_taxis", "magic", "letter", "nursery", "shuttle"]
DATASETS = ORIGINAL + NEW
SAMPLE_SIZES = [20, 30, 50, 60, 75, 90, 100, 150, 200, 300, 500]
METHODS = ["Heuristic profiling", "Deequ rules (port)", "VERDICT-IS", "VERDICT"]
ROW_LEVEL = {"range", "not_null", "type", "positive", "regex", "domain"}
SINGLE = ROW_LEVEL | {"unique", "completeness_at_least", "domain_fraction"}
ERROR_ROWS, ERROR_RATE = 2000, 0.10

_CACHE = {}


def load(name):
    if name not in _CACHE:
        _CACHE[name] = pd.read_csv(os.path.join(ROOT, "experiments", "datasets", f"{name}.csv"))
    return _CACHE[name]


def valid_on(rule, hold):
    rtype = rule.get("rule_type")
    col = rule.get("column")
    if rtype in ("domain", "domain_fraction", "completeness_at_least"):
        s = hold[col]
        if rtype == "completeness_at_least":
            return float(s.notna().mean()) >= rule["params"]["min_completeness"]
        inside = canon(s.dropna()).isin(set(rule["params"]["values"]))
        share = float(inside.mean()) if len(inside) else 1.0
        return share >= (PI0 if rtype == "domain" else rule["params"]["min_fraction"])
    return holdout_valid(rule, hold)


def row_flags(rule, frame, sample):
    """Boolean array of rows in `frame` that violate `rule` (None if not row-checkable)."""
    rtype = rule.get("rule_type")
    if rtype == "domain":
        s = frame[rule["column"]]
        return (s.notna() & ~canon(s).isin(set(rule["params"]["values"]))).values
    if rtype == "functional_dependency":
        lhs, rhs = rule["columns"][0], rule["columns"][-1]
        sub = sample[[lhs, rhs]].dropna()
        if sub.empty:
            return None
        mapping = sub.groupby(lhs)[rhs].agg(lambda x: x.value_counts().index[0])
        expected = frame[lhs].map(mapping)
        known = expected.notna() & frame[rhs].notna()
        return (known & (frame[rhs] != expected)).values
    if rtype in ROW_LEVEL:
        return violation_mask(rule, frame)
    return None


def inject_errors(frame, full, rng):
    """Inject one error into ERROR_RATE of the rows. Returns (corrupted_frame, mask, types)."""
    df = frame.copy()
    for c in df.columns:
        if pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].astype(object)
        elif pd.api.types.is_integer_dtype(df[c]):
            df[c] = df[c].astype("float64")
    n_err = int(round(ERROR_RATE * len(df)))
    rows = rng.choice(len(df), size=n_err, replace=False)
    mask = np.zeros(len(df), dtype=bool)
    mask[rows] = True
    types = []
    cols = list(df.columns)
    numeric = {c: pd.api.types.is_numeric_dtype(full[c]) and not pd.api.types.is_bool_dtype(full[c]) for c in cols}
    low_card = {c: full[c].nunique(dropna=True) <= 30 for c in cols}
    for r in rows:
        col = cols[rng.integers(len(cols))]
        options = ["missing"]
        if numeric[col]:
            options.append("outlier")
        else:
            options.append("unseen_category")
        if low_card[col] and full[col].nunique(dropna=True) >= 2:
            options.append("swap")
        kind = options[rng.integers(len(options))]
        value = df.iat[r, cols.index(col)]
        if kind == "missing":
            new = np.nan
        elif kind == "outlier":
            span = float(full[col].max() - full[col].min()) or 1.0
            new = float(value) * 10 if pd.notna(value) and float(value) != 0 else float(full[col].max()) + 10 * span
            if new == value:
                new = float(full[col].max()) + 10 * span
        elif kind == "unseen_category":
            new = f"{value}_corrupted"
        else:
            choices = [v for v in full[col].dropna().unique() if v != value]
            new = choices[rng.integers(len(choices))]
        if kind == "unseen_category" and df[col].dtype != object:
            df[col] = df[col].astype(object)
        try:
            df.iat[r, cols.index(col)] = new
        except (TypeError, ValueError):
            df[col] = df[col].astype(object)
            df.iat[r, cols.index(col)] = new
        types.append(kind)
    return df, mask, types


def run_one(args):
    name, n, seed, n_perm = args
    full = load(name)
    if n >= len(full) - 100:
        return []
    rng = np.random.default_rng(10_000 * seed + n)          # same as original benchmark
    idx = rng.permutation(len(full))
    sample = full.iloc[idx[:n]].reset_index(drop=True)
    hold = full.iloc[idx[n:n + HOLDOUT_CAP]].reset_index(drop=True)
    err_rng = np.random.default_rng(99_991 * seed + 7 * n + 1)
    err_base = hold.iloc[:ERROR_ROWS].reset_index(drop=True)
    corrupted, err_mask, err_types = inject_errors(err_base, full, err_rng)

    profile = profile_dataframe(sample)
    candidates = generate_rules(sample, profile)
    runs = []
    t0 = time.time(); runs.append(("Heuristic profiling", run_heuristic_baseline(sample), time.time() - t0))
    t0 = time.time(); runs.append(("Deequ rules (port)", run_deequ_style_baseline(sample), time.time() - t0))
    t0 = time.time()
    runs.append(("VERDICT-IS", validate_all_rules(candidates, sample, n_permutations=n_perm, alpha=0.05)["accepted_rules"], time.time() - t0))
    t0 = time.time()
    runs.append(("VERDICT", certify_rules(candidates, sample, profile=profile, n_permutations=n_perm, alpha=0.05)["accepted_rules"], time.time() - t0))
    # VERDICT-S: correlation candidates are proposed on one half of the sample and
    # certified on the other half, so the strength test is not selection-biased.
    t0 = time.time()
    rng_split = np.random.default_rng(777 + seed)
    perm_idx = rng_split.permutation(len(sample))
    half = len(sample) // 2
    s_prop, s_cert = sample.iloc[perm_idx[:half]], sample.iloc[perm_idx[half:]]
    corr_prop = [r for r in generate_rules(s_prop, profile_dataframe(s_prop)) if r.get("rule_type") == "correlation"]
    corr_cert = certify_rules(corr_prop, s_cert, profile=profile, n_permutations=n_perm, alpha=0.05, allow_correlation=True)["accepted_rules"] if corr_prop else []
    verdict_acc = [acc for m, acc, _ in runs if m == "VERDICT"][0]
    runs.append(("VERDICT-S", [r for r in verdict_acc if r.get("rule_type") != "correlation"] + corr_cert, time.time() - t0))

    out = []
    for method, accepted, secs in runs:
        alarm = np.zeros(len(hold), dtype=bool)
        det = np.zeros(len(corrupted), dtype=bool)
        records = []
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
        by_type = {}
        for kind in ("missing", "outlier", "unseen_category", "swap"):
            sel = np.array([t == kind for t in err_types])
            rows_k = np.where(err_mask)[0][sel] if sel.any() else np.array([], dtype=int)
            by_type[f"recall_{kind}"] = float(det[rows_k].mean()) if len(rows_k) else np.nan
        base = {"dataset": name, "n": n, "seed": seed, "method": method, "seconds": secs,
                "candidates": len(candidates), "alarm_rate": float(alarm.mean()),
                "det_precision": prec, "det_recall": rec, "det_f1": f1,
                "det_false_alarm": fp / max(int((~err_mask).sum()), 1), **by_type}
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
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--datasets", nargs="*", default=DATASETS)
    p.add_argument("--sizes", nargs="*", type=int, default=SAMPLE_SIZES)
    p.add_argument("--out", default=os.path.join(ROOT, "results", "holdout_v2_runs.csv"))
    a = p.parse_args()
    jobs = [(d, n, s, a.perm) for d in a.datasets for n in a.sizes for s in range(a.seeds)]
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
    print("wrote", a.out, len(rows), "rows in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
