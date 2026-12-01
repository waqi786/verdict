"""Real-error benchmark: detect naturally occurring errors with rules mined from n rows.

Uses the dirty/clean table pairs distributed with the Raha error-detection system
(Mahdavi et al., SIGMOD 2019; github.com/BigDaMa/raha, datasets/): hospital, flights,
beers, rayyan, movies_1 and tax. A row is erroneous when any of its cells differs
between the dirty and the clean version; these errors were made by real processes
or by the benchmark authors, not by our injection code.

Protocol (per dataset, sample size n and seed):
* source "clean": the n rule-mining rows are drawn from the clean table (a small
  trusted reference batch); source "dirty": they are drawn from the dirty table
  itself (no trusted data at all).
* The remaining rows of the dirty table (up to HOLDOUT_CAP) form the incoming batch.
  It is loaded with the schema of the mining sample, as typed loaders such as Spark
  do: values of a numeric column that do not parse become missing.
* Every method's accepted row-level rules (plus dependency rules, applied with the
  sample's LHS -> RHS mapping) flag rows; we report row-level precision, recall, F1
  and the share of truly clean rows that were flagged.
Output: results/real_error_runs.csv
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
from src.verdict import GRADED_TYPES, certify_rules, domain_candidates, graded_certify  # noqa: E402
from experiments.baselines.heuristic_baseline import run_heuristic_baseline  # noqa: E402
from experiments.baselines.deequ_style_baseline import run_deequ_style_baseline  # noqa: E402
from experiments.population_holdout_benchmark import HOLDOUT_CAP  # noqa: E402
from experiments.population_holdout_benchmark_v2 import ROW_LEVEL, row_flags  # noqa: E402

DATA = os.path.join(ROOT, "experiments", "datasets", "raha")
DATASETS = ["hospital", "flights", "beers", "rayyan", "movies_1", "tax"]
SIZES = [50, 100, 200, 300]
METHODS = ["Heuristic profiling", "Deequ-style suggestion", "SmallDQ in-sample", "VERDICT", "VERDICT + domains", "VERDICT-G", "VERDICT-GP"]
_CACHE = {}


def load_pair(name):
    """Dirty and clean tables with identical column names, pandas-typed, plus the row-error mask."""
    if name not in _CACHE:
        dirty = pd.read_csv(os.path.join(DATA, f"{name}_dirty.csv"), low_memory=False)
        clean = pd.read_csv(os.path.join(DATA, f"{name}_clean.csv"), low_memory=False)
        clean.columns = dirty.columns
        ds = pd.read_csv(os.path.join(DATA, f"{name}_dirty.csv"), dtype=str, keep_default_na=False)
        cs = pd.read_csv(os.path.join(DATA, f"{name}_clean.csv"), dtype=str, keep_default_na=False)
        cs.columns = ds.columns
        err = (ds.map(str.strip) != cs.map(str.strip)).any(axis=1).values
        _CACHE[name] = (dirty, clean, err)
    return _CACHE[name]


def conform(frame, schema):
    """Load `frame` with the dtypes of `schema` (numeric columns: unparseable -> missing)."""
    out = frame.copy()
    for c in out.columns:
        if pd.api.types.is_numeric_dtype(schema[c]) and not pd.api.types.is_bool_dtype(schema[c]):
            num = pd.to_numeric(out[c], errors="coerce")
            integral = pd.api.types.is_integer_dtype(schema[c]) and bool(((num.dropna() % 1) == 0).all())
            out[c] = num.astype("Int64") if integral else num.astype("float64")
        else:
            out[c] = out[c].astype(object).where(out[c].notna(), np.nan)
    return out


def run_one(args):
    name, n, seed, source, n_perm = args[:5]
    methods = args[5] if len(args) > 5 else METHODS
    dirty, clean, err = load_pair(name)
    rng = np.random.default_rng(31_337 * seed + n)
    idx = rng.permutation(len(dirty))
    base = clean if source == "clean" else dirty
    sample = base.iloc[idx[:n]].reset_index(drop=True)
    hold_idx = idx[n:n + HOLDOUT_CAP]
    batch = conform(dirty.iloc[hold_idx].reset_index(drop=True), sample)
    truth = err[hold_idx]
    profile = profile_dataframe(sample)
    candidates = generate_rules(sample, profile)
    makers = {
        "Heuristic profiling": lambda: run_heuristic_baseline(sample),
        "Deequ-style suggestion": lambda: run_deequ_style_baseline(sample),
        "SmallDQ in-sample": lambda: validate_all_rules(candidates, sample, n_permutations=n_perm, alpha=0.05)["accepted_rules"],
        "VERDICT": lambda: certify_rules(candidates, sample, profile=profile, n_permutations=n_perm, alpha=0.05)["accepted_rules"],
        "VERDICT + domains": lambda: certify_rules(candidates + domain_candidates(sample), sample, profile=profile,
                                                   n_permutations=n_perm, alpha=0.05)["accepted_rules"],
        "VERDICT-G": lambda: graded_certify(candidates + domain_candidates(sample), sample, profile=profile,
                                            n_permutations=n_perm, alpha=0.05)["accepted_rules"],
        "VERDICT-GP": lambda: graded_certify(candidates + domain_candidates(sample), sample, profile=profile,
                                             n_permutations=n_perm, alpha=0.05,
                                             graded_types=GRADED_TYPES - {"range"})["accepted_rules"],
    }
    runs = []
    for method in methods:
        t0 = time.time()
        rules = makers[method]()
        runs.append((method, rules, time.time() - t0))
    out = []
    for method, accepted, secs in runs:
        det = np.zeros(len(batch), dtype=bool)
        used = 0
        for rule in accepted:
            if rule.get("rule_type") not in ROW_LEVEL | {"functional_dependency"}:
                continue
            try:
                f = row_flags(rule, batch, sample)
            except Exception:
                f = None
            if f is not None:
                det |= np.asarray(f, dtype=bool)
                used += 1
        tp = int((det & truth).sum()); fp = int((det & ~truth).sum()); fn = int((~det & truth).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out.append({"dataset": name, "source": source, "n": n, "seed": seed, "method": method,
                    "accepted": len(accepted), "row_rules": used, "batch_rows": len(batch),
                    "error_rate": float(truth.mean()), "precision": prec, "recall": rec, "f1": f1,
                    "flag_rate": float(det.mean()),
                    "clean_flagged": fp / max(int((~truth).sum()), 1), "seconds": secs})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--perm", type=int, default=200)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--sources", nargs="*", default=["clean", "dirty"])
    p.add_argument("--datasets", nargs="*", default=DATASETS)
    p.add_argument("--sizes", nargs="*", type=int, default=SIZES)
    p.add_argument("--methods", nargs="*", default=METHODS)
    p.add_argument("--out", default=os.path.join(ROOT, "results", "real_error_runs.csv"))
    a = p.parse_args()
    jobs = [(d, n, s, src, a.perm, a.methods) for src in a.sources for d in a.datasets for n in a.sizes for s in range(a.seeds)]
    rows = []
    if os.path.exists(a.out):
        done = pd.read_csv(a.out)
        if set(a.methods) - set(done["method"]):  # adding methods: keep old rows, run only the new ones
            jobs = [(*j[:5], [m for m in a.methods if m not in set(done["method"])]) for j in jobs]
            rows = done.to_dict("records")
            keys = set()
        else:
            keys = set(map(tuple, done[["dataset", "n", "seed", "source"]].drop_duplicates().values.tolist()))
        rows = done.to_dict("records")
        jobs = [j for j in jobs if (j[0], j[1], j[2], j[3]) not in keys]
        print(f"resuming: {len(keys)} done, {len(jobs)} to go", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(run_one, jobs)):
            rows.extend(res)
            pd.DataFrame(rows).to_csv(a.out, index=False)
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(jobs)} jobs, {time.time() - t0:.0f}s", flush=True)
    print("wrote", a.out, len(rows), "rows in", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
