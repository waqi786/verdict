"""Sensitivity of VERDICT+D to the level alpha on the hold-out benchmark (subset of runs).
Output: results/alpha_sensitivity.csv"""
import os, sys, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")
import experiments.population_holdout_benchmark_v2 as v2  # noqa: E402
from src.verdict import certify_rules, domain_candidates  # noqa: E402

ALPHAS = [0.01, 0.05, 0.10, 0.20]


def job(args):
    name, n, seed = args
    full = v2.load(name)
    idx = np.random.default_rng(10_000 * seed + n).permutation(len(full))
    sample = full.iloc[idx[:n]].reset_index(drop=True)
    hold = full.iloc[idx[n:n + v2.HOLDOUT_CAP]].reset_index(drop=True)
    prof = v2.profile_dataframe(sample)
    cands = v2.generate_rules(sample, prof) + domain_candidates(sample)
    out = []
    for a in ALPHAS:
        acc = certify_rules(cands, sample, prof, alpha=a)["accepted_rules"]
        val = [bool(v2.valid_on(r, hold)) if True else False for r in acc]
        out.append({"dataset": name, "n": n, "seed": seed, "alpha": a, "accepted": len(acc), "invalid": len(val) - sum(val)})
    return out


if __name__ == "__main__":
    jobs = [(d, n, s) for d in v2.DATASETS for n in (50, 100, 200, 500) for s in range(6)]
    rows = []
    with Pool(2) as p:
        for r in p.imap_unordered(job, jobs):
            rows.extend(r)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(ROOT, "results", "alpha_sensitivity.csv"), index=False)
    g = d.groupby("alpha").agg(acc=("accepted", "sum"), inv=("invalid", "sum"))
    g["fdp_%"] = 100 * g.inv / g.acc
    g["valid_per_run"] = (g.acc - g.inv) / (len(d) / len(ALPHAS))
    print(g.round(3))
