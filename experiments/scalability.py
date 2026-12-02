"""Runtime of VERDICT+D as a function of rows and columns (synthetic mixed-type tables).

Columns cycle through numeric (normal, uniform, exponential), integer-coded categorical,
string categorical and a column that depends on another (for dependency candidates).
Reported: seconds for profiling + candidate proposal and for certification, median of 3 runs.
Output: results/scalability.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.profiler import profile_dataframe  # noqa: E402
from src.rule_generator import generate_rules  # noqa: E402
from src.verdict import certify_rules, domain_candidates  # noqa: E402


def table(n, d, rng):
    cols = {}
    for j in range(d):
        k = j % 6
        if k == 0:
            cols[f"c{j}"] = rng.normal(size=n)
        elif k == 1:
            cols[f"c{j}"] = rng.uniform(0, 100, size=n)
        elif k == 2:
            cols[f"c{j}"] = rng.exponential(size=n)
        elif k == 3:
            cols[f"c{j}"] = rng.integers(0, 8, size=n)
        elif k == 4:
            cols[f"c{j}"] = rng.choice(["a", "b", "c", "d", "e"], size=n)
        else:
            cols[f"c{j}"] = cols[f"c{j - 2}"] * 10 + 1 if j >= 2 else rng.normal(size=n)
    return pd.DataFrame(cols)


def main():
    rng = np.random.default_rng(0)
    rows = []
    for d in (10, 30, 60):
        for n in (1_000, 10_000, 100_000, 1_000_000):
            t_prop, t_cert = [], []
            for _ in range(3):
                df = table(n, d, rng)
                t0 = time.time()
                prof = profile_dataframe(df)
                cands = generate_rules(df, prof) + domain_candidates(df)
                t1 = time.time()
                acc = certify_rules(cands, df, prof, n_permutations=200)["accepted_rules"]
                t2 = time.time()
                t_prop.append(t1 - t0)
                t_cert.append(t2 - t1)
            rows.append({"rows": n, "columns": d, "candidates": len(cands), "accepted": len(acc),
                         "propose_s": float(np.median(t_prop)), "certify_s": float(np.median(t_cert))})
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "scalability.csv"), index=False)


if __name__ == "__main__":
    main()
