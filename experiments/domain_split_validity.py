"""Monte Carlo check of Proposition 3 (split-sample certification of observed domains).

For categorical distributions with many rare values (geometric and Zipf tails), we draw n
rows, build the deployed domain D (all observed values), run the split test, and compute
the true coverage P(X in D) exactly. A certificate is false when D is certified although
its true coverage is below 0.95; the proposition bounds that rate by alpha = 0.05.
We compare with the naive in-sample binomial test, which treats D as fixed.
Output: results/domain_split_validity.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.verdict import split_domain_pvalue  # noqa: E402

PI0, ALPHA, REPS = 0.95, 0.05, 2000


def dists():
    K = 2000
    k = np.arange(1, K + 1)
    out = {}
    for K_u in (5, 20, 50):
        out[f"uniform K={K_u}"] = np.r_[np.full(K_u, 1.0 / K_u), np.zeros(K - K_u)]
    for q in (0.80, 0.90, 0.95):
        p = (1 - q) * q ** (k - 1)
        out[f"geometric q={q}"] = p / p.sum()
    for s in (1.5, 2.0, 2.5):
        p = 1.0 / k ** s
        out[f"zipf s={s}"] = p / p.sum()
    return out


def main():
    rng = np.random.default_rng(2026)
    rows = []
    for name, p in dists().items():
        for n in (60, 100, 150, 200, 300, 500):
            false_split = false_naive = cert_split = cert_naive = below = 0
            for _ in range(REPS):
                x = rng.choice(len(p), size=n, p=p)
                cov = p[np.unique(x)].sum()
                pv = split_domain_pvalue(pd.Series(x), null_rate=PI0, seed=int(rng.integers(1 << 30)))[0]
                naive = float(binom.sf(n - 1, n, PI0))  # all n sample rows lie in D by construction
                below += cov < PI0
                cert_split += pv < ALPHA
                cert_naive += naive < ALPHA
                false_split += (pv < ALPHA) and cov < PI0
                false_naive += (naive < ALPHA) and cov < PI0
            rows.append({"distribution": name, "n": n, "share_D_below_95": below / REPS,
                         "split_certified": cert_split / REPS, "split_false_certificates": false_split / REPS,
                         "naive_certified": cert_naive / REPS, "naive_false_certificates": false_naive / REPS})
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "results", "domain_split_validity.csv"), index=False)
    print("max split false-certificate rate:", out["split_false_certificates"].max())
    print("max naive false-certificate rate:", out["naive_false_certificates"].max())


if __name__ == "__main__":
    main()
