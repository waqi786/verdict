"""Monte Carlo check of certification under serial dependence (Proposition 5).

Rows are consecutive values of a stationary series: AR(1) with phi in {0, 0.5, 0.8, 0.9, 0.95}
and an MA(5) (5-dependent) series. The candidate is the min-max range of the n rows; its true
coverage of the stationary marginal is computed exactly. We compare the i.i.d. order-statistic
certificate on all n rows (VERDICT) with certification on rows thinned by the estimated
dependence length (VERDICT-T). A false certificate is one issued although coverage < 0.95.
Output: results/dependence_validity.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.verdict import dependence_block_length, wilks_tolerance_pvalue  # noqa: E402

REPS, PI0, ALPHA = 2000, 0.95, 0.05


def series(kind, n, rng):
    burn = 500
    e = rng.normal(size=n + burn)
    if kind.startswith("AR"):
        phi = float(kind.split("=")[1])
        x = np.empty(n + burn)
        x[0] = e[0]
        for t in range(1, n + burn):
            x[t] = phi * x[t - 1] + e[t]
        sd = 1 / np.sqrt(1 - phi ** 2)
    else:  # MA(5): x_t = e_t + ... + e_{t-5}
        x = np.convolve(e, np.ones(6), mode="full")[:n + burn]
        sd = np.sqrt(6.0)
    return x[burn:], sd


def main():
    rng = np.random.default_rng(7)
    rows = []
    for kind in ["AR phi=0", "AR phi=0.5", "AR phi=0.8", "AR phi=0.9", "AR phi=0.95", "MA(5)"]:
        for n in (100, 200, 500, 1000):
            f_naive = f_thin = c_naive = c_thin = below = 0
            bs = []
            for _ in range(REPS):
                x, sd = series(kind, n, rng)
                cov = norm.cdf(x.max() / sd) - norm.cdf(x.min() / sd)
                below += cov < PI0
                naive = wilks_tolerance_pvalue(n, PI0) < ALPHA
                b, capped = dependence_block_length(pd.DataFrame({"x": x}))
                bs.append(b)
                thin = (not capped) and wilks_tolerance_pvalue(len(x[::b]), PI0) < ALPHA
                c_naive += naive
                c_thin += thin
                f_naive += naive and cov < PI0
                f_thin += thin and cov < PI0
            rows.append({"process": kind, "n": n, "share_below_95": below / REPS, "median_block": float(np.median(bs)),
                         "naive_certified": c_naive / REPS, "naive_false": f_naive / REPS,
                         "thinned_certified": c_thin / REPS, "thinned_false": f_thin / REPS})
            print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(ROOT, "results", "dependence_validity.csv"), index=False)
    print("max naive false:", d.naive_false.max(), " max thinned false:", d.thinned_false.max())


if __name__ == "__main__":
    main()
