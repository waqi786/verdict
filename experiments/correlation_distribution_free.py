"""Distribution-free certificate for rank concordance (Kendall tau), compared with Fisher-z.

Claim: |tau| >= tau0 with tau0 = (2/pi) asin(0.7), the Kendall value of Pearson 0.7 under a
Gaussian copula. Kendall tau is invariant under strictly increasing marginal transforms, so
heavy-tailed marginals (lognormal, Cauchy) keep the same population tau.

Certificate (one side): pairs (2i, 2i+1), m = floor(n/2) independent pair kernels
k_i = sign(dx) * sign(dy) in {-1, 0, 1}. Hoeffding: P(mean - tau >= t) <= exp(-m t^2 / 2),
so L = mean - sqrt(2 log(1/alpha) / m) is a lower bound with error probability alpha.
Two-sided use: certify |tau| >= tau0 with alpha/2 per side.

Fisher-z (current code): asymptotic one-sided test on Pearson r, same claim |rho| >= 0.7.

Output: results/correlation_distribution_free.csv
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.verdict import fisher_z_strength_pvalue  # noqa: E402

RHO0 = 0.7
TAU0 = (2 / math.pi) * math.asin(RHO0)


def kendall_lower_bound(x, y, alpha_one_side):
    """Empirical-Bernstein lower bound (Maurer and Pontil 2009) for E[k], k in [-1, 1].

    For i.i.d. bounded kernels k_i, with sample variance V and m terms:
      P(mean - E[k] >= sqrt(2 V ln(2/d) / m) + 7 ln(2/d) / (3 (m - 1))) <= d.
    Pairs are disjoint, so the kernels are i.i.d. when the rows are i.i.d.
    """
    m = len(x) // 2
    if m < 3:
        return -1.0, float("nan")
    dx = np.sign(x[0:2 * m:2] - x[1:2 * m:2])
    dy = np.sign(y[0:2 * m:2] - y[1:2 * m:2])
    k = dx * dy
    mean = float(k.mean())
    V = float(k.var(ddof=1))
    d = alpha_one_side
    bound = math.sqrt(2 * V * math.log(2 / d) / m) + 7 * math.log(2 / d) / (3 * (m - 1))
    return mean - bound, mean


def gaussian_copula_pair(rng, n, rho, transform):
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)
    u = norm.cdf(z)
    if transform == "gauss":
        return z[:, 0], z[:, 1]
    if transform == "lognormal":
        return np.exp(z[:, 0]), np.exp(z[:, 1])
    if transform == "cauchy":
        from scipy.stats import cauchy
        return cauchy.ppf(u[:, 0]), cauchy.ppf(u[:, 1])
    raise ValueError(transform)


def run(reps, ns, transforms, alpha, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for transform in transforms:
        for n in ns:
            for rho in [RHO0, 0.9]:          # boundary (claim at limit) and a clearly strong truth (power)
                fz_cert = kd_cert = 0
                for _ in range(reps):
                    x, y = gaussian_copula_pair(rng, n, rho, transform)
                    r = np.corrcoef(x, y)[0, 1]
                    if fisher_z_strength_pvalue(abs(r), n, RHO0) <= alpha:
                        fz_cert += 1
                    lo, _ = kendall_lower_bound(x, y, alpha / 2)
                    lo_neg, _ = kendall_lower_bound(-x, y, alpha / 2)
                    if max(lo, lo_neg) > TAU0:
                        kd_cert += 1
                rows.append({"transform": transform, "n": n, "true_rho": rho,
                             "claim_true": rho >= RHO0,
                             "fisher_z_cert_rate": fz_cert / reps,
                             "kendall_cert_rate": kd_cert / reps,
                             "reps": reps, "alpha": alpha})
                print(rows[-1], flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--out", default=os.path.join(ROOT, "results", "correlation_distribution_free.csv"))
    a = p.parse_args()
    df = run(a.reps, [50, 100, 300], ["gauss", "lognormal", "cauchy"], a.alpha, a.seed)
    df.to_csv(a.out, index=False)
    print("wrote", a.out)
