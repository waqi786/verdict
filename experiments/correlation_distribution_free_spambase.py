"""Apply the empirical-Bernstein rank-concordance certificate to spambase.

For n in {100, 300}, three random samples: certify each numeric pair whose Kendall tau
lower bound (one-sided alpha/2 each sign) exceeds tau0 = (2/pi) asin(0.7); then check the
certified claim on up to 20,000 unseen rows. Output printed to stdout.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, ROOT)
from correlation_distribution_free import kendall_lower_bound, TAU0  # noqa: E402

df = pd.read_csv(os.path.join(ROOT, "experiments", "datasets", "pmlb_spambase.csv"))
num = df.select_dtypes(include=[np.number])
num = num.loc[:, num.nunique() > 5]
cols = list(num.columns)
print("numeric columns:", len(cols), "rows:", len(num))
rng = np.random.default_rng(7)
for n in [100, 300]:
    certified = invalid = 0
    for _ in range(3):
        idx = rng.permutation(len(num))
        s = num.iloc[idx[:n]].to_numpy(float)
        h = num.iloc[idx[n:n + 20000]].to_numpy(float)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                x, y = s[:, i], s[:, j]
                lo1, _ = kendall_lower_bound(x, y, 0.025)
                lo2, _ = kendall_lower_bound(-x, y, 0.025)
                if max(lo1, lo2) > TAU0:
                    certified += 1
                    if abs(kendalltau(h[:, i], h[:, j])[0]) < TAU0:
                        invalid += 1
    print(f"n={n}: certified {certified} pair-claims over 3 seeds, invalid on unseen rows: {invalid}")
