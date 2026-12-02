# Statistical Extension Notes

This repository includes the extended evaluation of VERDICT. The revision keeps
the original VERDICT pipeline intact and adds five traceable extensions focused
on small-sample evidence, permutation feasibility, adaptive testing, and
reproducibility.

## Extensions

1. **Adaptive Permutation Budget (APB)**
   - Proves a necessary lower bound on the permutation budget needed for
     FDR-aware cross-column testing.
   - Real-data audit: 18 datasets, maximum required budget `Bmin = 4459`.

2. **VERDICT Evidence Score (SES)**
   - Combines q-value, sample size, and missingness into a conservative
     evidence score.
   - Controlled real-data calibration: 10 folds, SES AUC `0.9929`,
     raw-confidence AUC `0.9964`.
   - Real accepted-rule scoring: 1166 accepted rules.

3. **Sequential Adaptive Permutation Test (SAPT)**
   - Stops permutation testing early when confidence intervals clearly support
     accept/reject decisions.
   - Real-data audit: 228 cross-column candidates, exact mismatch `0/228`,
     mean saving `0.2395`.

4. **Inverse-Power Sample-Size Recommendation**
   - Estimates the minimum sample size needed to reach target power for
     single-column rules.
   - Real-data audit: 1017 single-column rules, 997 with enough rows for both
     80% and 90% power.
   - Corrected Monte Carlo audit: 40 cases, max error `0.0054`, mean error
     `0.0005`.

5. **Grouped FDR**
   - Applies rule grouping by shared columns before FDR correction.
   - Real-data result: mean F1 changes from `0.8625` to `0.8632`.

## Reproduction Commands

Run from the repository root:

```bash
python experiments/extension_experiments.py
python experiments/extension_validation.py
python experiments/real_data_extension_integration.py
```

The main output files are stored under `results/` and begin with `extension_`.

## Precision Check

The file `results/real_precision_check.json` records the raw high-precision
audit for the two values most likely to look suspicious in review:

- SAPT mismatch is exactly `0/228`, not a four-decimal rounding artifact.
- Power Monte Carlo error is nonzero after prioritizing non-perfect real cases:
  max `0.0054386147152305`, mean `0.000458952871779435`.

## Manuscript Files

- `paper/pvldb/VERDICT_PVLDB.tex` (PVLDB submission) and `paper/VERDICT_Extended_Version.tex` (extended version)
- `paper/archive_smalldq/` (earlier VERDICT manuscript, kept for reference)

The manuscript uses Elsevier `elsarticle` formatting and is prepared for
Information Systems (Elsevier).

## Correction note

The earlier VERDICT manuscript stated the bound `B >= m/alpha - 1` as necessary
for any Benjamini-Hochberg discovery. Because BH is a step-up procedure this is
only true when a single p-value can be small. The corrected statement, proved in
the VERDICT manuscript (Theorem 2), is `B >= m/(s alpha) - 1`, where `s` is the
number of p-values at or below `alpha`. In the real-data audit, BH certified 167
of 228 permutation-tested candidates at `B = 200`; 27 passed the stricter
per-test threshold `alpha/m`.
