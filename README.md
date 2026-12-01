<p align="center">
  <img src="assets/verdict_banner.svg" alt="VERDICT banner" width="100%">
</p>

# VERDICT

**V**alidated **E**vidence-bounded **R**ule **D**iscovery **I**n **C**ompact **T**ables

VERDICT (developed under the working name SmallDQ) proposes data-quality rules
for small tabular datasets and **certifies** each one with a statistical test
that matches what the rule claims. Every accepted rule ships with its sample
size, the test used, its q-value and, for range rules, a distribution-free
certified coverage of future rows.

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-23%20passed-2E7D32?style=flat-square">
  <img alt="Datasets" src="https://img.shields.io/badge/datasets-18%20public-2E7D32?style=flat-square">
  <img alt="Hold-out runs" src="https://img.shields.io/badge/hold--out%20runs-1%2C056%20per%20method-1F5FBF?style=flat-square">
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-CPU%20only-FF8A3D?style=flat-square">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-0A1220?style=flat-square">
</p>

## Why VERDICT

Profilers and LLMs suggest validation rules from whatever rows they see. On a
small table a rule can hold on every observed row simply because the rows that
would break it have not arrived yet. Testing such a rule on the same rows that
produced it does not help: a min-max range rule passes the exact in-sample test
from 59 rows, yet at that size it covers less than 95% of future rows with
probability **0.199**, four times the nominal 5%.

VERDICT fixes this with **claim-matched certification**:

| Rule type | Test used by VERDICT | What it guarantees |
|---|---|---|
| Range `[min, max]` | Wilks order-statistic tolerance test | P(coverage < 95%) <= alpha, distribution-free, also for discrete data |
| Not-null, type, pattern | Exact one-sided binomial test | Satisfaction rate above pi0 |
| Correlation `abs(r) >= 0.7` | One-sided Fisher-z test of the claimed strength | Strength, not mere association |
| Functional dependency | Exact binomial test of row agreement in repeated groups | Singleton groups count for nothing; exact for a fixed pair |
| Order, sum, conditional | Permutation test (+ sequential early stopping) | Dependence beyond chance |
| Uniqueness | Certified only for identifier columns | Avoids certifying keys from samples |

All p-values are corrected together with Benjamini-Hochberg. Rules that cannot
yet be certified are returned as **advisory** with their certified coverage
(for example, 50 rows certify that the observed range covers at least 90.9% of
future rows with 95% confidence).

## Key results

Hold-out benchmark: rules are mined from n = 20 to 500 sampled rows of eight
public datasets and judged on up to 20,000 unseen rows (1,056 runs per method).

| Method | Invalid accepted rules | False discovery proportion | Unseen rows flagged as errors |
|---|---:|---:|---:|
| Heuristic profiling (min-max, not-null, unique, type) | 2,081 | 4.7% | 12.0% |
| In-sample validation (original SmallDQ) | 1,721 | 4.5% | 4.6% |
| **VERDICT (certified)** | **509** | **1.5%** | **1.9%** |

* 70% fewer invalid rules than in-sample validation (paired Wilcoxon p = 6.9e-65).
* Invalid correlation rules: 9.4% -> 1.7% (claim-matched Fisher-z test).
* Functional dependencies: more valid ones certified (2,207 vs 1,281) and fewer
  invalid ones (395 vs 659) with the row-agreement test.
* For 59 <= n <= 92, in-sample validation flags 9.3% of unseen rows; VERDICT 0.04%.
* From n = 100 on, VERDICT finds more valid rules than in-sample validation
  (49.7 vs 48.7 per run) and runs about 35 times faster (no permutations).

On the twelve-dataset labelled benchmark the in-sample configuration
reproduces the original SmallDQ numbers (F1 0.817); certification gives F1 0.818
(on full-size tables both modes take nearly the same decisions).

## Theory in one place

* **Proposition 1 (in-sample illusion).** For a min-max range rule from n
  continuous values, P(coverage < pi0) = n pi0^(n-1) - (n-1) pi0^n.
* **Theorem 1 (tolerance certification).** The same bound holds for any
  distribution, so certifying only when it is <= alpha controls false
  certification. Minimum certifiable size at 95/95: n = 93.
* **Proposition 2 (row-agreement test).** For a fixed dependency A -> B and
  exchangeable rows, the binomial test of agreement within repeated A-groups is valid.
* **Theorem 2 (permutation budget under BH).** If BH makes a
  permutation-tested discovery and s p-values are <= alpha, then
  B >= m/(s alpha) - 1. The earlier bound B >= m/alpha - 1 is the s = 1 case.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                   # 23 passed, 1 skipped
```

Certify the rules of your own table:

```python
import pandas as pd
from src.profiler import profile_dataframe
from src.rule_generator import generate_rules
from src.verdict import certify_rules

df = pd.read_csv("my_table.csv")
profile = profile_dataframe(df)
candidates = generate_rules(df, profile)          # or add LLM-proposed rules here
result = certify_rules(candidates, df, profile=profile, alpha=0.05)
for rule in result["accepted_rules"]:
    print(rule["rule_text"], rule["calibration_method"], round(rule["q_value"], 4),
          rule.get("certified_coverage"))
```

## Reproducing the paper

| Experiment | Command | Output |
|---|---|---|
| Hold-out benchmark (main result) | `python experiments/population_holdout_benchmark.py --seeds 12 --sizes 20 30 50 60 75 90 100 150 200 300 500` | `results/holdout_runs.csv` |
| Labelled benchmark, in-sample vs certified | `python experiments/labelled_benchmark_certified.py` | `results/labelled_benchmark_certified.csv` |
| Original SmallDQ experiments | `python experiments/experiment_runner.py` | `results/*.csv` |
| Statistical extensions (SAPT, SES, planner, grouped FDR) | `python experiments/real_data_extension_integration.py` | `results/real_extension*` |
| All manuscript figures (PDF + 900 dpi PNG) | `python paper_figures/make_figures.py figures/` and `python paper_figures/architecture.py figures/` | `figures/` |

The full hold-out benchmark takes about 90 minutes on two CPU cores (VERDICT alone: about 4 minutes).

## Repository structure

```text
src/
  verdict.py                 # claim-matched certification (Wilks, Fisher-z, budget bound)
  statistical_validator.py   # exact, permutation and BH machinery (in-sample mode)
  statistical_extensions.py  # SAPT, SES, sample-size planner, grouped FDR
  profiler.py, rule_generator.py, imputation_discount.py, output_formatter.py
experiments/
  population_holdout_benchmark.py   # objective hold-out benchmark
  labelled_benchmark_certified.py   # labelled benchmark, both modes
  baselines/                        # heuristic, TANE-style, CORDS-style
  datasets/, ground_truth/
paper_figures/               # figure and architecture-diagram scripts
results/                     # every number reported in the paper
figures/                     # manuscript figures
tests/                       # 23 regression tests
```

## Code availability

This repository is private during peer review and will be made public when
the paper is published. Until then, code and data are available from the
author on reasonable request.

## Citation

```text
Waqar Ali. VERDICT: Distribution-Free Certification of Data-Quality Rules
Mined from Small Tabular Samples. Manuscript under review, 2026.
```

## License

Code: MIT. Datasets remain under their original public licenses.
