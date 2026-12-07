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
  <img alt="Tests" src="https://img.shields.io/badge/tests-24%20passed-2E7D32?style=flat-square">
  <img alt="Datasets" src="https://img.shields.io/badge/datasets-24%20public-2E7D32?style=flat-square">
  <img alt="Hold-out runs" src="https://img.shields.io/badge/hold--out%20runs-1%2C848%20per%20method-1F5FBF?style=flat-square">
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

Hold-out benchmark: rules are mined from n = 20 to 500 sampled rows of fourteen
public datasets and judged on up to 20,000 unseen rows (1,848 runs per method),
plus an injected-error test on 2,000 held-out rows per run.

| Method | Invalid accepted rules | False discovery proportion | Unseen rows flagged | Error-detection F1 (n >= 100) |
|---|---:|---:|---:|---:|
| Heuristic profiling (min-max, not-null, unique, type) | 3,223 | 4.4% | 11.5% | 0.691 |
| Deequ default suggestion rules (Python port) | 1,434 | 2.5% | 1.9% | 0.663 |
| VERDICT-IS (in-sample validation) | 2,578 | 4.1% | 4.6% | 0.675 |
| VERDICT (certified) | 590 | 1.1% | 1.9% | 0.704 |
| **VERDICT+D (with split-certified domains)** | **562** | **1.0%** | 2.1% | **0.733** |

* 77% fewer invalid rules than in-sample validation and 59% fewer than Deequ's
  rules (paired Wilcoxon p = 6.3e-119 and 1.8e-54).
* From n = 100 on: best error-detection F1 of all methods (all paired p < 1e-25)
  and as many valid rules as in-sample validation (44.7 vs 44.8 per run).
* VERDICT+D certified 4,097 domain rules with a split-sample test (Proposition 2 in
  the paper); none failed on unseen rows. From n = 100 it has the best detection F1
  (0.733) and the most valid rules per run (49.5 vs 44.8 in-sample).
* Honest limitation: below n = 75 VERDICT certifies too few rules to catch errors;
  Deequ's one-sided rules do better there.

### Real errors (Raha dirty/clean tables)

Six tables with natural errors (hospital, flights, beers, rayyan, movies, tax). Rules are
mined from n = 100-500 rows and detect erroneous rows in the rest (120 runs per method).

| Method | F1, rules mined from clean rows | Clean rows flagged | F1, rules mined from dirty rows |
|---|---:|---:|---:|
| Heuristic profiling | 0.541 | 7.1% | 0.073 |
| Deequ rules (port) | 0.493 | 1.2% | 0.016 |
| In-sample validation | 0.572 | 7.1% | 0.158 |
| VERDICT | 0.499 | 4.3% | 0.063 |
| VERDICT+D | 0.521 | 4.3% | 0.076 |
| **VERDICT-G (graded certificates)** | **0.719** | 12.1% | **0.332** |

Strict methods are close on natural errors. The graded mode, which returns each rule with
the coverage the sample certifies (99.9% of 25,407 graded claims held on unseen rows), is
the best detector (all paired p < 1e-8), at the price of more false alarms.

### Graded certificates for small samples (VERDICT-G)

Below n = 93 a 95% claim is often impossible. `graded_certify` returns each domain,
not-null, type, pattern and non-negativity rule with its certified coverage (split
certificate for domains, Clopper-Pearson bound for predicates; Proposition 4 in the paper);
uncertifiable ranges stay advisory (`graded_types=None` also grades them: VERDICT-G+R).
For n = 20-90: 0.07% of its claims failed (Deequ 3.1%, heuristic profiling 7.4%), detection
F1 0.599 (Deequ 0.606), 30% more valid rules than Deequ. Over all sizes it has the best
detection F1 of all methods (0.648 vs Deequ 0.632).

Naming in the result files: `VERDICT-GP` is the paper's VERDICT-G and `VERDICT-G` is the
paper's VERDICT-G+R. Two further presets were run as a sensitivity check and are kept for
transparency: `holdout_v2_graded_nonneg.csv` (adds non-negativity candidates; no change in
detection) and `holdout_v2_graded90_nonneg.csv` (minimum claimed coverage 0.90).

### Time-ordered rows (VERDICT-T), trade-off curve, scalability

* `certify_dependent` thins time-ordered rows by the estimated dependence length
  (Proposition 3.7 in the PVLDB version). In AR/MA simulations the i.i.d. certificate is
  wrong in up to 88.5% of samples, the thinned one in at most 2.75%. On hourly Beijing
  PM2.5 data, i.i.d. methods certify 12.6-17.8% invalid rules; VERDICT-T refuses when the
  window is too short (`experiments/dependence_validity.py`, `experiments/timeseries_benchmark.py`).
* `experiments/graded_threshold_sweep.py`: F1 vs false alarms for graded thresholds t.
  At t = 0.85 and n = 20-90, F1 0.613 vs Deequ 0.606 with fewer intact rows flagged.
* `experiments/scalability.py`: certification of 1M rows x 60 columns in 17.7 s (2 cores).
* `experiments/alpha_sensitivity.py`: FDP 0.45% / 0.74% / 0.90% / 1.67% at alpha = 0.01-0.20.

### Larger LLMs (free Kaggle GPU)

`experiments/llm_kit/` holds the exact 84 prompts (`prompts.jsonl`), a Kaggle script that
runs Qwen2.5 3B, 7B, 14B-AWQ and 32B-AWQ with vLLM (`kaggle_generate.py`, GPU T4 x2), and
`score_responses.py`, which scores the saved responses with the same protocol as the 1.5B run.
The saved 14B and 32B responses are in `results/llm_responses_14b.jsonl` and `results/llm_responses_32b.jsonl`; 14B and 32B were run with 4-bit AWQ weights on two T4 GPUs.

### Exact dependencies (VERDICT-X) and robustness to bad proposers

* `fd_split_candidates` proposes dependencies on half of the sample and tests them on the
  other half, so the row-agreement test is exact. Judged by the claim it certifies
  (held-out agreement >= 0.95), 0.4% of certified dependencies fail (1.1% without splitting).
* A synthetic proposer with 0-75% flawed proposals (overfit ranges, truncated domains, weak
  correlations, spurious dependencies): the invalid share of proposals grows from 8% to 72%,
  the invalid share of certified rules stays at 0.9-1.6% (`experiments/stress_proposer.py`).

### Free local LLM as proposer, VERDICT as certifier

Qwen2.5-1.5B-Instruct (4-bit GGUF, Apache-2.0) runs on two CPU cores through
`llama-cpp-python`, with no API key and greedy decoding. It proposes rules from a
profile of n = 50, 100 or 300 sampled rows of each of the 14 datasets, two seeds (84 runs).

| Method | Accepted rules | Invalid on unseen rows | FDP | Intact rows flagged (n >= 100) | Detection F1 (n >= 100) |
|---|---:|---:|---:|---:|---:|
| LLM, accept every proposal | 1,612 | 253 | 15.7% | 15.7% | 0.504 |
| **LLM + VERDICT** | 860 | **4** | **0.47%** | **1.7%** | 0.545 |
| VERDICT, templates only | 2,608 | 28 | 1.07% | 5.0% | 0.689 |
| Templates + LLM + VERDICT | 3,506 | 32 | 0.91% | 5.1% | 0.690 |

Larger Qwen2.5 models (same protocol, 28 cells with n = 100/300, seed 0; see `docs/LLM_MODELS.md`):

| Proposer | Invalid share, accept all | Invalid share, + VERDICT | Intact rows flagged, accept all / + VERDICT | F1, templates + LLM + VERDICT |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B | 18.5% | 0.5% | 15.8% / 1.8% | 0.688 |
| Qwen2.5-3B | 5.1% | 0.5% | 19.0% / 3.6% | 0.692 |
| Qwen2.5-7B | 2.8% | 1.0% | 15.0% / 5.4% | 0.711 |

VERDICT removed 249 of the 253 invalid LLM rules (paired Wilcoxon p = 5.5e-6),
including all 25 uniqueness and all 16 correlation guesses at n = 100. At this
model size the LLM adds no detection power over the templates.

On the twelve-dataset labelled benchmark the in-sample configuration
reaches F1 0.817; certification gives F1 0.818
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
python -m pytest                   # 24 passed, 1 skipped
```

Certify the rules of your own table:

```python
import pandas as pd
from src.profiler import profile_dataframe
from src.rule_generator import generate_rules
from src.verdict import certify_rules, domain_candidates

df = pd.read_csv("my_table.csv")
profile = profile_dataframe(df)
candidates = generate_rules(df, profile) + domain_candidates(df)  # VERDICT+D; add LLM rules here too
result = certify_rules(candidates, df, profile=profile, alpha=0.05)
for rule in result["accepted_rules"]:
    print(rule["rule_text"], rule["calibration_method"], round(rule["q_value"], 4),
          rule.get("certified_coverage"))
```

## Reproducing the paper

| Experiment | Command | Output |
|---|---|---|
| Hold-out benchmark, 14 datasets, 4 methods, injected errors (main result) | `python experiments/population_holdout_benchmark_v2.py` then `python experiments/analyze_holdout_v2.py` | `results/holdout_v2_runs.csv` |
| Original 8-dataset hold-out benchmark | `python experiments/population_holdout_benchmark.py --seeds 12 --sizes 20 30 50 60 75 90 100 150 200 300 500` | `results/holdout_runs.csv` |
| LLM proposes, VERDICT certifies, free local Qwen2.5-1.5B (no API key) | `pip install llama-cpp-python`, download `qwen2.5-1.5b-instruct-q4_k_m.gguf` (SHA-256 `6a1a2eb6...e9407e`), then `python experiments/llm_local_holdout.py --model <path> --sizes 50 100 300 --seeds 2` and `python experiments/analyze_llm_local.py` | `results/llm_local_runs.csv` |
| Qwen2.5-3B / 7B proposers | `python experiments/llm_local_holdout.py --model <gguf> --sizes 100 300 --seeds 1 --out results/llm_local_runs_7b.csv --dump results/llm_responses_7b.jsonl`, `python experiments/analyze_llm_scaling.py` | `results/llm_local_runs_3b.csv`, `results/llm_local_runs_7b.csv` |
| Qwen2.5-14B and 32B proposers (scored from saved Kaggle responses) | `python experiments/llm_kit/score_responses.py results/llm_responses_14b.jsonl results/llm_responses_32b.jsonl` (responses produced by `experiments/llm_kit/kaggle_generate.py`) | `results/llm_scaling_runs.csv` |
| Split certificate applied to LLM-copied domains | `python experiments/domain_split_llm.py results/llm_responses_7b.jsonl results/llm_responses_14b.jsonl results/llm_responses_32b.jsonl` | `results/domain_split_llm.csv` |
| Rule types proposed by the local LLM | `python experiments/llm_local_rule_types.py --model <path>` | `results/llm_local_rule_types.csv` |
| LLM proposes, VERDICT certifies with a paid API (optional) | `python experiments/llm_propose_then_certify.py --provider openai` | `results/llm_certify_runs.csv` |
| VERDICT+D on the hold-out benchmark | `python experiments/holdout_v2_verdict_domain.py` | `results/holdout_v2_verdict_domain.csv` |
| Real-error benchmark (Raha) | `bash experiments/datasets/raha/download.sh`, `python experiments/real_error_benchmark.py`, `python experiments/analyze_real_errors.py` | `results/real_error_runs.csv` |
| VERDICT-G+R (graded ranges) on the hold-out benchmark | `python experiments/holdout_v2_graded.py` | `results/holdout_v2_graded.csv`, `results/graded_calibration.csv` |
| VERDICT-G (graded, default) | `python experiments/holdout_v2_graded.py --no-graded-ranges --method "VERDICT-G" --out results/holdout_v2_graded_precise.csv --calib results/graded_calibration_precise.csv` | as named |
| VERDICT-X | `python experiments/holdout_v2_verdict_domain.py --variant exactfd`, `python experiments/fd_claim_check.py` | `results/holdout_v2_exactfd.csv`, `results/fd_claim_check.csv` |
| Stress test with flawed proposers | `python experiments/stress_proposer.py` | `results/stress_proposer_runs.csv` |
| Monte Carlo check of split domain certification | `python experiments/domain_split_validity.py` | `results/domain_split_validity.csv` |
| Labelled benchmark, in-sample vs certified | `python experiments/labelled_benchmark_certified.py` | `results/labelled_benchmark_certified.csv` |
| Labelled-benchmark experiments (in-sample pipeline) | `python experiments/experiment_runner.py` | `results/*.csv` |
| Statistical extensions (SAPT, SES, planner, grouped FDR) | `python experiments/real_data_extension_integration.py` | `results/real_extension*` |
| All manuscript figures (PDF + 900 dpi PNG) | `python paper_figures/make_figures.py figures/` and `python paper_figures/architecture.py figures/` | `figures/` |

The 14-dataset hold-out benchmark takes about two hours on two CPU cores; almost all of it is the in-sample baseline's permutation tests (VERDICT alone needs minutes).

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
tests/                       # 24 regression tests
```

## Code availability

This repository is private during peer review and will be made public when
the paper is published. Until then, code and data are available from the
author on reasonable request.

## Citation

```text
Waqar Ali. VERDICT: Certifying Data-Quality Rules Mined from Small Tables.
Manuscript, 2026. Extended version: paper/VERDICT_Extended_Version.pdf
```

## License

Code: MIT. Datasets remain under their original public licenses.
