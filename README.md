<p align="center">
  <img src="assets/smalldq_banner.svg" alt="SmallDQ banner" width="100%">
</p>

# SmallDQ

SmallDQ is a Python framework for statistically grounded data-quality rule
generation on small tabular datasets. It profiles a dataset, proposes candidate
validation rules, tests whether each rule is supported by enough evidence, and
exports accepted rules with reproducible metadata.

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-17%20passed-2E7D32?style=flat-square">
  <img alt="Experiments" src="https://img.shields.io/badge/experiments-18%20datasets-2E7D32?style=flat-square">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-0A1220?style=flat-square">
  <img alt="Reproducibility" src="https://img.shields.io/badge/reproducibility-code%20%2B%20results%20%2B%20provenance-FF8A3D?style=flat-square">
</p>

## Why SmallDQ

Rule suggestions are often useful, but small datasets make them risky. A rule
can look correct simply because there are too few rows to expose violations.
SmallDQ treats rule generation as a statistical decision problem: candidate
rules are generated, tested, corrected for multiple comparisons, discounted for
imputation, and then accepted or rejected with explicit evidence metadata.

The central contribution is not only a rule-generation tool. The manuscript
proves a necessary permutation-budget condition for feasible FDR-corrected
testing, introduces the bounded SmallDQ Evidence Score (SES), and integrates a
Sequential Adaptive Permutation Test (SAPT) that matched fixed-budget decisions
on 228 real cross-column candidates. These guarantees are embedded directly in
a CPU-only engineering pipeline, so the statistical framework is evaluated as a
working data-quality system rather than as an isolated mathematical result.

The evaluation uses eighteen verified public datasets, controlled
known-ground-truth experiments, repeated-seed robustness checks, missingness and
noisy-dependency stress tests, a scoped language-model baseline, and pilot human
annotation. Cross-column discovery is reported as exploratory, and the
limitations are kept explicit.

## Core Features

- Column profiling for small tabular datasets
- Single-column and cross-column candidate rule generation
- Exact and permutation-based rule validation
- Benjamini-Hochberg false-discovery-rate correction
- Imputation-aware confidence discount
- Adaptive permutation and evidence-score support files
- JSON rule specifications and executable validation scripts
- Reproducible experiments, provenance files, and result tables
- Baseline comparisons with heuristic rules, dependency discovery, Great Expectations, and a scoped language-model rule baseline

## Statistical Extensions

| Extension | Purpose | Main output |
|---|---|---|
| Adaptive permutation budget | Proves and audits the minimum feasible permutation budget | `results/extension_validation_extension1_real_dataset_apb.csv` |
| SmallDQ Evidence Score | Provides bounded evidence scores for accepted rules | `results/extension_validation_extension2_ses_cross_validation.csv` |
| Sequential adaptive permutation testing | Stops early when the decision is already stable | `results/extension_validation_extension3_sapt_decision_audit.csv` |
| Inverse-power recommendation | Estimates sample size needed for stronger power | `results/extension_validation_extension4_inverse_power_validation.csv` |
| Grouped FDR | Applies correction within column-sharing rule families | `results/extension_validation_extension5_grouped_fdr_benchmark.csv` |

Additional notes are available in:

- [docs/STATISTICAL_EXTENSIONS.md](docs/STATISTICAL_EXTENSIONS.md)
- [docs/RESULTS_PROVENANCE.md](docs/RESULTS_PROVENANCE.md)
- [docs/EXTENSION_NOTES.md](docs/EXTENSION_NOTES.md)

## Repository Structure

```text
SmallDQ/
|-- assets/                      # Repository banner and visual assets
|-- src/                         # Core and statistical extension implementation
|-- experiments/                 # Experiment runners and baseline scripts
|   |-- baselines/               # Heuristic, TANE-style, and CORDS-style baselines
|   |-- datasets/                # Small public datasets included in the repo
|   `-- ground_truth/            # Rule files used for scoring
|-- results/                     # CSV and JSON result files
|-- figures/                     # Manuscript figures and graphical abstract
|-- tests/                       # Regression tests
|-- docs/                        # Dataset, result, and reproducibility notes
|-- paper/                       # Manuscript archive
|-- dataset_audit.json           # Dataset verification summary
`-- dataset_provenance.json      # Dataset source metadata
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

Run the main experiment pipeline:

```bash
python experiments/experiment_runner.py
```

Run the statistical extension experiments:

```bash
python experiments/extension_experiments.py
python experiments/extension_validation.py
python experiments/real_data_extension_integration.py
```

Run the statistical extension summary check:

```bash
python experiments/extension_audit.py
```

Run tests:

```bash
python -m pytest
```

Expected local check:

```text
17 passed
```

## Results

Result files are stored in [results/](results/). The main statistical extension
summaries are:

- `results/extension_validation_validation_summary.json`
- `results/real_data_extension_summary.json`
- `results/real_precision_check.json`
- `results/extension_summary.csv`

The main architecture figure is shown below.

<p align="center">
  <img src="figures/figure1_system_architecture.png" alt="SmallDQ system architecture" width="92%">
</p>

## Reproducibility

The repository includes code, tests, result tables, figures, dataset audit
metadata, and provenance notes. A detailed reproduction guide is available in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

Useful references:

- [docs/DATASETS.md](docs/DATASETS.md)
- [docs/RESULTS.md](docs/RESULTS.md)
- [docs/RESULTS_PROVENANCE.md](docs/RESULTS_PROVENANCE.md)
- [docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md)

## Manuscript

The EAAI-targeted manuscript archive is stored in [paper/](paper/):

- `paper/SmallDQ_Final_Manuscript.pdf`
- `paper/SmallDQ_Manuscript.tex`
- `paper/Highlights.txt`
- `figures/graphical_abstract_smalldq.png`

## Citation

If you use this repository before formal publication, cite it as:

```text
Waqar Ali. SmallDQ: Statistically Grounded Data Quality Rule Generation for Small Tabular Datasets. Submitted manuscript, 2026.
```

After publication, this section should be updated with the final journal
citation and DOI.

## License

Code is released under the MIT License. Dataset files remain subject to their
original public source licenses and terms.
