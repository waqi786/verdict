<p align="center">
  <img src="assets/smalldq_banner.svg" alt="SmallDQ banner" width="100%">
</p>

# SmallDQ

SmallDQ is a lightweight Python framework for statistically validated data-quality rule generation on small tabular datasets. It profiles a dataset, proposes candidate validation rules, tests whether the evidence is strong enough for each rule, and reports accepted rules with reproducible metadata.

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-16%20passed%20%7C%201%20documented%20skip-2E7D32?style=flat-square">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-0A1220?style=flat-square">
  <img alt="Reproducibility" src="https://img.shields.io/badge/reproducibility-code%20%2B%20results%20%2B%20provenance-FF8A3D?style=flat-square">
</p>

## Overview:

Many data-quality tools can suggest constraints such as ranges, non-null checks, uniqueness rules, or simple dependency rules. SmallDQ focuses on a narrower question: when a dataset is small, is there enough statistical evidence to trust a suggested rule?

SmallDQ treats rule suggestion as a multiple-hypothesis testing problem. Candidate rules are checked using exact and permutation-based tests, Benjamini-Hochberg false-discovery-rate correction, and an imputation-aware confidence discount for missingness.

## Highlights

- Statistical rule validation for small tabular datasets
- Exact and permutation-based testing
- Benjamini-Hochberg false-discovery-rate correction
- Imputation-aware confidence discount
- ESWA extensions for permutation budgeting, evidence scoring, and power analysis
- JSON rule output, executable validation scripts, and HTML reports
- Reproducible experiments on verified public datasets
- Baselines for heuristic rules, dependency discovery, Great Expectations, and scoped LLM rule generation

## Repository Structure

```text
SmallDQ/
|-- assets/                      # README banner and repository visuals
|-- src/                         # Core SmallDQ implementation
|-- experiments/                 # Experiment runners and baseline comparisons
|   |-- baselines/               # Heuristic, TANE-style, CORDS-style baselines
|   |-- datasets/                # Verified public datasets small enough for GitHub
|   `-- ground_truth/            # Rule files used for scoring
|-- results/                     # CSV result tables used in the manuscript
|-- figures/                     # Final manuscript figures
|-- tests/                       # Focused unit tests
|-- docs/                        # Reproducibility and dataset notes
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

On macOS/Linux, use:

```bash
source .venv/bin/activate
```

## Quick Start

Run the core experiment pipeline:

```bash
python experiments/experiment_runner.py
```

Run the tests:

```bash
pytest
```

Run dataset verification:

```bash
python experiments/verify_real_data.py
```

## Datasets

The repository includes verified public datasets that are small enough for normal GitHub storage. The Forest CoverType dataset is intentionally not committed as a raw CSV because the file exceeds GitHub's standard single-file size limit. It is available through `sklearn.datasets.fetch_covtype`, and its provenance is documented in `dataset_provenance.json`.

See [docs/DATASETS.md](docs/DATASETS.md) for details.

## Reproducibility

The result tables in `results/` correspond to the manuscript experiments. To regenerate results, install the dependencies and run the scripts in `experiments/`. Some optional baselines may require additional packages or API credentials supplied through environment variables.

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for a detailed guide.

## ESWA Extension Package

The ESWA revision adds five traceable extensions: adaptive permutation budgets, the SmallDQ Evidence Score, sequential adaptive permutation testing, inverse-power sample-size recommendation, and grouped FDR for column-sharing rules. The corresponding scripts are:

```bash
python experiments/eswa_extension_experiments.py
python experiments/eswa_end_to_end_validation.py
python experiments/real_data_extension_integration.py
```

See [docs/ESWA_EXTENSIONS.md](docs/ESWA_EXTENSIONS.md) and [docs/ESWA_RESULTS_PROVENANCE.md](docs/ESWA_RESULTS_PROVENANCE.md) for the exact script-to-result mapping.

## Results and Figures

Result CSVs are stored in [results/](results/), and the main manuscript figures are stored in [figures/](figures/).

<p align="center">
  <img src="figures/figure1_system_architecture.png" alt="SmallDQ system architecture" width="90%">
</p>

## Citation

If you use this repository before formal publication, cite the repository as:

```text
Waqar Ali. SmallDQ-ESWA: Statistically Grounded Data Quality Rule Generation for Small Tabular Datasets. Submitted manuscript, 2026.
```

After publication, update this section with the final DOI and journal citation.

## License

Code is released under the MIT License. Dataset files remain subject to their original public source licenses and terms.

