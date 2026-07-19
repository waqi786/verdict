# SmallDQ

SmallDQ is a lightweight Python framework for statistically validated data-quality rule generation on small tabular datasets. It profiles a dataset, proposes candidate validation rules, tests whether the evidence is strong enough for each rule, and reports accepted rules with reproducible metadata.

> Status: submitted manuscript support repository. Keep private until the paper policy and review timeline allow public release.

## Why SmallDQ?

Many data-quality tools can suggest constraints such as ranges, non-null checks, uniqueness rules, or simple dependency rules. SmallDQ focuses on a narrower question: when a dataset is small, is there enough statistical evidence to trust a suggested rule?

SmallDQ treats rule suggestion as a multiple-hypothesis testing problem. Candidate rules are checked using exact and permutation-based tests, Benjamini-Hochberg false-discovery-rate correction, and an imputation-aware confidence discount for missingness.

## Repository Contents

```text
SmallDQ/
├── src/                         # Core SmallDQ implementation
├── experiments/                 # Experiment runners and baseline comparisons
│   ├── baselines/               # Heuristic, TANE-style, CORDS-style baselines
│   ├── datasets/                # Verified public datasets small enough for GitHub
│   └── ground_truth/            # Rule files used for scoring
├── results/                     # CSV result tables used in the manuscript
├── figures/                     # Final figures used by the manuscript
├── tests/                       # Focused unit tests
├── docs/                        # Reproducibility and dataset notes
├── paper/                       # Submitted manuscript files for private archive
├── dataset_audit.json           # Dataset verification summary
└── dataset_provenance.json      # Dataset source metadata
```

## Main Features

- Statistical rule validation for small tabular datasets
- Exact and permutation-based testing
- Benjamini-Hochberg false-discovery-rate correction
- Imputation-aware confidence discount
- JSON rule output, executable validation scripts, and HTML reports
- Reproducible experiments on verified public datasets
- Baselines for heuristic rules, dependency discovery, Great Expectations, and scoped LLM rule generation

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

The result tables in `results/` correspond to the submitted manuscript experiments. To regenerate results, install the dependencies and run the scripts in `experiments/`. Some optional baselines may require additional packages or API credentials supplied through environment variables.

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for a more detailed guide.

## Figures

Final manuscript figures are stored in `figures/`.

![SmallDQ system architecture](figures/figure1_system_architecture.png)

## Citation

If you use this repository before formal publication, cite the repository as:

```text
Waqar Ali. SmallDQ: Statistical Data Quality Rule Generation for Small Datasets. Submitted manuscript, 2026.
```

After publication, update this section with the final DOI and journal citation.

## License

Code is released under the MIT License. Dataset files remain subject to their original public source licenses and terms.

