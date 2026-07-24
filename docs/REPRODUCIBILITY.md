# Reproducibility Guide

This repository contains the code, public dataset metadata, result tables, and figures used to support the SmallDQ manuscript.

## Environment

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Recommended Python version: 3.10 or later.

## Basic Checks

Run unit tests:

```bash
pytest
```

Verify dataset availability and expected shapes:

```bash
python experiments/verify_real_data.py
```

## Main Experiments

The primary experiment runner is:

```bash
python experiments/experiment_runner.py
```

Additional scripts in `experiments/` reproduce robustness checks, baseline comparisons, statistical reference checks, and controlled benchmark results.

## statistical extension Experiments

The extended evaluation adds three extension runners:

```bash
python experiments/extension_experiments.py
python experiments/extension_validation.py
python experiments/real_data_extension_integration.py
```

These scripts generate the `extension_*` CSV and JSON files in `results/`, including the real-data extension audit and the high-precision SAPT/Power verification.

## Optional LLM Baseline

The LLM baseline is optional and reads credentials only from environment variables. Do not place keys in source files, notebooks, logs, or CSV outputs.

Expected environment variables:

```bash
OPENAI_API_KEY
ANTHROPIC_API_KEY
```

The baseline records cost, latency, and scoring outputs in CSV format.

## Result Tables

The `results/` directory contains manuscript-supporting CSV tables. These files are included so reviewers and future readers can inspect the numeric outputs without rerunning every experiment.

For the statistical extension mapping, see [STATISTICAL_EXTENSIONS.md](STATISTICAL_EXTENSIONS.md) and [RESULTS_PROVENANCE.md](RESULTS_PROVENANCE.md).

