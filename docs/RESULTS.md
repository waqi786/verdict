# Result Files

The `results/` directory contains CSV outputs used to support the SmallDQ manuscript.

Important files include:

- `precision_recall.csv`: dataset-level method comparison
- `ablation.csv`: ablation study
- `rejection_rate_calibration.csv`: false-positive calibration by sample size
- `imputation_missingness.csv`: missingness stress test
- `synthetic_fd_sweep.csv`: controlled dependency experiment
- `llm_baseline.csv`: scoped LLM baseline results
- `latency_cost.csv`: runtime and API-cost comparison
- `repeated_seed_robustness_summary.csv`: repeated-seed robustness summary
- `extension_validation_validation_summary.json`: five-extension extension summary
- `real_data_extension_summary.json`: real-data SES/SAPT/Power integration summary
- `real_precision_check.json`: high-precision SAPT and Power audit
- `real_extension*_*.csv`: real-data extension outputs for SES, SAPT, and power analysis

These CSVs are intended to make the reported results easy to inspect and regenerate.

For a concise description of the statistical additions, see [STATISTICAL_EXTENSIONS.md](STATISTICAL_EXTENSIONS.md).

