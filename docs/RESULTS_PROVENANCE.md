# Results Provenance

This file records where the manuscript numbers come from and which scripts
produce the corresponding outputs.

## Core Evaluation

| Manuscript content | Source output file | Source script / status |
|---|---|---|
| Dataset characteristics | `results/expanded_dataset_probe.csv`, dataset audit JSON files | `experiments/expanded_dataset_probe.py` and dataset audit files |
| Whole-rule precision, recall, and F1 | `results/precision_recall.csv` | `experiments/experiment_runner.py` |
| Rule-family and cross-column breakdown | `results/rule_type_breakdown.csv` | `experiments/experiment_runner.py` |
| Precision-recall tradeoff | `results/precision_recall_tradeoff.csv` | saved experiment output |
| Cost and runtime | `results/latency_cost.csv` | saved experiment output |
| Scoped LLM baseline | `results/llm_baseline.csv` | measured API baseline output |
| Ablation study | `results/ablation.csv` | saved experiment output |
| Missingness and imputation study | `results/imputation_missingness.csv` | saved experiment output |
| Synthetic FD sweep | `results/synthetic_fd_sweep.csv` | saved experiment output |
| Noise stress tests | `results/adversarial_noise_fd.csv`, `results/controlled_noise_robustness.csv` | saved experiment outputs |
| Statistical implementation check | `results/statistical_reference_check.csv` | `experiments/statistical_reference_check.py` |
| Power analysis | `results/statistical_power_single_column.csv` | `experiments/statistical_power_analysis.py` |
| Expanded scale probe | `results/covertype_scale_gating.csv`, `results/expanded_dataset_probe.csv` | saved experiment outputs |
| Repeated-seed robustness | `results/repeated_seed_robustness_runs.csv`, `results/repeated_seed_robustness_summary.csv` | `experiments/repeated_seed_robustness.py` |
| Human annotation pilot | `results/human_validation_pilot_annotation.csv` | saved pilot annotation output |

The repository keeps measured outputs and the scripts used to produce or audit
them. Long-running baselines are documented through their saved CSV/JSON files
and provenance notes rather than replaced with unmeasured values.

## Statistical Extension Evaluation

| Extension | Source output file | Source script |
|---|---|---|
| Adaptive permutation budget | `results/extension_validation_extension1_real_dataset_apb.csv` | `experiments/extension_validation.py` |
| SES synthetic check | `results/extension_validation_extension2_ses_cross_validation.csv`, `results/extension_validation_extension2_ses_reliability_bins.csv` | `experiments/extension_validation.py` |
| SES real controlled calibration | `results/real_extension2_ses_controlled_cv.csv`, `results/real_extension2_ses_controlled_scores.csv` | `experiments/real_data_extension_integration.py` |
| SES real accepted-rule scoring | `results/real_extension2_ses_real_dataset_summary.csv`, `results/real_extension2_ses_real_dataset_rules.csv` | `experiments/real_data_extension_integration.py` |
| SAPT synthetic check | `results/extension_validation_extension3_sapt_decision_audit.csv` | `experiments/extension_validation.py` |
| SAPT real candidate audit | `results/real_extension3_sapt_real_dataset_summary.csv`, `results/real_extension3_sapt_real_dataset_detail.csv` | `experiments/real_data_extension_integration.py` |
| Inverse-power synthetic check | `results/extension_validation_extension4_inverse_power_validation.csv` | `experiments/extension_validation.py` |
| Inverse-power real recommendations | `results/real_extension4_power_real_dataset_recommendations.csv`, `results/real_extension4_power_real_dataset_summary.csv`, `results/real_extension4_power_real_dataset_monte_carlo.csv` | `experiments/real_data_extension_integration.py` |
| Grouped FDR benchmark | `results/extension_validation_extension5_grouped_fdr_benchmark.csv` | `experiments/extension_validation.py` |
| Extension summary | `results/extension_validation_validation_summary.json` | `experiments/extension_validation.py` |
| Real-data extension summary | `results/real_data_extension_summary.json`, `results/real_data_extension_provenance.json`, `results/real_precision_check.json` | `experiments/real_data_extension_integration.py` |

## Real-Data Extension Run

The real-data extension command is:

```text
python experiments/real_data_extension_integration.py
```

The saved real-data extension files include SES controlled cross-validation,
accepted-rule scoring, SAPT candidate audits, power recommendations, and a
precision check. The precision check records that SAPT has exactly 0/228
decision mismatches with 27 accepted decisions under both the fixed reference
and SAPT. The Power Monte Carlo audit prioritizes real non-perfect satisfaction
rates and reports 40 cases, 10 non-perfect cases, maximum absolute simulation
error 0.0054386147152305, and mean absolute simulation error
0.000458952871779435.

## Verification

- Test command: `python -m pytest`
- Latest test result: `17 passed`
- Manuscript PDF: `paper/SmallDQ_Final_Manuscript.pdf`
- Earlier manuscript (archived): `paper/archive_smalldq/SmallDQ_Manuscript.tex`; current: `paper/pvldb/VERDICT_PVLDB.tex`
