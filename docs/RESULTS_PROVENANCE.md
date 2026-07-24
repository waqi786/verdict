# SmallDQ Merged Results Provenance

This file records where the merged manuscript numbers come from.

## Original SmallDQ Evaluation

The existing empirical content was copied from the clean `SmallDQ` project folder into `target journal`.

| Manuscript content | Source output file | Source script / status |
|---|---|---|
| Dataset characteristics | `results/expanded_dataset_probe.csv`, dataset audit JSON files | Existing generated outputs |
| Whole-rule precision/recall/F1 | `results/precision_recall.csv` | Existing generated output from `experiments/experiment_runner.py` |
| Rule-family / cross-column breakdown | `results/rule_type_breakdown.csv` | Existing generated output from `experiments/experiment_runner.py` |
| Precision-recall tradeoff | `results/precision_recall_tradeoff.csv` | Existing generated output |
| Cost and runtime | `results/latency_cost.csv` | Existing generated output |
| Scoped LLM baseline | `results/llm_baseline.csv` | Existing generated API baseline output; not rerun in this merge to avoid new API cost |
| Ablation study | `results/ablation.csv` | Existing generated output |
| Missingness/imputation study | `results/imputation_missingness.csv` | Existing generated output |
| Synthetic FD sweep | `results/synthetic_fd_sweep.csv` | Existing generated output |
| Noise stress test | `results/adversarial_noise_fd.csv` and `results/controlled_noise_robustness.csv` | Existing generated outputs |
| Statistical implementation check | `results/statistical_reference_check.csv` | Existing generated output |
| Power analysis | `results/statistical_power_single_column.csv` | Existing generated output |
| Expanded scale probe | `results/covertype_scale_gating.csv`, `results/expanded_dataset_probe.csv` | Existing generated outputs |
| Repeated-seed robustness | `results/repeated_seed_robustness_runs.csv`, `results/repeated_seed_robustness_summary.csv` | Existing generated outputs |
| Human annotation pilot | `results/human_validation_pilot_annotation.csv` | Existing generated output |

Note: A full fresh rerun of `experiments/experiment_runner.py` was attempted during merging, but the exact-baseline stage ran too long and was stopped. Therefore the merged manuscript uses the already generated saved output files rather than fabricating replacement values.

## statistical extension Evaluation

| Extension | Source output file | Source script |
|---|---|---|
| Adaptive permutation budget | `results/extension_validation_extension1_real_dataset_apb.csv` | `code directory/experiments/extension_validation.py` |
| SES synthetic check | `results/extension_validation_extension2_ses_cross_validation.csv`, `results/extension_validation_extension2_ses_reliability_bins.csv` | `code directory/experiments/extension_validation.py` |
| SES real controlled calibration | `results/real_extension2_ses_controlled_cv.csv`, `results/real_extension2_ses_controlled_scores.csv` | `code directory/experiments/real_data_extension_integration.py` |
| SES real accepted-rule scoring | `results/real_extension2_ses_real_dataset_summary.csv`, `results/real_extension2_ses_real_dataset_rules.csv` | `code directory/experiments/real_data_extension_integration.py` |
| SAPT synthetic check | `results/extension_validation_extension3_sapt_decision_audit.csv` | `code directory/experiments/extension_validation.py` |
| SAPT real candidate audit | `results/real_extension3_sapt_real_dataset_summary.csv`, `results/real_extension3_sapt_real_dataset_detail.csv` | `code directory/experiments/real_data_extension_integration.py` |
| Inverse power synthetic check | `results/extension_validation_extension4_inverse_power_validation.csv` | `code directory/experiments/extension_validation.py` |
| Inverse power real recommendations | `results/real_extension4_power_real_dataset_recommendations.csv`, `results/real_extension4_power_real_dataset_summary.csv`, `results/real_extension4_power_real_dataset_monte_carlo.csv` | `code directory/experiments/real_data_extension_integration.py` |
| Grouped FDR benchmark | `results/extension_validation_extension5_grouped_fdr_benchmark.csv` | `code directory/experiments/extension_validation.py` |
| Extension summary | `results/extension_validation_validation_summary.json` | `code directory/experiments/extension_validation.py` |
| Real-data extension summary | `results/real_data_extension_summary.json`, `results/real_data_extension_provenance.json`, `results/real_precision_check.json` | `code directory/experiments/real_data_extension_integration.py` |

## Real-Data Extension Run

The real-data integration command was:

```text
cd "code_experiments"
python experiments/real_data_extension_integration.py
```

The script completed and saved all CSV/JSON outputs listed above. The terminal wrapper reported a timeout after the summary was printed, so the saved files were checked separately: SES controlled CV has 10 rows, SES accepted-rule scoring has 1166 rows, SAPT detail has 228 rows, power recommendations have 1017 rows, and the real-data summary JSON exists. A separate precision check records that SAPT has exactly 0/228 decision mismatches with 27 accepted decisions under both the fixed reference and SAPT. The Power Monte Carlo audit was corrected to prioritize real non-perfect satisfaction rates; the updated audit has 40 cases, 10 non-perfect cases, maximum absolute simulation error 0.0054386147152305, and mean absolute simulation error 0.000458952871779435.

## Verification

- Extension tests: `python -m pytest` in `code directory`
- Latest test result: `17 passed`
- Merged PDF: `paper/SmallDQ_Final_Manuscript.pdf`
- Final compile scan: no undefined references, no overfull boxes, no LaTeX errors.
