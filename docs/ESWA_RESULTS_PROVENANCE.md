# SmallDQ-ESWA Merged Results Provenance

This file records where the merged ESWA manuscript numbers come from.

## Original SmallDQ Evaluation

The original TKDE empirical content was copied from the clean `SmallDQ` project folder into `Expert Systems with Applications`.

| Manuscript content | Source output file | Source script / status |
|---|---|---|
| Dataset characteristics | `04_Results/expanded_dataset_probe.csv`, dataset audit JSON files | Existing generated TKDE outputs |
| Whole-rule precision/recall/F1 | `04_Results/precision_recall.csv` | Existing generated TKDE output from `experiments/experiment_runner.py` |
| Rule-family / cross-column breakdown | `04_Results/rule_type_breakdown.csv` | Existing generated TKDE output from `experiments/experiment_runner.py` |
| Precision-recall tradeoff | `04_Results/precision_recall_tradeoff.csv` | Existing generated TKDE output |
| Cost and runtime | `04_Results/latency_cost.csv` | Existing generated TKDE output |
| Scoped LLM baseline | `04_Results/llm_baseline.csv` | Existing generated API baseline output; not rerun in this merge to avoid new API cost |
| Ablation study | `04_Results/ablation.csv` | Existing generated TKDE output |
| Missingness/imputation study | `04_Results/imputation_missingness.csv` | Existing generated TKDE output |
| Synthetic FD sweep | `04_Results/synthetic_fd_sweep.csv` | Existing generated TKDE output |
| Noise stress test | `04_Results/adversarial_noise_fd.csv` and `04_Results/controlled_noise_robustness.csv` | Existing generated TKDE outputs |
| Statistical implementation check | `04_Results/statistical_reference_check.csv` | Existing generated TKDE output |
| Power analysis | `04_Results/statistical_power_single_column.csv` | Existing generated TKDE output |
| Expanded scale probe | `04_Results/covertype_scale_gating.csv`, `04_Results/expanded_dataset_probe.csv` | Existing generated TKDE outputs |
| Repeated-seed robustness | `04_Results/repeated_seed_robustness_runs.csv`, `04_Results/repeated_seed_robustness_summary.csv` | Existing generated TKDE outputs |
| Human annotation pilot | `04_Results/human_validation_pilot_annotation.csv` | Existing generated TKDE output |

Note: A full fresh rerun of `experiments/experiment_runner.py` was attempted during merging, but the exact-baseline stage ran too long and was stopped. Therefore the merged manuscript uses the already generated TKDE output files rather than fabricating replacement values.

## ESWA Extension Evaluation

| Extension | Source output file | Source script |
|---|---|---|
| Adaptive permutation budget | `04_Results/eswa_end_to_end_extension1_real_dataset_apb.csv` | `03_Code_Experiments/experiments/eswa_end_to_end_validation.py` |
| SES synthetic check | `04_Results/eswa_end_to_end_extension2_ses_cross_validation.csv`, `04_Results/eswa_end_to_end_extension2_ses_reliability_bins.csv` | `03_Code_Experiments/experiments/eswa_end_to_end_validation.py` |
| SES real controlled calibration | `04_Results/eswa_real_extension2_ses_controlled_cv.csv`, `04_Results/eswa_real_extension2_ses_controlled_scores.csv` | `03_Code_Experiments/experiments/real_data_extension_integration.py` |
| SES real accepted-rule scoring | `04_Results/eswa_real_extension2_ses_real_dataset_summary.csv`, `04_Results/eswa_real_extension2_ses_real_dataset_rules.csv` | `03_Code_Experiments/experiments/real_data_extension_integration.py` |
| SAPT synthetic check | `04_Results/eswa_end_to_end_extension3_sapt_decision_audit.csv` | `03_Code_Experiments/experiments/eswa_end_to_end_validation.py` |
| SAPT real candidate audit | `04_Results/eswa_real_extension3_sapt_real_dataset_summary.csv`, `04_Results/eswa_real_extension3_sapt_real_dataset_detail.csv` | `03_Code_Experiments/experiments/real_data_extension_integration.py` |
| Inverse power synthetic check | `04_Results/eswa_end_to_end_extension4_inverse_power_validation.csv` | `03_Code_Experiments/experiments/eswa_end_to_end_validation.py` |
| Inverse power real recommendations | `04_Results/eswa_real_extension4_power_real_dataset_recommendations.csv`, `04_Results/eswa_real_extension4_power_real_dataset_summary.csv`, `04_Results/eswa_real_extension4_power_real_dataset_monte_carlo.csv` | `03_Code_Experiments/experiments/real_data_extension_integration.py` |
| Grouped FDR benchmark | `04_Results/eswa_end_to_end_extension5_grouped_fdr_benchmark.csv` | `03_Code_Experiments/experiments/eswa_end_to_end_validation.py` |
| Extension summary | `04_Results/eswa_end_to_end_validation_summary.json` | `03_Code_Experiments/experiments/eswa_end_to_end_validation.py` |
| Real-data extension summary | `04_Results/eswa_real_data_extension_summary.json`, `04_Results/eswa_real_data_extension_provenance.json`, `04_Results/eswa_real_precision_check.json` | `03_Code_Experiments/experiments/real_data_extension_integration.py` |

## Real-Data Extension Run

The real-data integration command was:

```text
cd "Expert Systems with Applications/03_Code_Experiments"
python experiments/real_data_extension_integration.py
```

The script completed and saved all CSV/JSON outputs listed above. The terminal wrapper reported a timeout after the summary was printed, so the saved files were checked separately: SES controlled CV has 10 rows, SES accepted-rule scoring has 1166 rows, SAPT detail has 228 rows, power recommendations have 1017 rows, and the real-data summary JSON exists. A separate precision check records that SAPT has exactly 0/228 decision mismatches with 27 accepted decisions under both the fixed reference and SAPT. The Power Monte Carlo audit was corrected to prioritize real non-perfect satisfaction rates; the updated audit has 40 cases, 10 non-perfect cases, maximum absolute simulation error 0.0054386147152305, and mean absolute simulation error 0.000458952871779435.

## Verification

- Extension tests: `python -m pytest` in `03_Code_Experiments`
- Latest test result: `17 passed`
- Merged PDF: `09_ESWA_Submission_Package/ESWA_Submission_Ready/01_Main_Manuscript/SmallDQ_ESWA_Merged_Main_Manuscript.pdf`
- Final compile scan: no undefined references, no overfull boxes, no LaTeX errors.
