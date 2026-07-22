import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.eswa_extensions import (
    calibrate_n0_by_auc,
    compute_adaptive_budget,
    compute_min_budget,
    compute_ses,
    empirical_power_simulation,
    exact_binomial_power,
    grouped_fdr_correction,
    minimum_n_for_power,
    sequential_p_value_from_exceedances,
)


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULT_DIR = os.path.join(PROJECT_DIR, "04_Results")
FIGURE_DIR = os.path.join(PROJECT_DIR, "05_Figures")


def ensure_dirs():
    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)


def write_csv(name, rows):
    path = os.path.join(RESULT_DIR, name)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def run_apb_experiment(alpha=0.05):
    rows = []
    for m in [4, 5, 10, 20, 50, 100, 200]:
        b_min = compute_min_budget(m, alpha)
        for requested in [30, 100, 200]:
            rows.append({
                "candidate_rules": m,
                "alpha": alpha,
                "requested_budget": requested,
                "minimum_feasible_budget": b_min,
                "adaptive_budget_safety_2": compute_adaptive_budget(m, alpha, requested_budget=requested, safety_factor=2),
                "fixed_30_feasible": 30 >= b_min,
                "fixed_100_feasible": 100 >= b_min,
                "fixed_200_feasible": 200 >= b_min,
            })
    return write_csv("eswa_extension1_adaptive_permutation_budget.csv", rows)


def synthetic_ses_records(seed=42):
    rng = np.random.default_rng(seed)
    records = []
    for label in [1, 0]:
        for n in [30, 50, 100, 200, 500]:
            for missing in [0.0, 0.10, 0.30, 0.50]:
                for _ in range(30):
                    if label:
                        q_value = float(rng.beta(0.8, 8.0))
                    else:
                        q_value = float(rng.beta(5.0, 1.2))
                    records.append({
                        "true_label": label,
                        "q_value": q_value,
                        "sample_size": n,
                        "missingness": {"x": missing},
                        "columns": ["x"],
                        "lambda_value": 0.80,
                    })
    return records


def run_ses_experiment():
    records = synthetic_ses_records()
    best, rows = calibrate_n0_by_auc(records, range(10, 210, 10))
    write_csv("eswa_extension2_ses_n0_calibration.csv", rows)

    detail_rows = []
    for record in records:
        ses = compute_ses(record["q_value"], record["sample_size"], best["n0"], record["missingness"], record["columns"])
        old_score = 1.0 - record["q_value"]
        detail_rows.append({
            "true_label": record["true_label"],
            "q_value": record["q_value"],
            "sample_size": record["sample_size"],
            "missingness": record["missingness"]["x"],
            "old_confidence": old_score,
            "ses": ses,
            "selected_n0": best["n0"],
        })
    write_csv("eswa_extension2_ses_scores.csv", detail_rows)

    old_auc = roc_auc_score([r["true_label"] for r in detail_rows], [r["old_confidence"] for r in detail_rows])
    ses_auc = roc_auc_score([r["true_label"] for r in detail_rows], [r["ses"] for r in detail_rows])
    return write_csv("eswa_extension2_ses_summary.csv", [{
        "selected_n0": best["n0"],
        "ses_auc": ses_auc,
        "old_confidence_auc": old_auc,
        "records": len(detail_rows),
    }])


def run_sapt_experiment(seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    threshold = 0.01
    b_max = 1000
    batch_size = 20
    scenarios = {
        "strong_rule": 0.001,
        "null_rule": 0.40,
        "borderline_rule": 0.02,
    }
    for name, true_p in scenarios.items():
        batches = []
        for _ in range(b_max // batch_size):
            batches.append(int(rng.binomial(batch_size, true_p)))
        result = sequential_p_value_from_exceedances(batches, threshold, batch_size=batch_size, b_max=b_max)
        fixed_exceedances = sum(batches)
        fixed_p = (1 + fixed_exceedances) / (b_max + 1)
        rows.append({
            "scenario": name,
            "true_exceedance_rate": true_p,
            "threshold": threshold,
            "fixed_budget": b_max,
            "sequential_permutations_used": result["permutations_used"],
            "permutation_saving_fraction": 1.0 - result["permutations_used"] / b_max,
            "sequential_decision": result["decision"],
            "sequential_p_hat": result["p_hat"],
            "fixed_p_value": fixed_p,
            "same_binary_decision_as_fixed": (result["p_hat"] < threshold) == (fixed_p < threshold),
        })
    return write_csv("eswa_extension3_sequential_permutation.csv", rows)


def run_power_recommendation_experiment():
    rows = []
    for pi1 in [0.98, 0.99, 1.0]:
        for target in [0.80, 0.90]:
            result = minimum_n_for_power(pi0=0.95, pi1=pi1, alpha=0.05, target_power=target)
            empirical = empirical_power_simulation(result["n"], result["cutoff"], pi1, simulations=5000) if result["n"] else None
            rows.append({
                "null_rate": 0.95,
                "alternative_rate": pi1,
                "alpha": 0.05,
                "target_power": target,
                "recommended_n": result["n"],
                "cutoff": result["cutoff"],
                "analytic_power": result["power"],
                "empirical_power_5000_simulations": empirical,
            })
    return write_csv("eswa_extension4_sample_size_recommendation.csv", rows)


def run_grouped_fdr_experiment():
    tested_rules = [
        {"rule_id": "age_range", "column": "age", "raw_p_value": 0.001},
        {"rule_id": "age_not_null", "column": "age", "raw_p_value": 0.020},
        {"rule_id": "age_unique_false", "column": "age", "raw_p_value": 0.210},
        {"rule_id": "income_range", "column": "income", "raw_p_value": 0.004},
        {"rule_id": "income_positive", "column": "income", "raw_p_value": 0.030},
        {"rule_id": "noise_rule_1", "column": "noise", "raw_p_value": 0.400},
        {"rule_id": "noise_rule_2", "column": "noise", "raw_p_value": 0.700},
        {"rule_id": "fd_age_income", "columns": ["age", "income"], "raw_p_value": 0.045},
    ]
    grouped = grouped_fdr_correction(tested_rules, alpha=0.05)
    rows = []
    for rule in grouped:
        rows.append({
            "rule_id": rule["rule_id"],
            "primary_group": rule["group_id"],
            "raw_p_value": rule["raw_p_value"],
            "inner_group_q_value": rule["inner_group_q_value"],
            "group_q_value": rule["group_q_value"],
            "grouped_fdr_accepted": rule["grouped_fdr_accepted"],
        })
    return write_csv("eswa_extension5_grouped_fdr_demo.csv", rows)


def main():
    ensure_dirs()
    outputs = [
        run_apb_experiment(),
        run_ses_experiment(),
        run_sapt_experiment(),
        run_power_recommendation_experiment(),
        run_grouped_fdr_experiment(),
    ]
    print("\n".join(outputs))


if __name__ == "__main__":
    main()

