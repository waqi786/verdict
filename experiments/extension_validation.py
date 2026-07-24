import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.statistical_extensions import (
    calibrate_n0_by_auc,
    compute_adaptive_budget,
    compute_min_budget,
    compute_ses,
    empirical_power_simulation,
    grouped_fdr_correction,
    minimum_n_for_power,
    sequential_p_value_from_exceedances,
)
from src.profiler import profile_dataframe
from src.rule_generator import generate_rules
from src.statistical_validator import adjust_p_values, validate_all_rules


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
DATASET_DIR = os.path.join(os.path.dirname(__file__), "datasets")
GROUND_TRUTH_DIR = os.path.join(os.path.dirname(__file__), "ground_truth")


GROUND_TRUTH_FILES = {
    "abalone": "abalone_ground_truth.json",
    "adult_census": "adult_census_ground_truth.json",
    "air_quality": "air_quality_ground_truth.json",
    "bank_marketing": "bank_marketing_ground_truth.json",
    "bike_sharing_hour": "bike_sharing_hour_ground_truth.json",
    "breast_cancer": "breast_cancer_ground_truth.json",
    "california_housing": "california_housing_ground_truth.json",
    "covertype": "covertype_ground_truth.json",
    "diabetes": "diabetes_ground_truth.json",
    "digits": "digits_ground_truth.json",
    "german_credit": "german_credit_ground_truth.json",
    "heart_disease": "heart_ground_truth.json",
    "iris": "iris_ground_truth.json",
    "linnerud": "linnerud_ground_truth.json",
    "mushroom": "mushroom_ground_truth.json",
    "online_shoppers": "online_shoppers_ground_truth.json",
    "titanic": "titanic_ground_truth.json",
    "wine": "wine_ground_truth.json",
}


def ensure_result_dir():
    os.makedirs(RESULT_DIR, exist_ok=True)


def write_csv(name, rows):
    path = os.path.join(RESULT_DIR, name)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def dataset_paths():
    return {
        os.path.splitext(name)[0]: os.path.join(DATASET_DIR, name)
        for name in os.listdir(DATASET_DIR)
        if name.endswith(".csv")
    }


def load_dataset(name, max_rows=1000):
    df = pd.read_csv(dataset_paths()[name])
    if len(df) > max_rows:
        return df.sample(max_rows, random_state=2026).reset_index(drop=True)
    return df


def load_ground_truth(name):
    path = os.path.join(GROUND_TRUTH_DIR, GROUND_TRUTH_FILES[name])
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return [rule for rule in payload.get("rules", []) if rule.get("valid", True)]


def rule_key(rule):
    rule_type = rule.get("rule_type")
    if rule_type in {"correlation", "approximate_ratio"}:
        return ("correlation", tuple(sorted(rule.get("columns", []))))
    if rule_type in {"ordered_columns", "sum_approx", "conditional"}:
        return (rule_type, tuple(rule.get("columns", [])))
    if "column" in rule:
        return (rule_type, rule.get("column"))
    return (rule_type, tuple(rule.get("columns", [])))


def score_rules(predicted_rules, truth_rules):
    truth = {rule_key(rule) for rule in truth_rules}
    predicted = {rule_key(rule) for rule in predicted_rules}
    tp = len(predicted & truth)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "predicted_rules": len(predicted),
        "truth_rules": len(truth),
    }


def extension1_real_dataset_apb(alpha=0.05):
    rows = []
    for name in sorted(GROUND_TRUTH_FILES):
        df = load_dataset(name)
        profile = profile_dataframe(df)
        candidates = generate_rules(df, profile)
        m = len(candidates)
        b_min = compute_min_budget(m, alpha)
        rows.append({
            "dataset": name,
            "sampled_rows": len(df),
            "columns": len(df.columns),
            "candidate_rules": m,
            "alpha": alpha,
            "minimum_feasible_budget": b_min,
            "adaptive_budget_safety_2": compute_adaptive_budget(m, alpha, requested_budget=200, safety_factor=2),
            "fixed_30_feasible": 30 >= b_min,
            "fixed_100_feasible": 100 >= b_min,
            "fixed_200_feasible": 200 >= b_min,
        })
    return write_csv("extension_validation_extension1_real_dataset_apb.csv", rows), rows


def synthetic_ses_records_for_seed(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for label in [1, 0]:
        for n in [30, 50, 100, 200, 500]:
            for missingness in [0.0, 0.10, 0.30, 0.50]:
                for _ in range(30):
                    q_value = float(rng.beta(0.8, 8.0)) if label else float(rng.beta(5.0, 1.2))
                    rows.append({
                        "seed": seed,
                        "true_label": label,
                        "q_value": q_value,
                        "sample_size": n,
                        "missingness": {"x": missingness},
                        "columns": ["x"],
                        "lambda_value": 0.80,
                    })
    return rows


def extension2_ses_cross_validation():
    seeds = list(range(10))
    all_records = []
    for seed in seeds:
        all_records.extend(synthetic_ses_records_for_seed(seed))
    n0_grid = list(range(10, 210, 10))
    cv_rows = []
    detail_rows = []
    for held_out in seeds:
        train = [row for row in all_records if row["seed"] != held_out]
        test = [row for row in all_records if row["seed"] == held_out]
        best, _ = calibrate_n0_by_auc(train, n0_grid)
        labels = [row["true_label"] for row in test]
        ses_scores = [
            compute_ses(row["q_value"], row["sample_size"], best["n0"], row["missingness"], row["columns"], row["lambda_value"])
            for row in test
        ]
        old_scores = [1 - row["q_value"] for row in test]
        cv_rows.append({
            "held_out_seed": held_out,
            "selected_n0": best["n0"],
            "ses_auc": roc_auc_score(labels, ses_scores),
            "old_confidence_auc": roc_auc_score(labels, old_scores),
            "test_records": len(test),
        })
        for row, ses_score, old_score in zip(test, ses_scores, old_scores):
            detail_rows.append({
                "held_out_seed": held_out,
                "selected_n0": best["n0"],
                "true_label": row["true_label"],
                "sample_size": row["sample_size"],
                "missingness": row["missingness"]["x"],
                "q_value": row["q_value"],
                "ses": ses_score,
                "old_confidence": old_score,
            })

    reliability_rows = []
    detail_df = pd.DataFrame(detail_rows)
    bins = np.linspace(0.0, 1.0, 11)
    for score_name in ["ses", "old_confidence"]:
        labels = pd.cut(detail_df[score_name], bins=bins, include_lowest=True)
        grouped = detail_df.groupby(labels, observed=True)
        for interval, group in grouped:
            reliability_rows.append({
                "score": score_name,
                "bin": str(interval),
                "count": len(group),
                "mean_score": group[score_name].mean(),
                "empirical_true_rate": group["true_label"].mean(),
                "absolute_calibration_error": abs(group[score_name].mean() - group["true_label"].mean()),
            })

    write_csv("extension_validation_extension2_ses_cross_validation.csv", cv_rows)
    write_csv("extension_validation_extension2_ses_reliability_bins.csv", reliability_rows)
    write_csv("extension_validation_extension2_ses_all_scores.csv", detail_rows)
    return cv_rows, reliability_rows


def extension3_sapt_decision_audit(seed=2026):
    rng = np.random.default_rng(seed)
    rows = []
    threshold_values = [0.005, 0.01, 0.02, 0.05]
    true_p_values = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.30, 0.50]
    batch_size = 20
    b_max = 1000
    for threshold in threshold_values:
        for true_p in true_p_values:
            mismatches = 0
            total_used = 0
            trials = 100
            for trial in range(trials):
                batches = [
                    int(rng.binomial(batch_size, true_p))
                    for _ in range(b_max // batch_size)
                ]
                sequential = sequential_p_value_from_exceedances(
                    batches,
                    threshold,
                    batch_size=batch_size,
                    b_max=b_max,
                    confidence=0.95,
                )
                fixed_exceedances = sum(batches)
                fixed_p = (1 + fixed_exceedances) / (b_max + 1)
                seq_decision = sequential["p_hat"] < threshold
                fixed_decision = fixed_p < threshold
                mismatches += int(seq_decision != fixed_decision)
                total_used += sequential["permutations_used"]
            rows.append({
                "threshold": threshold,
                "true_exceedance_rate": true_p,
                "trials": trials,
                "decision_mismatches": mismatches,
                "mismatch_rate": mismatches / trials,
                "mean_permutations_used": total_used / trials,
                "mean_saving_fraction": 1 - (total_used / trials) / b_max,
            })
    return write_csv("extension_validation_extension3_sapt_decision_audit.csv", rows), rows


def extension4_power_validation():
    rows = []
    for pi1 in [0.965, 0.98, 0.99, 1.0]:
        for target_power in [0.80, 0.90, 0.95]:
            result = minimum_n_for_power(pi0=0.95, pi1=pi1, alpha=0.05, target_power=target_power)
            empirical = None
            if result["n"] is not None:
                empirical = empirical_power_simulation(result["n"], result["cutoff"], pi1, simulations=10000, seed=2026)
            rows.append({
                "null_rate": 0.95,
                "alternative_rate": pi1,
                "alpha": 0.05,
                "target_power": target_power,
                "recommended_n": result["n"],
                "cutoff": result["cutoff"],
                "analytic_power": result["power"],
                "empirical_power_10000_simulations": empirical,
                "absolute_simulation_error": None if empirical is None else abs(empirical - result["power"]),
            })
    return write_csv("extension_validation_extension4_inverse_power_validation.csv", rows), rows


def extension5_grouped_fdr_benchmark(alpha=0.05):
    rows = []
    for name in sorted(GROUND_TRUTH_FILES):
        df = load_dataset(name)
        truth = load_ground_truth(name)
        profile = profile_dataframe(df)
        candidates = generate_rules(df, profile)
        flat = validate_all_rules(candidates, df, n_permutations=30, alpha=alpha, multiple_testing="fdr_bh")
        grouped = validate_all_rules(candidates, df, n_permutations=30, alpha=alpha, multiple_testing="grouped_fdr")

        flat_score = score_rules(flat["accepted_rules"], truth)
        grouped_score = score_rules(grouped["accepted_rules"], truth)
        tested = flat["tested_rules"]
        raw_p = [rule["raw_p_value"] for rule in tested]
        flat_q = adjust_p_values(raw_p, method="fdr_bh")
        grouped_rules = grouped_fdr_correction(tested, alpha=alpha)

        rows.append({
            "dataset": name,
            "candidate_rules": len(candidates),
            "flat_accepted": len(flat["accepted_rules"]),
            "grouped_accepted": len(grouped["accepted_rules"]),
            "flat_precision": flat_score["precision"],
            "flat_recall": flat_score["recall"],
            "flat_f1": flat_score["f1"],
            "flat_false_positive": flat_score["false_positive"],
            "grouped_precision": grouped_score["precision"],
            "grouped_recall": grouped_score["recall"],
            "grouped_f1": grouped_score["f1"],
            "grouped_false_positive": grouped_score["false_positive"],
            "flat_significant_tests": int(sum(q < alpha for q in flat_q)),
            "grouped_significant_tests": int(sum(rule["grouped_fdr_accepted"] for rule in grouped_rules)),
        })
    return write_csv("extension_validation_extension5_grouped_fdr_benchmark.csv", rows), rows


def write_summary(apb_rows, ses_cv_rows, sapt_rows, power_rows, grouped_rows):
    summary = {
        "extension_1": {
            "datasets_checked": len(apb_rows),
            "datasets_where_fixed_200_feasible": int(sum(row["fixed_200_feasible"] for row in apb_rows)),
            "max_candidate_rules": int(max(row["candidate_rules"] for row in apb_rows)),
            "max_minimum_feasible_budget": int(max(row["minimum_feasible_budget"] for row in apb_rows)),
        },
        "extension_2": {
            "folds": len(ses_cv_rows),
            "mean_ses_auc": float(np.mean([row["ses_auc"] for row in ses_cv_rows])),
            "mean_old_confidence_auc": float(np.mean([row["old_confidence_auc"] for row in ses_cv_rows])),
            "selected_n0_values": sorted(set(int(row["selected_n0"]) for row in ses_cv_rows)),
        },
        "extension_3": {
            "audited_settings": len(sapt_rows),
            "mean_mismatch_rate": float(np.mean([row["mismatch_rate"] for row in sapt_rows])),
            "max_mismatch_rate": float(max(row["mismatch_rate"] for row in sapt_rows)),
            "mean_saving_fraction": float(np.mean([row["mean_saving_fraction"] for row in sapt_rows])),
        },
        "extension_4": {
            "settings_checked": len(power_rows),
            "max_absolute_simulation_error": float(max(row["absolute_simulation_error"] or 0.0 for row in power_rows)),
        },
        "extension_5": {
            "datasets_checked": len(grouped_rows),
            "mean_flat_f1": float(np.mean([row["flat_f1"] for row in grouped_rows])),
            "mean_grouped_f1": float(np.mean([row["grouped_f1"] for row in grouped_rows])),
            "mean_flat_precision": float(np.mean([row["flat_precision"] for row in grouped_rows])),
            "mean_grouped_precision": float(np.mean([row["grouped_precision"] for row in grouped_rows])),
        },
    }
    path = os.path.join(RESULT_DIR, "extension_validation_validation_summary.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return path, summary


def main():
    ensure_result_dir()
    _, apb_rows = extension1_real_dataset_apb()
    ses_cv_rows, _ = extension2_ses_cross_validation()
    _, sapt_rows = extension3_sapt_decision_audit()
    _, power_rows = extension4_power_validation()
    _, grouped_rows = extension5_grouped_fdr_benchmark()
    summary_path, summary = write_summary(apb_rows, ses_cv_rows, sapt_rows, power_rows, grouped_rows)
    print(summary_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
