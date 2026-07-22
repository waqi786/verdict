import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.controlled_ground_truth_benchmark import SCENARIOS
from src.eswa_extensions import (
    calibrate_n0_by_auc,
    compute_ses,
    empirical_power_simulation,
    minimum_n_for_power,
    sequential_p_value_from_exceedances,
)
from src.imputation_discount import get_rule_columns
from src.profiler import profile_dataframe
from src.rule_generator import generate_rules
from src.statistical_validator import (
    adjust_p_values,
    evaluate_rule,
    functional_dependency_pair_score,
    validate_all_rules,
)


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULT_DIR = os.path.join(PROJECT_DIR, "04_Results")
DATASET_DIR = os.path.join(os.path.dirname(__file__), "datasets")
GROUND_TRUTH_DIR = os.path.join(os.path.dirname(__file__), "ground_truth")

DATASETS = [
    "abalone",
    "adult_census",
    "air_quality",
    "bank_marketing",
    "bike_sharing_hour",
    "breast_cancer",
    "california_housing",
    "covertype",
    "diabetes",
    "digits",
    "german_credit",
    "heart_disease",
    "iris",
    "linnerud",
    "mushroom",
    "online_shoppers",
    "titanic",
    "wine",
]

SINGLE_COLUMN_TYPES = {"range", "not_null", "unique", "regex", "type", "positive"}
CROSS_COLUMN_TYPES = {
    "correlation",
    "functional_dependency",
    "temporal_order",
    "ordered_columns",
    "sum_approx",
    "approximate_ratio",
    "conditional",
}


def ensure_result_dir():
    os.makedirs(RESULT_DIR, exist_ok=True)


def write_csv(name, rows):
    path = os.path.join(RESULT_DIR, name)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def read_dataset(name, max_rows=None):
    df = pd.read_csv(os.path.join(DATASET_DIR, f"{name}.csv"))
    if max_rows is not None and len(df) > max_rows:
        return df.sample(max_rows, random_state=2026).reset_index(drop=True), int(len(df))
    return df.reset_index(drop=True), int(len(df))


def missingness_fraction(df):
    return {col: float(df[col].isna().mean()) for col in df.columns}


def rule_label(rule):
    if rule.get("column") is not None:
        return f"{rule.get('rule_type')}:{rule.get('column')}"
    return f"{rule.get('rule_type')}:{','.join(map(str, rule.get('columns', [])))}"


def validation_with_q_values(candidates, df, n_permutations=30, alpha=0.05):
    result = validate_all_rules(candidates, df, n_permutations=n_permutations, alpha=alpha, multiple_testing="fdr_bh")
    raw_p = [rule["raw_p_value"] for rule in result["tested_rules"]]
    q_values = adjust_p_values(raw_p, method="fdr_bh")
    by_id = {}
    accepted_ids = {rule["rule_id"] for rule in result["accepted_rules"]}
    for rule, q_value in zip(result["tested_rules"], q_values):
        row = dict(rule)
        row["adjusted_p_value"] = float(q_value)
        row["p_value"] = float(q_value)
        row["confidence_score"] = float(max(0.0, min(1.0, 1.0 - q_value)))
        row["accepted"] = bool(row["rule_id"] in accepted_ids)
        by_id[row["rule_id"]] = row
    return by_id, result


def controlled_ses_records():
    rows = []
    for scenario_name, (dataset_factory, rule_factory) in SCENARIOS.items():
        for sample_size in [50, 100]:
            for seed in range(10):
                df = dataset_factory(sample_size, seed=5000 + 100 * seed + sample_size)
                candidates = rule_factory()
                by_id, _ = validation_with_q_values(candidates, df, n_permutations=100, alpha=0.05)
                miss = missingness_fraction(df)
                for candidate in candidates:
                    tested = by_id[candidate["rule_id"]]
                    rows.append({
                        "seed": int(seed),
                        "scenario": scenario_name,
                        "sample_size": int(sample_size),
                        "rule_id": candidate["rule_id"],
                        "rule_type": candidate["rule_type"],
                        "true_label": int(candidate.get("valid_by_construction", False)),
                        "q_value": float(tested["adjusted_p_value"]),
                        "raw_confidence": float(1.0 - tested["adjusted_p_value"]),
                        "observed_statistic": float(tested["observed_statistic"]),
                        "missingness": miss,
                        "columns": get_rule_columns(candidate),
                    })
    return rows


def run_real_controlled_ses():
    records = controlled_ses_records()
    n0_grid = [5, 10, 20, 30, 50, 100, 200]
    cv_rows = []
    score_rows = []
    for held_out in range(10):
        train = [row for row in records if row["seed"] != held_out]
        test = [row for row in records if row["seed"] == held_out]
        best, _ = calibrate_n0_by_auc(train, n0_grid)
        labels = [row["true_label"] for row in test]
        ses_scores = [
            compute_ses(row["q_value"], row["sample_size"], best["n0"], row["missingness"], row["columns"])
            for row in test
        ]
        raw_scores = [row["raw_confidence"] for row in test]
        ses_auc = float(roc_auc_score(labels, ses_scores)) if len(set(labels)) > 1 else float("nan")
        raw_auc = float(roc_auc_score(labels, raw_scores)) if len(set(labels)) > 1 else float("nan")
        cv_rows.append({
            "held_out_seed": int(held_out),
            "selected_n0": int(best["n0"]),
            "ses_auc": ses_auc,
            "raw_confidence_auc": raw_auc,
            "test_records": int(len(test)),
        })
        for row, ses_score in zip(test, ses_scores):
            score_rows.append({
                "held_out_seed": int(held_out),
                "selected_n0": int(best["n0"]),
                "scenario": row["scenario"],
                "sample_size": int(row["sample_size"]),
                "rule_id": row["rule_id"],
                "rule_type": row["rule_type"],
                "true_label": int(row["true_label"]),
                "q_value": float(row["q_value"]),
                "raw_confidence": float(row["raw_confidence"]),
                "ses": float(ses_score),
            })
    write_csv("eswa_real_extension2_ses_controlled_cv.csv", cv_rows)
    write_csv("eswa_real_extension2_ses_controlled_scores.csv", score_rows)
    return cv_rows, score_rows


def run_real_dataset_ses(n0):
    rows = []
    detail_rows = []
    for name in DATASETS:
        df, full_rows = read_dataset(name, max_rows=1000)
        profile = profile_dataframe(df)
        candidates = generate_rules(df, profile)
        by_id, _ = validation_with_q_values(candidates, df, n_permutations=30, alpha=0.05)
        accepted = [rule for rule in by_id.values() if rule["accepted"]]
        miss = missingness_fraction(df)
        ses_values = []
        raw_values = []
        discounted = 0
        for rule in accepted:
            raw = float(rule["confidence_score"])
            ses = compute_ses(rule["adjusted_p_value"], len(df), n0, miss, get_rule_columns(rule))
            raw_values.append(raw)
            ses_values.append(ses)
            if raw - ses >= 0.10:
                discounted += 1
            detail_rows.append({
                "dataset": name,
                "full_rows": int(full_rows),
                "evaluated_rows": int(len(df)),
                "rule_id": rule["rule_id"],
                "rule_type": rule["rule_type"],
                "rule_label": rule_label(rule),
                "q_value": float(rule["adjusted_p_value"]),
                "raw_confidence": raw,
                "ses": float(ses),
                "discounted_by_at_least_0_10": bool(raw - ses >= 0.10),
            })
        rows.append({
            "dataset": name,
            "full_rows": int(full_rows),
            "evaluated_rows": int(len(df)),
            "accepted_rules": int(len(accepted)),
            "mean_ses": float(np.mean(ses_values)) if ses_values else 0.0,
            "mean_raw_confidence": float(np.mean(raw_values)) if raw_values else 0.0,
            "rules_discounted_by_at_least_0_10": int(discounted),
        })
    write_csv("eswa_real_extension2_ses_real_dataset_summary.csv", rows)
    write_csv("eswa_real_extension2_ses_real_dataset_rules.csv", detail_rows)
    return rows, detail_rows


def permutation_exceedance_batches(rule, df, batch_size, b_max, seed):
    rng = np.random.default_rng(seed)
    rule_type = rule.get("rule_type")
    batches = []
    if rule_type == "functional_dependency":
        observed, pair_count = functional_dependency_pair_score(rule, df)
        cols = rule.get("columns", [])
        params = rule.get("params", {})
        rhs = params.get("rhs") or (cols[-1] if cols else None)
        if rhs is None or rhs not in df.columns or pair_count == 0:
            return [batch_size] * (b_max // batch_size), 0.0
        for _ in range(b_max // batch_size):
            exceed = 0
            for _ in range(batch_size):
                shuffled = df.copy()
                shuffled[rhs] = rng.permutation(shuffled[rhs].values)
                null_score, _ = functional_dependency_pair_score(rule, shuffled)
                exceed += int(null_score >= observed)
            batches.append(exceed)
        return batches, observed

    observed = evaluate_rule(rule, df)
    cols = rule.get("columns", [])
    if len(cols) < 2:
        return [batch_size] * (b_max // batch_size), observed
    for _ in range(b_max // batch_size):
        exceed = 0
        for _ in range(batch_size):
            shuffled = df.copy()
            shuffled[cols[1]] = rng.permutation(shuffled[cols[1]].values)
            null_score = evaluate_rule(rule, shuffled)
            exceed += int(null_score >= observed)
        batches.append(exceed)
    return batches, observed


def run_real_sapt(fixed_budget=200, batch_size=20, alpha=0.05):
    detail_rows = []
    summary_rows = []
    for name in DATASETS:
        df, full_rows = read_dataset(name, max_rows=1000)
        profile = profile_dataframe(df)
        candidates = [rule for rule in generate_rules(df, profile) if rule.get("rule_type") in CROSS_COLUMN_TYPES]
        threshold = alpha / max(len(candidates), 1)
        start_fixed = time.perf_counter()
        fixed_by_id, _ = validation_with_q_values(candidates, df, n_permutations=fixed_budget, alpha=alpha)
        fixed_seconds = time.perf_counter() - start_fixed
        start_sapt = time.perf_counter()
        used_values = []
        mismatches = 0
        for idx, rule in enumerate(candidates):
            batches, observed = permutation_exceedance_batches(
                rule,
                df,
                batch_size=batch_size,
                b_max=fixed_budget,
                seed=2026 + idx,
            )
            sequential = sequential_p_value_from_exceedances(
                batches,
                threshold=threshold,
                batch_size=batch_size,
                b_max=fixed_budget,
                confidence=0.95,
            )
            fixed_exceedances = int(sum(batches))
            fixed_raw_p = float((1.0 + fixed_exceedances) / (fixed_budget + 1.0))
            fixed_decision = bool(fixed_raw_p < threshold)
            sapt_decision = bool(sequential["p_hat"] < threshold)
            mismatch = bool(fixed_decision != sapt_decision)
            mismatches += int(mismatch)
            used_values.append(int(sequential["permutations_used"]))
            detail_rows.append({
                "dataset": name,
                "full_rows": int(full_rows),
                "evaluated_rows": int(len(df)),
                "rule_id": rule["rule_id"],
                "rule_type": rule["rule_type"],
                "rule_label": rule_label(rule),
                "threshold_alpha_over_m": float(threshold),
                "observed_statistic": float(observed),
                "fixed_budget": int(fixed_budget),
                "fixed_raw_p_value": fixed_raw_p,
                "fixed_bh_q_value": float(fixed_by_id[rule["rule_id"]]["adjusted_p_value"]),
                "fixed_bh_decision": bool(fixed_by_id[rule["rule_id"]]["accepted"]),
                "fixed_threshold_decision": fixed_decision,
                "sapt_p_hat": float(sequential["p_hat"]),
                "sapt_decision": sapt_decision,
                "decision_match": bool(not mismatch),
                "b_used": int(sequential["permutations_used"]),
                "permutation_saving": float(1.0 - sequential["permutations_used"] / fixed_budget),
            })
        sapt_seconds = time.perf_counter() - start_sapt
        tested = len(candidates)
        summary_rows.append({
            "dataset": name,
            "cross_column_candidates_tested": int(tested),
            "decision_mismatches": int(mismatches),
            "mismatch_rate": float(mismatches / tested) if tested else 0.0,
            "mean_b_used": float(np.mean(used_values)) if used_values else 0.0,
            "mean_fixed_b": int(fixed_budget),
            "mean_permutation_saving": float(np.mean([1.0 - used / fixed_budget for used in used_values])) if used_values else 0.0,
            "fixed_runtime_seconds": float(fixed_seconds),
            "sapt_runtime_seconds": float(sapt_seconds),
        })
    write_csv("eswa_real_extension3_sapt_real_dataset_detail.csv", detail_rows)
    write_csv("eswa_real_extension3_sapt_real_dataset_summary.csv", summary_rows)
    return summary_rows, detail_rows


def run_real_power():
    rows = []
    cache = {}
    for name in DATASETS:
        df, full_rows = read_dataset(name, max_rows=1000)
        profile = profile_dataframe(df)
        candidates = [rule for rule in generate_rules(df, profile) if rule.get("rule_type") in SINGLE_COLUMN_TYPES]
        for rule in candidates:
            observed = float(evaluate_rule(rule, df))
            key80 = round(observed, 4), 0.80
            key90 = round(observed, 4), 0.90
            def compute(key):
                pi1, target = key
                if pi1 <= 0.95:
                    return {"n": None, "cutoff": None, "power": None}
                if key not in cache:
                    cache[key] = minimum_n_for_power(pi0=0.95, pi1=pi1, alpha=0.05, target_power=target)
                return cache[key]
            r80 = compute(key80)
            r90 = compute(key90)
            rows.append({
                "dataset": name,
                "full_rows": int(full_rows),
                "evaluated_rows": int(len(df)),
                "rule_id": rule["rule_id"],
                "rule_type": rule["rule_type"],
                "rule_label": rule_label(rule),
                "observed_satisfaction_rate": observed,
                "recommended_n_80_power": r80["n"],
                "recommended_n_90_power": r90["n"],
                "has_enough_rows_for_80_power": bool(r80["n"] is not None and full_rows >= r80["n"]),
                "has_enough_rows_for_90_power": bool(r90["n"] is not None and full_rows >= r90["n"]),
            })
    write_csv("eswa_real_extension4_power_real_dataset_recommendations.csv", rows)

    eligible = [row for row in rows if row["recommended_n_80_power"] is not None]
    nonperfect = [
        row for row in eligible
        if 0.95 < float(row["observed_satisfaction_rate"]) < 0.999999
    ]
    perfect = [
        row for row in eligible
        if float(row["observed_satisfaction_rate"]) >= 0.999999
    ]
    selected = nonperfect[:30]
    seen_datasets = {row["dataset"] for row in selected}
    for row in perfect:
        if len(selected) >= 30:
            break
        if row["dataset"] not in seen_datasets:
            selected.append(row)
            seen_datasets.add(row["dataset"])
    sim_rows = []
    for idx, row in enumerate(selected):
        for target, field in [(0.80, "recommended_n_80_power"), (0.90, "recommended_n_90_power")]:
            n = row[field]
            if n is None:
                continue
            result = minimum_n_for_power(
                pi0=0.95,
                pi1=round(float(row["observed_satisfaction_rate"]), 4),
                alpha=0.05,
                target_power=target,
            )
            empirical = empirical_power_simulation(result["n"], result["cutoff"], result["pi1"], simulations=20000, seed=7000 + idx)
            sim_rows.append({
                "dataset": row["dataset"],
                "rule_id": row["rule_id"],
                "observed_satisfaction_rate": row["observed_satisfaction_rate"],
                "target_power": target,
                "recommended_n": result["n"],
                "analytic_power": result["power"],
                "empirical_power_20000_simulations": empirical,
                "absolute_simulation_error": abs(empirical - result["power"]),
            })
    write_csv("eswa_real_extension4_power_real_dataset_monte_carlo.csv", sim_rows)

    dataset_rows = []
    for dataset, group in pd.DataFrame(rows).groupby("dataset"):
        dataset_rows.append({
            "dataset": dataset,
            "single_column_rules": int(len(group)),
            "full_rows": int(group["full_rows"].iloc[0]),
            "rules_with_recommendable_80_power": int(group["recommended_n_80_power"].notna().sum()),
            "rules_with_recommendable_90_power": int(group["recommended_n_90_power"].notna().sum()),
            "rules_enough_for_80_power": int(group["has_enough_rows_for_80_power"].sum()),
            "rules_enough_for_90_power": int(group["has_enough_rows_for_90_power"].sum()),
            "median_recommended_n_80_power": float(group["recommended_n_80_power"].dropna().median()) if group["recommended_n_80_power"].notna().any() else np.nan,
            "median_recommended_n_90_power": float(group["recommended_n_90_power"].dropna().median()) if group["recommended_n_90_power"].notna().any() else np.nan,
        })
    write_csv("eswa_real_extension4_power_real_dataset_summary.csv", dataset_rows)
    return rows, dataset_rows, sim_rows


def write_summary_and_provenance(ses_cv, ses_real, sapt_summary, power_summary, power_sim):
    ses_auc = [row["ses_auc"] for row in ses_cv]
    raw_auc = [row["raw_confidence_auc"] for row in ses_cv]
    sapt_total_candidates = int(sum(row["cross_column_candidates_tested"] for row in sapt_summary))
    sapt_total_mismatches = int(sum(row["decision_mismatches"] for row in sapt_summary))
    sapt_used_weighted = sum(row["mean_b_used"] * row["cross_column_candidates_tested"] for row in sapt_summary)
    power_df = pd.DataFrame(power_summary)
    sim_errors = [row["absolute_simulation_error"] for row in power_sim]
    summary = {
        "extension_2_real_controlled_ses": {
            "folds": len(ses_cv),
            "selected_n0_values": sorted(set(int(row["selected_n0"]) for row in ses_cv)),
            "mean_ses_auc": float(np.mean(ses_auc)),
            "std_ses_auc": float(np.std(ses_auc, ddof=1)),
            "mean_raw_confidence_auc": float(np.mean(raw_auc)),
            "std_raw_confidence_auc": float(np.std(raw_auc, ddof=1)),
            "real_datasets_checked": len(ses_real),
            "total_accepted_rules_scored": int(sum(row["accepted_rules"] for row in ses_real)),
        },
        "extension_3_real_sapt": {
            "datasets_checked": len(sapt_summary),
            "cross_column_candidates_tested": sapt_total_candidates,
            "decision_mismatches": sapt_total_mismatches,
            "overall_mismatch_rate": float(sapt_total_mismatches / max(sapt_total_candidates, 1)),
            "overall_mean_b_used": float(sapt_used_weighted / max(sapt_total_candidates, 1)),
            "fixed_budget": 200,
            "overall_mean_permutation_saving": float(1.0 - (sapt_used_weighted / max(sapt_total_candidates, 1)) / 200),
        },
        "extension_4_real_power": {
            "datasets_checked": int(power_df["dataset"].nunique()) if not power_df.empty else 0,
            "total_single_column_rules": int(power_df["single_column_rules"].sum()) if not power_df.empty else 0,
            "rules_enough_for_80_power": int(power_df["rules_enough_for_80_power"].sum()) if not power_df.empty else 0,
            "rules_enough_for_90_power": int(power_df["rules_enough_for_90_power"].sum()) if not power_df.empty else 0,
            "monte_carlo_cases": len(power_sim),
            "max_absolute_simulation_error": float(max(sim_errors)) if sim_errors else 0.0,
            "mean_absolute_simulation_error": float(np.mean(sim_errors)) if sim_errors else 0.0,
        },
        "source_files": {
            "ses_controlled_cv": "eswa_real_extension2_ses_controlled_cv.csv",
            "ses_real_dataset_summary": "eswa_real_extension2_ses_real_dataset_summary.csv",
            "sapt_real_dataset_summary": "eswa_real_extension3_sapt_real_dataset_summary.csv",
            "power_real_dataset_summary": "eswa_real_extension4_power_real_dataset_summary.csv",
            "power_real_dataset_monte_carlo": "eswa_real_extension4_power_real_dataset_monte_carlo.csv",
        },
    }
    with open(os.path.join(RESULT_DIR, "eswa_real_data_extension_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    provenance = {
        "command": "python experiments/real_data_extension_integration.py",
        "working_directory": "Expert Systems with Applications/03_Code_Experiments",
        "outputs": summary["source_files"],
        "notes": [
            "SES is recalibrated on the existing controlled benchmark scenarios over the same 10 seeds used for repeated-seed robustness.",
            "SES is also applied to accepted SmallDQ-FDR rules from all 18 real datasets using evaluated samples capped at 1000 rows.",
            "SAPT audits every generated cross-column candidate over all 18 real datasets against a fixed 200-permutation reference under the same alpha/m threshold.",
            "Power recommendations are computed for generated single-column rules over all 18 real datasets using observed satisfaction rates as pi1.",
            "APB and Grouped FDR existing real-18-dataset outputs are not modified by this script.",
        ],
    }
    with open(os.path.join(RESULT_DIR, "eswa_real_data_extension_provenance.json"), "w", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2)
    return summary


def main():
    ensure_result_dir()
    ses_cv, _ = run_real_controlled_ses()
    selected_n0 = int(round(np.median([row["selected_n0"] for row in ses_cv])))
    ses_real, _ = run_real_dataset_ses(selected_n0)
    sapt_summary, _ = run_real_sapt()
    _, power_summary, power_sim = run_real_power()
    summary = write_summary_and_provenance(ses_cv, ses_real, sapt_summary, power_summary, power_sim)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
