import os
import sys
import time
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.profiler import profile_dataframe
from src.rule_generator import generate_rules
from src.statistical_validator import validate_all_rules
from src.imputation_discount import apply_imputation_discount
from src.output_formatter import generate_outputs
from src.utils import save_dataset_files
from experiments.ground_truth_builder import write_ground_truth
from experiments.baselines.fd_discovery_baseline import run_fd_discovery_baseline
from experiments.baselines.heuristic_baseline import run_heuristic_baseline
from experiments.baselines.tane_baseline import run_tane_baseline
from experiments.baselines.cords_baseline import run_cords_baseline


COLORS = {
    "orange": "#FF8C00",
    "blue": "#1E90FF",
    "green": "#32CD32",
    "red": "#FF4500",
    "purple": "#9370DB"
}


def table_path(output_dir, filename):
    return os.path.join(output_dir, filename)


def plot_path(filename):
    project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    figures_dir = os.path.join(project_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)
    return os.path.join(figures_dir, filename)


def run_small_dq(df, n_permutations=50, alpha=0.05, multiple_testing="fdr_bh"):
    profile = profile_dataframe(df)
    candidates = generate_rules(df, profile)
    results = validate_all_rules(candidates, df, n_permutations=n_permutations, alpha=alpha, multiple_testing=multiple_testing)
    accepted = apply_imputation_discount(results["accepted_rules"], df)
    return accepted, results["rejected_rules"], candidates


def ground_truth_path(dataset_name):
    names = {
        "iris": "iris_ground_truth.json",
        "wine": "wine_ground_truth.json",
        "heart_disease": "heart_ground_truth.json",
        "titanic": "titanic_ground_truth.json",
        "abalone": "abalone_ground_truth.json",
        "breast_cancer": "breast_cancer_ground_truth.json",
        "diabetes": "diabetes_ground_truth.json",
        "digits": "digits_ground_truth.json",
        "linnerud": "linnerud_ground_truth.json",
        "german_credit": "german_credit_ground_truth.json",
        "adult_census": "adult_census_ground_truth.json",
        "air_quality": "air_quality_ground_truth.json",
        "california_housing": "california_housing_ground_truth.json",
        "covertype": "covertype_ground_truth.json",
        "bank_marketing": "bank_marketing_ground_truth.json",
        "bike_sharing_hour": "bike_sharing_hour_ground_truth.json",
        "online_shoppers": "online_shoppers_ground_truth.json",
        "mushroom": "mushroom_ground_truth.json"
    }
    return os.path.join(os.path.dirname(__file__), "ground_truth", names[dataset_name])


def load_ground_truth(dataset_name):
    with open(ground_truth_path(dataset_name), "r", encoding="utf-8") as file:
        payload = json.load(file)
    return [rule for rule in payload["rules"] if rule.get("valid", True)]


def rule_key(rule):
    rule_type = rule.get("rule_type")
    if rule_type == "approximate_ratio":
        return ("correlation", tuple(sorted(rule.get("columns", []))))
    if rule_type == "correlation":
        return ("correlation", tuple(sorted(rule.get("columns", []))))
    if rule_type in ["ordered_columns", "sum_approx", "conditional"]:
        return (rule_type, tuple(rule.get("columns", [])))
    if "column" in rule:
        return (rule_type, rule.get("column"))
    return (rule_type, tuple(rule.get("columns", [])))


def score_rules(rules, truth_rules):
    truth = set(rule_key(rule) for rule in truth_rules)
    predicted = set(rule_key(rule) for rule in rules)
    tp = len(predicted.intersection(truth))
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    fpr = fp / max(len(predicted), 1)
    return precision, recall, f1, fpr, tp, fp, fn


def rule_family(rule):
    rule_type = rule.get("rule_type")
    if rule_type in ["range", "not_null", "unique", "type", "positive"]:
        return "single_column"
    if rule_type in ["regex", "conditional"]:
        return "semantic_or_conditional"
    if rule_type in ["correlation", "functional_dependency", "temporal_order", "ordered_columns", "sum_approx", "approximate_ratio"]:
        return "cross_column"
    return "other"


def experiment_precision_recall(datasets, output_dir):
    rows = []
    for name, df in datasets.items():
        truth = load_ground_truth(name)
        small_rules, rejected, candidates = run_small_dq(df, n_permutations=30, alpha=0.05)
        heuristic_rules = run_heuristic_baseline(df)
        tane_rules = run_tane_baseline(df)
        cords_rules = run_cords_baseline(df)
        methods = [
            ("SmallDQ-FDR", small_rules, "single-column + cross-column + semantic + imputation-aware + BH-FDR", "CPU", "0.0", "seconds"),
            ("Heuristic Baseline", heuristic_rules, "single-column only", "CPU", "0.0", "seconds"),
            ("TANE Exact FD Baseline", tane_rules, "functional dependencies only; local levelwise implementation", "CPU", "0.0", "seconds"),
            ("CORDS-Style Baseline", cords_rules, "sampled chi-square correlations + soft FDs", "CPU", "0.0", "seconds")
        ]
        for method, rules, coverage, hardware, cost, runtime in methods:
            precision, recall, f1, fpr, tp, fp, fn = score_rules(rules, truth)
            rows.append({
                "dataset": name,
                "method": method,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "false_positive_rate": fpr,
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "coverage": coverage,
                "hardware": hardware,
                "cost": cost,
                "runtime": runtime
            })
    result = pd.DataFrame(rows)
    result.to_csv(table_path(output_dir, "precision_recall.csv"), index=False)
    return result


def experiment_rule_type_breakdown(datasets, output_dir):
    rows = []
    families = ["single_column", "cross_column", "semantic_or_conditional"]
    for name, df in datasets.items():
        truth = load_ground_truth(name)
        small_rules, rejected, candidates = run_small_dq(df, n_permutations=30, alpha=0.05)
        methods = [
            ("SmallDQ-FDR", small_rules),
            ("Heuristic Baseline", run_heuristic_baseline(df)),
            ("TANE Exact FD Baseline", run_tane_baseline(df)),
            ("CORDS-Style Baseline", run_cords_baseline(df)),
        ]
        for family in families:
            family_truth = [rule for rule in truth if rule_family(rule) == family]
            if not family_truth:
                continue
            for method, rules in methods:
                family_rules = [rule for rule in rules if rule_family(rule) == family]
                precision, recall, f1, fpr, tp, fp, fn = score_rules(family_rules, family_truth)
                rows.append({
                    "dataset": name,
                    "rule_family": family,
                    "method": method,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "false_positive_rate": fpr,
                    "true_positive": tp,
                    "false_positive": fp,
                    "false_negative": fn,
                    "predicted_rules": len(family_rules),
                    "truth_rules": len(family_truth)
                })
    result = pd.DataFrame(rows)
    result.to_csv(table_path(output_dir, "rule_type_breakdown.csv"), index=False)
    return result


def experiment_sample_size(datasets, output_dir):
    rows = []
    sizes = [50, 100, 200, 500, 1000]
    for name, df in datasets.items():
        truth = load_ground_truth(name)
        for size in sizes:
            sample = df.sample(min(size, len(df)), random_state=size)
            small_rules, rejected, candidates = run_small_dq(sample, n_permutations=20, alpha=0.05)
            precision, recall, f1, fpr, tp, fp, fn = score_rules(small_rules, truth)
            rows.append({
                "dataset": name,
                "sample_size": len(sample),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "false_positive_rate": fpr,
                "rejection_rate": len(rejected) / max(len(candidates), 1)
            })
    result = pd.DataFrame(rows)
    result.to_csv(table_path(output_dir, "sample_size_results.csv"), index=False)
    plt.figure(figsize=(8, 5))
    colors = [COLORS["orange"], COLORS["blue"], COLORS["green"], COLORS["red"], COLORS["purple"]]
    for color, (name, group) in zip(colors, result.groupby("dataset")):
        plt.plot(group["sample_size"], group["false_positive_rate"], marker="o", color=color, label=name)
    plt.xlabel("Sample size")
    plt.ylabel("False-positive rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path("fpr_vs_sample_size.png"), dpi=150)
    plt.close()
    plt.figure(figsize=(8, 5))
    for color, (name, group) in zip(colors, result.groupby("dataset")):
        plt.plot(group["sample_size"], group["rejection_rate"], marker="o", color=color, label=name)
    plt.xlabel("Sample size")
    plt.ylabel("Rejection rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path("rejection_rate_calibration.png"), dpi=150)
    plt.close()
    return result


def experiment_latency(datasets, output_dir):
    rows = []
    for name, df in datasets.items():
        start = time.time()
        small_rules, rejected, candidates = run_small_dq(df, n_permutations=20, alpha=0.05)
        small_time = time.time() - start
        start = time.time()
        heuristic_rules = run_heuristic_baseline(df)
        heuristic_time = time.time() - start
        start = time.time()
        fd_rules = run_fd_discovery_baseline(df)
        fd_time = time.time() - start
        start = time.time()
        tane_rules = run_tane_baseline(df)
        tane_time = time.time() - start
        start = time.time()
        cords_rules = run_cords_baseline(df)
        cords_time = time.time() - start
        rows.append({"dataset": name, "method": "SmallDQ-FDR", "runtime_seconds": small_time, "cost": "0.0", "hardware": "CPU", "coverage": "single-column + cross-column + semantic + imputation-aware + BH-FDR"})
        rows.append({"dataset": name, "method": "Heuristic Baseline", "runtime_seconds": heuristic_time, "cost": "0.0", "hardware": "CPU", "coverage": "single-column only"})
        rows.append({"dataset": name, "method": "FD Discovery Baseline", "runtime_seconds": fd_time, "cost": "0.0", "hardware": "CPU", "coverage": "functional dependencies only"})
        rows.append({"dataset": name, "method": "TANE Exact FD Baseline", "runtime_seconds": tane_time, "cost": "0.0", "hardware": "CPU", "coverage": "functional dependencies only; local levelwise implementation"})
        rows.append({"dataset": name, "method": "CORDS-Style Baseline", "runtime_seconds": cords_time, "cost": "0.0", "hardware": "CPU", "coverage": "sampled chi-square correlations + soft FDs"})
    result = pd.DataFrame(rows)
    result.to_csv(table_path(output_dir, "latency_cost.csv"), index=False)
    return result


def experiment_ablation(datasets, output_dir):
    rows = []
    for name, df in datasets.items():
        truth = load_ground_truth(name)
        profile = profile_dataframe(df)
        candidates = generate_rules(df, profile)
        calibrated = validate_all_rules(candidates, df, n_permutations=20, alpha=0.05, multiple_testing="fdr_bh")
        raw_calibrated = validate_all_rules(candidates, df, n_permutations=20, alpha=0.05, multiple_testing="none")
        variants = [
            ("full_fdr_plus_imputation", apply_imputation_discount(calibrated["accepted_rules"], df)),
            ("no_imputation_discount", calibrated["accepted_rules"]),
            ("raw_p_no_fdr", apply_imputation_discount(raw_calibrated["accepted_rules"], df)),
            ("no_statistical_validation", candidates),
        ]
        for variant, rules in variants:
            precision, recall, f1, fpr, tp, fp, fn = score_rules(rules, truth)
            rows.append({
                "dataset": name,
                "variant": variant,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "false_positive_rate": fpr,
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "rule_count": len(rules)
            })
    result = pd.DataFrame(rows)
    result.to_csv(table_path(output_dir, "ablation.csv"), index=False)
    return result


def experiment_precision_recall_tradeoff(datasets, output_dir):
    rows = []
    thresholds = [0.01, 0.05, 0.10, 0.20]
    for alpha in thresholds:
        for name, df in datasets.items():
            truth = load_ground_truth(name)
            small_rules, rejected, candidates = run_small_dq(df, n_permutations=20, alpha=alpha)
            precision, recall, f1, fpr, tp, fp, fn = score_rules(small_rules, truth)
            rows.append({
                "dataset": name,
                "alpha": alpha,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "accepted_rules": len(small_rules),
                "rejected_rules": len(rejected)
            })
    result = pd.DataFrame(rows)
    result.to_csv(table_path(output_dir, "precision_recall_tradeoff.csv"), index=False)
    summary = result.groupby("alpha")[["precision", "recall", "f1"]].mean().reset_index()
    plt.figure(figsize=(8, 5))
    plt.plot(summary["alpha"], summary["precision"], marker="o", color=COLORS["orange"], label="Precision")
    plt.plot(summary["alpha"], summary["recall"], marker="o", color=COLORS["blue"], label="Recall")
    plt.plot(summary["alpha"], summary["f1"], marker="o", color=COLORS["green"], label="F1")
    plt.xlabel("Significance threshold")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path("precision_recall_tradeoff.png"), dpi=150)
    plt.close()
    return result


def experiment_imputation_missingness(datasets, output_dir):
    source = datasets["iris"].copy()
    numeric_cols = [col for col in source.columns if col != "target"]
    rows = []
    rng = np.random.default_rng(2026)
    for missingness in [0.0, 0.10, 0.30, 0.50]:
        df = source.copy()
        if missingness > 0:
            for col in numeric_cols:
                mask = rng.random(len(df)) < missingness
                df.loc[mask, col] = np.nan
        profile = profile_dataframe(df)
        candidates = generate_rules(df, profile)
        validated = validate_all_rules(candidates, df, n_permutations=20, alpha=0.05, multiple_testing="fdr_bh")
        accepted = validated["accepted_rules"]
        discounted = apply_imputation_discount(accepted, df)
        rows.append({
            "dataset": "iris_controlled_missingness",
            "missingness_rate": missingness,
            "accepted_rules": len(discounted),
            "discounted_rules": sum(1 for rule in discounted if rule.get("imputation_discount_applied")),
            "mean_original_confidence": float(np.mean([rule.get("original_confidence_score", rule.get("confidence_score", 0)) for rule in discounted])) if discounted else 0.0,
            "mean_discounted_confidence": float(np.mean([rule.get("confidence_score", 0) for rule in discounted])) if discounted else 0.0
        })
    result = pd.DataFrame(rows)
    result.to_csv(table_path(output_dir, "imputation_missingness.csv"), index=False)
    plt.figure(figsize=(8, 5))
    plt.plot(result["missingness_rate"] * 100, result["mean_discounted_confidence"], marker="o", color=COLORS["blue"], label="Discounted confidence")
    plt.plot(result["missingness_rate"] * 100, result["mean_original_confidence"], marker="o", color=COLORS["orange"], label="Original confidence")
    plt.xlabel("Injected missingness (%)")
    plt.ylabel("Mean confidence")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path("imputation_missingness.png"), dpi=150)
    plt.close()
    return result


def make_synthetic_fd_dataset(n, random_state=42, noise_rate=0.0):
    rng = np.random.default_rng(random_state)
    a_values = rng.integers(0, 2, size=n)
    mapping = {0: 1, 1: 4}
    b_values = np.array([mapping[value] for value in a_values])
    if noise_rate > 0:
        noise_mask = rng.random(n) < noise_rate
        b_values[noise_mask] = np.where(b_values[noise_mask] == 1, 4, 1)
    c_values = rng.integers(0, 10, size=n)
    noise = rng.normal(0, 1, size=n)
    return pd.DataFrame({"A": a_values, "B": b_values, "C": c_values, "noise": noise})


def experiment_synthetic_fd_sweep(output_dir):
    rows = []
    truth = [
        {
            "rule_id": "synthetic_fd_A_to_B",
            "rule_type": "functional_dependency",
            "columns": ["A", "B"],
            "params": {"lhs": ["A"], "rhs": "B"},
            "valid": True
        },
        {
            "rule_id": "synthetic_fd_B_to_A",
            "rule_type": "functional_dependency",
            "columns": ["B", "A"],
            "params": {"lhs": ["B"], "rhs": "A"},
            "valid": True
        }
    ]
    for sample_size in [20, 30, 50, 100, 200, 500]:
        df = make_synthetic_fd_dataset(sample_size, random_state=1000 + sample_size)
        methods = {
            "SmallDQ-FDR": run_small_dq(df, n_permutations=200, alpha=0.05)[0],
            "TANE Exact FD Baseline": run_tane_baseline(df),
            "CORDS-Style Baseline": run_cords_baseline(df),
            "Heuristic Baseline": run_heuristic_baseline(df),
        }
        for method, rules in methods.items():
            fd_rules = [rule for rule in rules if rule.get("rule_type") == "functional_dependency"]
            precision, recall, f1, fpr, tp, fp, fn = score_rules(fd_rules, truth)
            rows.append({
                "dataset": "synthetic_fd_A_to_B",
                "sample_size": sample_size,
                "method": method,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "false_positive_rate": fpr,
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "rule_count": len(fd_rules)
            })
    result = pd.DataFrame(rows)
    result.to_csv(table_path(output_dir, "synthetic_fd_sweep.csv"), index=False)
    return result


def experiment_adversarial_noise_fd(output_dir):
    rows = []
    for sample_size in [20, 50, 100, 500]:
        for noise_rate in [0.00, 0.05, 0.10]:
            df = make_synthetic_fd_dataset(sample_size, random_state=3000 + sample_size, noise_rate=noise_rate)
            accepted, rejected, candidates = run_small_dq(df, n_permutations=200, alpha=0.05)
            candidate_fd = [rule for rule in candidates if rule.get("rule_type") == "functional_dependency" and rule.get("columns") in [["A", "B"], ["B", "A"]]]
            accepted_fd = [rule for rule in accepted if rule.get("rule_type") == "functional_dependency" and rule.get("columns") in [["A", "B"], ["B", "A"]]]
            rejected_fd = [rule for rule in rejected if rule.get("rule_type") == "functional_dependency" and rule.get("columns") in [["A", "B"], ["B", "A"]]]
            rows.append({
                "dataset": "synthetic_fd_noise",
                "sample_size": sample_size,
                "noise_rate": noise_rate,
                "candidate_true_fd_rules": len(candidate_fd),
                "accepted_true_fd_rules": len(accepted_fd),
                "rejected_true_fd_rules": len(rejected_fd),
                "accepted_any_fd_rules": sum(1 for rule in accepted if rule.get("rule_type") == "functional_dependency"),
                "mean_fd_statistic": float(np.mean([rule.get("observed_statistic", 0.0) for rule in accepted_fd + rejected_fd])) if accepted_fd or rejected_fd else 0.0
            })
    result = pd.DataFrame(rows)
    result.to_csv(table_path(output_dir, "adversarial_noise_fd.csv"), index=False)
    return result


def run_all_experiments():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    project_dir = os.path.abspath(os.path.join(base_dir, ".."))
    output_dir = os.path.join(project_dir, "results")
    os.makedirs(output_dir, exist_ok=True)
    datasets = save_dataset_files(os.path.join(base_dir, "experiments", "datasets"))
    write_ground_truth()
    precision = experiment_precision_recall(datasets, output_dir)
    rule_type = experiment_rule_type_breakdown(datasets, output_dir)
    sample_size = experiment_sample_size(datasets, output_dir)
    latency = experiment_latency(datasets, output_dir)
    ablation = experiment_ablation(datasets, output_dir)
    tradeoff = experiment_precision_recall_tradeoff(datasets, output_dir)
    imputation = experiment_imputation_missingness(datasets, output_dir)
    synthetic_fd = experiment_synthetic_fd_sweep(output_dir)
    adversarial_noise = experiment_adversarial_noise_fd(output_dir)
    first_name = list(datasets.keys())[0]
    accepted, rejected, candidates = run_small_dq(datasets[first_name], n_permutations=50, alpha=0.05)
    generate_outputs(accepted, rejected, os.path.join(base_dir, "output"))
    return {"precision": precision, "rule_type": rule_type, "sample_size": sample_size, "latency": latency, "ablation": ablation, "tradeoff": tradeoff, "imputation": imputation, "synthetic_fd": synthetic_fd, "adversarial_noise": adversarial_noise}


if __name__ == "__main__":
    results = run_all_experiments()
    for name, table in results.items():
        print(name)
        print(table.head())
