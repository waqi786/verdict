import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.imputation_discount import apply_imputation_discount
from src.statistical_validator import validate_all_rules


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULT_DIR = os.path.join(PROJECT_DIR, "results")


def rule(rule_id, rule_type, valid, column=None, columns=None, params=None):
    payload = {
        "rule_id": rule_id,
        "rule_type": rule_type,
        "valid_by_construction": bool(valid),
        "params": params or {},
    }
    if column is not None:
        payload["column"] = column
    if columns is not None:
        payload["columns"] = columns
    return payload


def range_quality_dataset(n, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "x_unit": rng.uniform(0, 1, n),
        "amount_positive": rng.gamma(shape=2.0, scale=10.0, size=n),
        "noise_centered": rng.normal(0, 1, n),
        "noise_uniform": rng.uniform(-1, 1, n),
    })


def range_quality_rules():
    return [
        rule("rq_true_range_x", "range", True, column="x_unit", params={"min": 0.0, "max": 1.0}),
        rule("rq_true_positive_amount", "positive", True, column="amount_positive", params={"min": 0.0}),
        rule("rq_true_type_x", "type", True, column="x_unit", params={"data_type": "numeric"}),
        rule("rq_false_positive_centered", "positive", False, column="noise_centered", params={"min": 0.0}),
        rule("rq_false_narrow_noise_range", "range", False, column="noise_uniform", params={"min": -0.2, "max": 0.2}),
    ]


def functional_dependency_dataset(n, seed, noise_rate=0.0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 4, n)
    b = np.array([f"group_{value}" for value in a], dtype=object)
    c = rng.integers(0, 7, n)
    if noise_rate > 0:
        noisy = rng.random(n) < noise_rate
        replacement = rng.integers(0, 4, noisy.sum())
        b[noisy] = np.array([f"noise_{value}" for value in replacement], dtype=object)
    return pd.DataFrame({"A": a, "B": b, "C": c})


def functional_dependency_rules():
    return [
        rule("fd_true_A_to_B", "functional_dependency", True, columns=["A", "B"], params={"lhs": ["A"], "rhs": "B"}),
        rule("fd_true_B_to_A", "functional_dependency", True, columns=["B", "A"], params={"lhs": ["B"], "rhs": "A"}),
        rule("fd_false_A_to_C", "functional_dependency", False, columns=["A", "C"], params={"lhs": ["A"], "rhs": "C"}),
        rule("fd_false_C_to_A", "functional_dependency", False, columns=["C", "A"], params={"lhs": ["C"], "rhs": "A"}),
    ]


def correlation_dataset(n, seed):
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.normal(0, 1, (n, 4)))
    x = basis[:, 0]
    y = 2.0 * x + rng.normal(0, 0.001, n)
    z = basis[:, 2]
    w = basis[:, 3]
    return pd.DataFrame({"x": x, "y": y, "z": z, "w": w})


def correlation_rules():
    return [
        rule("corr_true_x_y", "correlation", True, columns=["x", "y"], params={"expected": "strong"}),
        rule("corr_false_x_z", "correlation", False, columns=["x", "z"], params={"expected": "strong"}),
        rule("corr_false_y_w", "correlation", False, columns=["y", "w"], params={"expected": "strong"}),
        rule("corr_false_z_w", "correlation", False, columns=["z", "w"], params={"expected": "strong"}),
    ]


SCENARIOS = {
    "single_column_quality": (range_quality_dataset, range_quality_rules),
    "functional_dependency": (functional_dependency_dataset, functional_dependency_rules),
    "correlation": (correlation_dataset, correlation_rules),
}


def score_by_rule_id(accepted_rules, candidate_rules):
    truth_ids = {candidate["rule_id"] for candidate in candidate_rules if candidate["valid_by_construction"]}
    accepted_ids = {candidate["rule_id"] for candidate in accepted_rules}
    tp = len(accepted_ids & truth_ids)
    fp = len(accepted_ids - truth_ids)
    fn = len(truth_ids - accepted_ids)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    false_positive_rate = fp / max(len(accepted_ids), 1)
    return precision, recall, f1, false_positive_rate, tp, fp, fn


def evaluate_scenario(name, df, candidates, sample_size, permutations, alpha=0.05):
    validation = validate_all_rules(
        candidates,
        df,
        n_permutations=permutations,
        alpha=alpha,
        multiple_testing="fdr_bh",
    )
    accepted = apply_imputation_discount(validation["accepted_rules"], df)
    precision, recall, f1, fpr, tp, fp, fn = score_by_rule_id(accepted, candidates)
    mean_confidence = float(np.mean([item["confidence_score"] for item in accepted])) if accepted else 0.0
    return {
        "scenario": name,
        "sample_size": int(sample_size),
        "permutations": int(permutations),
        "candidate_rules": int(len(candidates)),
        "accepted_rules": int(len(accepted)),
        "rejected_rules": int(len(validation["rejected_rules"])),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(fpr),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "mean_confidence": mean_confidence,
    }


def run_controlled_ground_truth():
    rows = []
    for scenario_name, (dataset_factory, rule_factory) in SCENARIOS.items():
        for sample_size in [30, 50, 100]:
            df = dataset_factory(sample_size, seed=1000 + sample_size)
            candidates = rule_factory()
            rows.append(evaluate_scenario(scenario_name, df, candidates, sample_size, permutations=100))
    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(RESULT_DIR, "controlled_ground_truth_benchmark.csv"), index=False)
    return result


def run_permutation_sensitivity():
    rows = []
    for scenario_name in ["functional_dependency", "correlation"]:
        dataset_factory, rule_factory = SCENARIOS[scenario_name]
        for sample_size in [30, 50, 100]:
            df = dataset_factory(sample_size, seed=2000 + sample_size)
            candidates = rule_factory()
            for permutations in [30, 100, 200]:
                rows.append(evaluate_scenario(scenario_name, df, candidates, sample_size, permutations=permutations))
    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(RESULT_DIR, "permutation_sensitivity.csv"), index=False)
    return result


def run_controlled_noise_robustness():
    rows = []
    for sample_size in [50, 100]:
        for noise_rate in [0.0, 0.05, 0.10, 0.20]:
            df = functional_dependency_dataset(sample_size, seed=3000 + sample_size, noise_rate=noise_rate)
            candidates = functional_dependency_rules()
            if noise_rate > 0:
                for candidate in candidates:
                    candidate["valid_by_construction"] = False
            row = evaluate_scenario("functional_dependency_noise", df, candidates, sample_size, permutations=100)
            row["noise_rate"] = float(noise_rate)
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(RESULT_DIR, "controlled_noise_robustness.csv"), index=False)
    return result


def main():
    os.makedirs(RESULT_DIR, exist_ok=True)
    controlled = run_controlled_ground_truth()
    sensitivity = run_permutation_sensitivity()
    noise = run_controlled_noise_robustness()
    print(f"controlled_ground_truth_benchmark.csv rows={len(controlled)}")
    print(f"permutation_sensitivity.csv rows={len(sensitivity)}")
    print(f"controlled_noise_robustness.csv rows={len(noise)}")


if __name__ == "__main__":
    main()
