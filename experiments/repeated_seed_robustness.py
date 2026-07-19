import os
import sys

import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.controlled_ground_truth_benchmark import (
    SCENARIOS,
    evaluate_scenario,
)


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULT_DIR = os.path.join(PROJECT_DIR, "results")


def confidence_interval_95(series):
    values = pd.Series(series, dtype=float)
    if len(values) <= 1:
        return 0.0
    return float(1.96 * values.std(ddof=1) / (len(values) ** 0.5))


def run_repeated_seed_robustness():
    os.makedirs(RESULT_DIR, exist_ok=True)
    rows = []
    for scenario_name, (dataset_factory, rule_factory) in SCENARIOS.items():
        for sample_size in [50, 100]:
            for seed in range(10):
                df = dataset_factory(sample_size, seed=5000 + 100 * seed + sample_size)
                candidates = rule_factory()
                row = evaluate_scenario(
                    scenario_name,
                    df,
                    candidates,
                    sample_size=sample_size,
                    permutations=100,
                )
                row["seed"] = int(seed)
                rows.append(row)

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(os.path.join(RESULT_DIR, "repeated_seed_robustness_runs.csv"), index=False)

    summary_rows = []
    for (scenario, sample_size), group in per_seed.groupby(["scenario", "sample_size"]):
        summary_rows.append({
            "scenario": scenario,
            "sample_size": int(sample_size),
            "runs": int(len(group)),
            "precision_mean": float(group["precision"].mean()),
            "precision_ci95": confidence_interval_95(group["precision"]),
            "recall_mean": float(group["recall"].mean()),
            "recall_ci95": confidence_interval_95(group["recall"]),
            "f1_mean": float(group["f1"].mean()),
            "f1_ci95": confidence_interval_95(group["f1"]),
            "false_positive_rate_mean": float(group["false_positive_rate"].mean()),
            "false_positive_rate_ci95": confidence_interval_95(group["false_positive_rate"]),
            "accepted_rules_mean": float(group["accepted_rules"].mean()),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(RESULT_DIR, "repeated_seed_robustness_summary.csv"), index=False)
    return per_seed, summary


def main():
    per_seed, summary = run_repeated_seed_robustness()
    print(f"repeated_seed_robustness_runs.csv rows={len(per_seed)}")
    print(f"repeated_seed_robustness_summary.csv rows={len(summary)}")


if __name__ == "__main__":
    main()
