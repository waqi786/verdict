import os
import sys
import time
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.experiment_runner import load_ground_truth, run_small_dq, score_rules
from src.utils import load_all_datasets


EXPANDED_DATASETS = [
    "california_housing",
    "covertype",
    "bank_marketing",
    "bike_sharing_hour",
    "online_shoppers",
    "mushroom",
]


def evaluation_sample(name, df):
    if name == "covertype":
        return df.sample(n=100000, random_state=2026)
    return df


def summarize_rules(accepted, rejected, candidates, elapsed, df, sample):
    confidence = [rule.get("confidence_score", 0.0) for rule in accepted]
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "evaluated_rows": int(len(sample)),
        "candidate_rules": int(len(candidates)),
        "accepted_rules": int(len(accepted)),
        "rejected_rules": int(len(rejected)),
        "rejection_rate": len(rejected) / max(len(candidates), 1),
        "mean_confidence": float(sum(confidence) / len(confidence)) if confidence else 0.0,
        "latency_seconds": float(elapsed),
    }


def run_expanded_dataset_probe(output_dir):
    datasets = load_all_datasets()
    rows = []
    for name in EXPANDED_DATASETS:
        df = datasets[name]
        sample = evaluation_sample(name, df)
        truth = load_ground_truth(name)
        started = time.perf_counter()
        accepted, rejected, candidates = run_small_dq(sample, n_permutations=10, alpha=0.05)
        elapsed = time.perf_counter() - started
        precision, recall, f1, fpr, tp, fp, fn = score_rules(accepted, truth)
        row = {"dataset": name}
        row.update(summarize_rules(accepted, rejected, candidates, elapsed, df, sample))
        row.update({
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate": fpr,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
        })
        rows.append(row)
    result = pd.DataFrame(rows)
    os.makedirs(output_dir, exist_ok=True)
    result.to_csv(os.path.join(output_dir, "expanded_dataset_probe.csv"), index=False)
    return result


def run_covertype_scale_gating(output_dir):
    df = load_all_datasets()["covertype"]
    rows = []
    for size in [1000, 10000, 100000]:
        sample = df.sample(n=size, random_state=1000 + size)
        started = time.perf_counter()
        accepted, rejected, candidates = run_small_dq(sample, n_permutations=10, alpha=0.05)
        elapsed = time.perf_counter() - started
        rows.append({
            "dataset": "covertype",
            "full_rows": int(len(df)),
            "evaluated_rows": int(size),
            "columns": int(df.shape[1]),
            "candidate_rules": int(len(candidates)),
            "accepted_rules": int(len(accepted)),
            "rejected_rules": int(len(rejected)),
            "rejection_rate": len(rejected) / max(len(candidates), 1),
            "mean_confidence": float(sum(rule.get("confidence_score", 0.0) for rule in accepted) / len(accepted)) if accepted else 0.0,
            "latency_seconds": float(elapsed),
        })
    result = pd.DataFrame(rows)
    os.makedirs(output_dir, exist_ok=True)
    result.to_csv(os.path.join(output_dir, "covertype_scale_gating.csv"), index=False)
    return result


if __name__ == "__main__":
    project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    output_dir = os.path.join(project_dir, "results")
    print(run_expanded_dataset_probe(output_dir).to_string(index=False))
    print(run_covertype_scale_gating(output_dir).to_string(index=False))
