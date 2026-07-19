import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import great_expectations as gx
from great_expectations import expectations as gxe

from experiments.experiment_runner import load_ground_truth, score_rules


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATASET_DIR = os.path.join(PROJECT_DIR, "code", "experiments", "datasets")
RESULT_DIR = os.path.join(PROJECT_DIR, "results")

CORE_DATASETS = [
    "iris",
    "wine",
    "heart_disease",
    "titanic",
    "abalone",
    "breast_cancer",
    "diabetes",
    "digits",
    "linnerud",
    "german_credit",
    "adult_census",
    "air_quality",
]


def make_batch(df):
    context = gx.get_context(mode="ephemeral")
    datasource = context.data_sources.add_pandas("pandas")
    asset = datasource.add_dataframe_asset(name="asset")
    batch_definition = asset.add_batch_definition_whole_dataframe("batch")
    return batch_definition.get_batch(batch_parameters={"dataframe": df})


def numeric_columns(df):
    return df.select_dtypes(include=[np.number]).columns.tolist()


def gx_validate(batch, expectation):
    try:
        result = batch.validate(expectation)
        return bool(result.success)
    except Exception:
        return False


def profile_expectations_with_gx(df):
    batch = make_batch(df)
    accepted = []
    tested = 0

    for column in df.columns:
        series = df[column]
        clean = series.dropna()
        null_rate = float(series.isna().mean())
        unique_count = int(clean.nunique())
        clean_count = int(len(clean))

        if null_rate < 0.05:
            tested += 1
            expectation = gxe.ExpectColumnValuesToNotBeNull(column=column)
            if gx_validate(batch, expectation):
                accepted.append({
                    "rule_id": f"gx_not_null_{column}",
                    "rule_type": "not_null",
                    "column": column,
                    "params": {},
                    "rule_text": f"{column} should not be null",
                })

        if clean_count > 0 and unique_count == clean_count:
            tested += 1
            expectation = gxe.ExpectColumnValuesToBeUnique(column=column)
            if gx_validate(batch, expectation):
                accepted.append({
                    "rule_id": f"gx_unique_{column}",
                    "rule_type": "unique",
                    "column": column,
                    "params": {},
                    "rule_text": f"{column} values should be unique",
                })

        if pd.api.types.is_numeric_dtype(series) and clean_count > 0:
            low = float(clean.min())
            high = float(clean.max())
            tested += 1
            expectation = gxe.ExpectColumnValuesToBeBetween(
                column=column,
                min_value=low,
                max_value=high,
                mostly=1.0,
            )
            if gx_validate(batch, expectation):
                accepted.append({
                    "rule_id": f"gx_range_{column}",
                    "rule_type": "range",
                    "column": column,
                    "params": {"min": low, "max": high},
                    "rule_text": f"{column} should be between {low} and {high}",
                })

            if low >= 0 and str(column).lower() in ["fare", "price", "cost"]:
                tested += 1
                expectation = gxe.ExpectColumnMinToBeBetween(
                    column=column,
                    min_value=0,
                    max_value=None,
                )
                if gx_validate(batch, expectation):
                    accepted.append({
                        "rule_id": f"gx_positive_{column}",
                        "rule_type": "positive",
                        "column": column,
                        "params": {"min": 0},
                        "rule_text": f"{column} should be non-negative",
                    })

    return accepted, tested


def run_great_expectations_baseline():
    os.makedirs(RESULT_DIR, exist_ok=True)
    rows = []
    for dataset in CORE_DATASETS:
        path = os.path.join(DATASET_DIR, f"{dataset}.csv")
        df = pd.read_csv(path)
        start = time.time()
        rules, tested = profile_expectations_with_gx(df)
        latency = time.time() - start
        truth = load_ground_truth(dataset)
        precision, recall, f1, fpr, tp, fp, fn = score_rules(rules, truth)
        rows.append({
            "dataset": dataset,
            "method": "Great Expectations official engine",
            "version": gx.__version__,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate": fpr,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "accepted_rules": len(rules),
            "tested_expectations": tested,
            "coverage": "profile-derived single-column expectations validated by official GX engine",
            "hardware": "CPU",
            "cost": 0.0,
            "latency_seconds": latency,
        })
    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(RESULT_DIR, "great_expectations_baseline.csv"), index=False)
    return result


if __name__ == "__main__":
    print(run_great_expectations_baseline().to_string(index=False))
