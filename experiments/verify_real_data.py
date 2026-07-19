import os
import sys
import json
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import (
    DATASET_SOURCES,
    load_breast_cancer_dataset,
    load_diabetes_dataset,
    load_digits_dataset,
    load_german_credit_dataset,
    load_iris_dataset,
    load_linnerud_dataset,
    load_wine_dataset,
    load_adult_census_dataset,
    load_air_quality_dataset,
    load_bank_marketing_dataset,
    load_bike_sharing_hour_dataset,
    load_california_housing_dataset,
    load_covertype_dataset,
    load_mushroom_dataset,
    load_online_shoppers_dataset,
)


def load_remote_dataset(name):
    if name == "iris":
        return load_iris_dataset()
    if name == "wine":
        return load_wine_dataset()
    if name == "breast_cancer":
        return load_breast_cancer_dataset()
    if name == "diabetes":
        return load_diabetes_dataset()
    if name == "digits":
        return load_digits_dataset()
    if name == "linnerud":
        return load_linnerud_dataset()
    if name == "german_credit":
        return load_german_credit_dataset()
    if name == "adult_census":
        return load_adult_census_dataset()
    if name == "air_quality":
        return load_air_quality_dataset()
    if name == "california_housing":
        return load_california_housing_dataset()
    if name == "covertype":
        return load_covertype_dataset()
    if name == "bank_marketing":
        return load_bank_marketing_dataset()
    if name == "bike_sharing_hour":
        return load_bike_sharing_hour_dataset()
    if name == "online_shoppers":
        return load_online_shoppers_dataset()
    if name == "mushroom":
        return load_mushroom_dataset()
    if name == "heart_disease":
        columns = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
        return pd.read_csv(DATASET_SOURCES[name]["source"], names=columns, na_values="?")
    if name == "titanic":
        return pd.read_csv(DATASET_SOURCES[name]["source"])
    if name == "abalone":
        columns = ["sex", "length", "diameter", "height", "whole_weight", "shucked_weight", "viscera_weight", "shell_weight", "rings"]
        return pd.read_csv(DATASET_SOURCES[name]["source"], names=columns)
    raise ValueError(name)


def verify_one_dataset(name, dataset_dir):
    expected = DATASET_SOURCES[name]
    local_path = os.path.join(dataset_dir, f"{name}.csv")
    local = pd.read_csv(local_path)
    remote = load_remote_dataset(name)
    local_shape_ok = local.shape == (expected["rows"], expected["columns"])
    remote_shape_ok = remote.shape == (expected["rows"], expected["columns"])
    same_columns = list(local.columns) == list(remote.columns)
    try:
        pd.testing.assert_frame_equal(local.head(5), remote.head(5), check_dtype=False, check_exact=False, atol=1e-12, rtol=1e-12)
        same_head = True
    except AssertionError:
        same_head = False
    return {
        "source": expected["source"],
        "expected_shape": [expected["rows"], expected["columns"]],
        "local_shape": [int(local.shape[0]), int(local.shape[1])],
        "remote_shape": [int(remote.shape[0]), int(remote.shape[1])],
        "local_shape_ok": bool(local_shape_ok),
        "remote_shape_ok": bool(remote_shape_ok),
        "same_columns": bool(same_columns),
        "same_first_five_rows": bool(same_head),
        "passed": bool(local_shape_ok and remote_shape_ok and same_columns and same_head)
    }


def verify_all():
    dataset_dir = os.path.join(os.path.dirname(__file__), "datasets")
    report = {}
    for name in DATASET_SOURCES:
        print(f"Verifying {name}")
        report[name] = verify_one_dataset(name, dataset_dir)
    report_path = os.path.join(dataset_dir, "dataset_audit.json")
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    failed = [name for name, info in report.items() if not info["passed"]]
    if failed:
        raise RuntimeError(f"Dataset verification failed: {failed}")
    print(report_path)
    return report


if __name__ == "__main__":
    verify_all()
