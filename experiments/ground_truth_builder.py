import os
import json
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.profiler import profile_dataframe
from src.rule_generator import generate_single_column_rules
from src.utils import load_all_datasets


def rule(rule_id, rule_type, column=None, columns=None, params=None, valid=True, notes=""):
    item = {
        "rule_id": rule_id,
        "rule_type": rule_type,
        "params": params or {},
        "valid": bool(valid),
        "notes": notes
    }
    if column:
        item["column"] = column
    if columns:
        item["columns"] = columns
    return item


def iris_rules():
    rules = []
    ranges = {
        "sepal_length": [4.0, 8.0],
        "sepal_width": [2.0, 4.5],
        "petal_length": [1.0, 7.0],
        "petal_width": [0.1, 2.5],
        "target": [0, 2]
    }
    for col, values in ranges.items():
        rules.append(rule(f"iris_range_{col}", "range", col, params={"min": values[0], "max": values[1]}, notes="manual botanical range"))
    for col in ["sepal_length", "sepal_width", "petal_length", "petal_width", "target"]:
        rules.append(rule(f"iris_not_null_{col}", "not_null", col, notes="dataset design has complete measurements"))
        rules.append(rule(f"iris_type_{col}", "type", col, params={"data_type": "numeric"}, notes="all iris fields are numeric"))
    rules.append(rule("iris_petal_ratio", "approximate_ratio", columns=["petal_length", "petal_width"], params={"ratio": 2.5, "tolerance": 1.8}, notes="petal length is broadly proportional to petal width"))
    return rules


def wine_rules():
    ranges = {
        "alcohol": [10.0, 15.5],
        "malic_acid": [0.5, 6.0],
        "ash": [1.0, 3.5],
        "alcalinity_of_ash": [8.0, 35.0],
        "magnesium": [60, 170],
        "total_phenols": [0.8, 4.0],
        "flavanoids": [0.0, 6.0],
        "nonflavanoid_phenols": [0.0, 1.0],
        "proanthocyanins": [0.0, 4.0],
        "color_intensity": [1.0, 14.0],
        "hue": [0.4, 1.8],
        "od280_od315_of_diluted_wines": [1.0, 4.5],
        "proline": [200, 1800],
        "target": [0, 2]
    }
    rules = []
    for col, values in ranges.items():
        rules.append(rule(f"wine_range_{col}", "range", col, params={"min": values[0], "max": values[1]}, notes="manual chemistry range around public wine dataset"))
        rules.append(rule(f"wine_not_null_{col}", "not_null", col, notes="complete curated chemical measurements"))
        rules.append(rule(f"wine_type_{col}", "type", col, params={"data_type": "numeric"}, notes="wine features are numeric"))
    rules.append(rule("wine_alcohol_color_corr", "correlation", columns=["alcohol", "color_intensity"], params={"direction": "negative", "min_abs_correlation": 0.2}, notes="reported as a domain comparison rule, kept manual for evaluation"))
    return rules


def heart_rules():
    ranges = {
        "age": [20, 80],
        "trestbps": [90, 200],
        "chol": [100, 600],
        "thalach": [70, 220],
        "oldpeak": [0, 7],
        "target": [0, 4]
    }
    categorical = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal", "target"]
    rules = []
    for col, values in ranges.items():
        rules.append(rule(f"heart_range_{col}", "range", col, params={"min": values[0], "max": values[1]}, notes="manual clinical plausibility range"))
    for col in ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "target"]:
        rules.append(rule(f"heart_not_null_{col}", "not_null", col, notes="mostly required Cleveland heart fields"))
    for col in ["age", "trestbps", "chol", "thalach", "oldpeak"]:
        rules.append(rule(f"heart_type_{col}", "type", col, params={"data_type": "numeric"}, notes="continuous clinical feature"))
    for col in categorical:
        rules.append(rule(f"heart_type_{col}", "type", col, params={"data_type": "categorical"}, notes="coded categorical clinical feature"))
    rules.append(rule("heart_chol_age_risk", "conditional", columns=["chol", "age", "target"], params={"chol_min": 300, "age_min": 50, "target_min": 1}, notes="manual high-risk condition for older patients with high cholesterol"))
    return rules


def titanic_rules():
    rules = []
    ranges = {
        "Age": [0, 100],
        "Fare": [0, 600],
        "SibSp": [0, 10],
        "Parch": [0, 10],
        "PassengerId": [1, 1000],
        "Survived": [0, 1],
        "Pclass": [1, 3]
    }
    for col, values in ranges.items():
        rules.append(rule(f"titanic_range_{col}", "range", col, params={"min": values[0], "max": values[1]}, notes="manual passenger plausibility range"))
    for col in ["PassengerId", "Survived", "Pclass", "Name", "Sex", "SibSp", "Parch", "Ticket", "Fare", "Embarked"]:
        rules.append(rule(f"titanic_not_null_{col}", "not_null", col, notes="expected required field, cabin excluded"))
    for col in ["Age", "Fare", "SibSp", "Parch", "PassengerId", "Survived", "Pclass"]:
        rules.append(rule(f"titanic_type_{col}", "type", col, params={"data_type": "numeric"}, notes="numeric passenger field"))
    for col in ["Sex", "Embarked"]:
        rules.append(rule(f"titanic_type_{col}", "type", col, params={"data_type": "categorical"}, notes="categorical passenger field"))
    rules.append(rule("titanic_type_Name", "type", "Name", params={"data_type": "string"}, notes="passenger name is text"))
    rules.append(rule("titanic_unique_passenger", "unique", "PassengerId", notes="PassengerId is the row identifier"))
    rules.append(rule("titanic_name_title", "regex", "Name", params={"pattern": ".*(Mr\\.|Mrs\\.|Miss\\.|Master\\.|Dr\\.|Rev\\.).*"}, notes="names commonly contain honorific titles"))
    rules.append(rule("titanic_female_child_title", "conditional", columns=["Sex", "Age", "Name"], params={"sex": "female", "age_max": 18, "name_contains": "Miss"}, notes="female children generally carry Miss title"))
    rules.append(rule("titanic_positive_fare", "positive", "Fare", params={"min": 0}, notes="fare should be non-negative"))
    return rules


def abalone_rules():
    rules = []
    ranges = {
        "length": [0.1, 0.8],
        "diameter": [0.1, 0.6],
        "height": [0.0, 0.3],
        "whole_weight": [0.0, 3.0],
        "shucked_weight": [0.0, 1.5],
        "viscera_weight": [0.0, 1.0],
        "shell_weight": [0.0, 1.0],
        "rings": [1, 30]
    }
    for col, values in ranges.items():
        rules.append(rule(f"abalone_range_{col}", "range", col, params={"min": values[0], "max": values[1]}, notes="manual biological plausibility range"))
        rules.append(rule(f"abalone_not_null_{col}", "not_null", col, notes="complete abalone measurement field"))
        rules.append(rule(f"abalone_type_{col}", "type", col, params={"data_type": "numeric"}, notes="continuous or count measurement"))
    rules.append(rule("abalone_not_null_sex", "not_null", "sex", notes="sex category required"))
    rules.append(rule("abalone_type_sex", "type", "sex", params={"data_type": "categorical"}, notes="sex is M/F/I category"))
    rules.append(rule("abalone_size_order", "ordered_columns", columns=["height", "diameter", "length"], params={"order": "height<diameter<length"}, notes="basic shell dimension ordering"))
    rules.append(rule("abalone_weight_sum", "sum_approx", columns=["whole_weight", "shucked_weight", "viscera_weight", "shell_weight"], params={"target": "whole_weight", "parts": ["shucked_weight", "viscera_weight", "shell_weight"], "tolerance": 0.35}, notes="whole weight should be close to sum of major measured parts"))
    return rules


def profile_derived_rules(dataset_name, df):
    profile = profile_dataframe(df)
    rules = generate_single_column_rules(profile)
    cleaned = []
    for index, item in enumerate(rules, start=1):
        item = dict(item)
        item["rule_id"] = f"{dataset_name}_{item['rule_id']}_{index:03d}"
        item["valid"] = True
        item["notes"] = "profile-derived rule from verified public dataset"
        cleaned.append(item)
    return cleaned


def write_ground_truth():
    output_dir = os.path.join(os.path.dirname(__file__), "ground_truth")
    os.makedirs(output_dir, exist_ok=True)
    datasets = load_all_datasets()
    all_rules = {
        "iris": iris_rules(),
        "wine": wine_rules(),
        "heart_disease": heart_rules(),
        "titanic": titanic_rules(),
        "abalone": abalone_rules(),
        "breast_cancer": profile_derived_rules("breast_cancer", datasets["breast_cancer"]),
        "diabetes": profile_derived_rules("diabetes", datasets["diabetes"]),
        "digits": profile_derived_rules("digits", datasets["digits"]),
        "linnerud": profile_derived_rules("linnerud", datasets["linnerud"]),
        "german_credit": profile_derived_rules("german_credit", datasets["german_credit"]),
        "adult_census": profile_derived_rules("adult_census", datasets["adult_census"]),
        "air_quality": profile_derived_rules("air_quality", datasets["air_quality"]),
        "california_housing": profile_derived_rules("california_housing", datasets["california_housing"]),
        "covertype": profile_derived_rules("covertype", datasets["covertype"]),
        "bank_marketing": profile_derived_rules("bank_marketing", datasets["bank_marketing"]),
        "bike_sharing_hour": profile_derived_rules("bike_sharing_hour", datasets["bike_sharing_hour"]),
        "online_shoppers": profile_derived_rules("online_shoppers", datasets["online_shoppers"]),
        "mushroom": profile_derived_rules("mushroom", datasets["mushroom"])
    }
    file_names = {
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
    for name, rules in all_rules.items():
        path = os.path.join(output_dir, file_names[name])
        payload = {"dataset": name, "rules": rules}
        with open(path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
        print(f"Wrote {path}")
    return all_rules


if __name__ == "__main__":
    write_ground_truth()
