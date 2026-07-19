import os
import sys
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.profiler import profile_dataframe
from src.rule_generator import generate_rules


def test_generates_positive_fare_rule():
    df = pd.DataFrame({"Fare": [0.0, 7.25, 20.0], "Name": ["Mr. A", "Mrs. B", "Miss C"]})
    profile = profile_dataframe(df)
    rules = generate_rules(df, profile)
    assert any(rule["rule_type"] == "positive" and rule.get("column") == "Fare" for rule in rules)


def test_generates_abalone_order_and_sum_rules():
    df = pd.DataFrame({
        "height": [0.1, 0.2],
        "diameter": [0.3, 0.4],
        "length": [0.5, 0.6],
        "whole_weight": [0.8, 1.0],
        "shucked_weight": [0.3, 0.4],
        "viscera_weight": [0.2, 0.2],
        "shell_weight": [0.2, 0.3]
    })
    profile = profile_dataframe(df)
    rules = generate_rules(df, profile)
    assert any(rule["rule_type"] == "ordered_columns" for rule in rules)
    assert any(rule["rule_type"] == "sum_approx" for rule in rules)
