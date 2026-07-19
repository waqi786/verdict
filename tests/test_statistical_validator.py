import os
import sys
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.statistical_validator import evaluate_rule, validate_all_rules


def test_evaluate_ordered_columns():
    df = pd.DataFrame({"height": [0.1, 0.2], "diameter": [0.3, 0.4], "length": [0.5, 0.6]})
    rule = {"rule_type": "ordered_columns", "columns": ["height", "diameter", "length"], "params": {}}
    assert evaluate_rule(rule, df) == 1.0


def test_evaluate_sum_approx():
    df = pd.DataFrame({"whole_weight": [0.8], "shucked_weight": [0.3], "viscera_weight": [0.2], "shell_weight": [0.2]})
    rule = {"rule_type": "sum_approx", "columns": ["whole_weight", "shucked_weight", "viscera_weight", "shell_weight"], "params": {"target": "whole_weight", "parts": ["shucked_weight", "viscera_weight", "shell_weight"], "tolerance": 0.2}}
    assert evaluate_rule(rule, df) == 1.0


def test_validate_positive_rule():
    df = pd.DataFrame({"Fare": [0.0, 1.0, 2.0, 3.0]})
    rule = {"rule_id": "positive_fare", "rule_type": "positive", "column": "Fare", "params": {"min": 0}}
    result = validate_all_rules([rule], df, n_permutations=5, alpha=0.2)
    assert "accepted_rules" in result
