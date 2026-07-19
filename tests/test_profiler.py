import os
import sys
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.profiler import profile_dataframe, detect_column_type
from src.rule_generator import generate_rules
from src.statistical_validator import validate_all_rules


def test_detect_column_type_numeric():
    series = pd.Series([1, 2, 3])
    assert detect_column_type(series) == "numeric"


def test_profile_dataframe_basic():
    df = pd.DataFrame({"age": [20, 30, 40], "city": ["A", "B", "A"]})
    profile = profile_dataframe(df)
    assert "age" in profile
    assert profile["age"]["basic_stats"]["min"] == 20
    assert profile["city"]["data_type"] == "categorical"


def test_rule_pipeline_runs():
    df = pd.DataFrame({"age": [20, 30, 40, 50], "score": [1, 2, 3, 4]})
    profile = profile_dataframe(df)
    rules = generate_rules(df, profile)
    results = validate_all_rules(rules, df, n_permutations=5)
    assert "accepted_rules" in results
    assert "rejected_rules" in results
