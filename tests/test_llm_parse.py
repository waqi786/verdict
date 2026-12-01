import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.llm_local_holdout import executable, parse  # noqa: E402


def test_parse_valid_json_and_unknown_columns():
    text = ('{"rules":[{"rule_type":"not_null","column":"a"},'
            '{"rule_type":"range","column":"b","params":{"min":0,"max":5}},'
            '{"rule_type":"not_null","column":"zzz"}]}')
    rules = parse(text, ["a", "b"])
    assert [r["rule_type"] for r in rules] == ["not_null", "range"]
    assert rules[1]["params"] == {"min": 0.0, "max": 5.0}


def test_parse_salvages_truncated_output():
    text = '{"rules":[{"rule_type":"not_null","column":"a"},{"rule_type":"domain","column":"c","params":{"values":["x","y"]}},{"rule_ty'
    rules = parse(text, ["a", "c"])
    assert [r["rule_type"] for r in rules] == ["not_null", "domain"]
    assert rules[1]["params"]["values"] == ["x", "y"]


def test_executable_drops_type_mismatch():
    df = pd.DataFrame({"num": [1.0, 2.0, 3.0], "txt": ["a", "b", "c"]})
    assert executable({"rule_type": "range", "column": "num"}, df)
    assert not executable({"rule_type": "range", "column": "txt"}, df)
    assert not executable({"rule_type": "correlation", "columns": ["num", "txt"]}, df)
    assert executable({"rule_type": "not_null", "column": "txt"}, df)
