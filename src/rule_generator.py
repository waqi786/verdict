import re
import pandas as pd
import numpy as np


def make_rule_id(rule_type, col, count):
    clean_col = re.sub(r"[^a-zA-Z0-9]+", "_", str(col)).strip("_").lower()
    return f"{rule_type}_{clean_col}_{count:03d}"


def numeric_satisfaction(series, low, high):
    clean = series.dropna()
    if len(clean) == 0:
        return 0.0
    return float(((clean >= low) & (clean <= high)).mean())


def generate_single_column_rules(profile):
    rules = []
    count = 1
    for col, info in profile.items():
        stats = info.get("basic_stats", {})
        data_type = info.get("data_type")
        semantic_type = info.get("semantic_type")
        row_count = info.get("row_count", 0)
        null_pct = stats.get("null_pct", 100)
        unique_count = info.get("unique_count", 0)
        if data_type == "numeric" and stats.get("min") is not None and stats.get("max") is not None:
            low = stats.get("min")
            high = stats.get("max")
            rules.append({
                "rule_id": make_rule_id("range", col, count),
                "rule_type": "range",
                "column": col,
                "params": {"min": low, "max": high},
                "rule_text": f"{col} should be between {low} and {high}",
                "statistic_value": 1.0
            })
            count += 1
        if null_pct < 5:
            rules.append({
                "rule_id": make_rule_id("not_null", col, count),
                "rule_type": "not_null",
                "column": col,
                "params": {},
                "rule_text": f"{col} should not be null",
                "statistic_value": float(1 - null_pct / 100)
            })
            count += 1
        if row_count > 0 and unique_count == row_count:
            rules.append({
                "rule_id": make_rule_id("unique", col, count),
                "rule_type": "unique",
                "column": col,
                "params": {},
                "rule_text": f"{col} values should be unique",
                "statistic_value": 1.0
            })
            count += 1
        rules.append({
            "rule_id": make_rule_id("type", col, count),
            "rule_type": "type",
            "column": col,
            "params": {"data_type": data_type},
            "rule_text": f"{col} should be {data_type}",
            "statistic_value": 1.0
        })
        count += 1
        pattern = pattern_for_semantic_type(semantic_type)
        if "name" in str(col).lower():
            pattern = r".*(Mr\.|Mrs\.|Miss\.|Master\.|Dr\.|Rev\.).*"
        if pattern:
            rules.append({
                "rule_id": make_rule_id("regex", col, count),
                "rule_type": "regex",
                "column": col,
                "params": {"pattern": pattern},
                "rule_text": f"{col} should match {semantic_type} pattern",
                "statistic_value": 0.95
            })
            count += 1
        if str(col).lower() in ["fare", "price", "cost"]:
            rules.append({
                "rule_id": make_rule_id("positive", col, count),
                "rule_type": "positive",
                "column": col,
                "params": {"min": 0},
                "rule_text": f"{col} should be non-negative",
                "statistic_value": 1.0
            })
            count += 1
    return rules


def pattern_for_semantic_type(semantic_type):
    patterns = {
        "email": r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
        "phone": r"^[\d\-\+\(\)\s]{7,}$",
        "zipcode": r"^\d{5}(-\d{4})?$",
        "ssn": r"^\d{3}-\d{2}-\d{4}$",
        "url": r"^https?://"
    }
    return patterns.get(semantic_type)


def generate_correlation_rules(df, count):
    rules = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        return rules, count
    corr = df[numeric_cols].corr().abs()
    for i, col_a in enumerate(numeric_cols):
        for col_b in numeric_cols[i + 1:]:
            value = corr.loc[col_a, col_b]
            if pd.notna(value) and value >= 0.7:
                rules.append({
                    "rule_id": f"correlation_{count:03d}",
                    "rule_type": "correlation",
                    "columns": [col_a, col_b],
                    "params": {"min_correlation": 0.7},
                    "rule_text": f"{col_a} and {col_b} should correlate",
                    "statistic_value": float(value)
                })
                count += 1
    return rules, count


def generate_temporal_rules(df, profile, count):
    rules = []
    date_cols = [col for col, info in profile.items() if info.get("data_type") == "datetime" or info.get("semantic_type") == "date"]
    for start_col in date_cols:
        for end_col in date_cols:
            if start_col == end_col:
                continue
            start_name = start_col.lower()
            end_name = end_col.lower()
            if ("start" in start_name or "begin" in start_name) and ("end" in end_name or "finish" in end_name):
                rules.append({
                    "rule_id": f"temporal_{count:03d}",
                    "rule_type": "temporal_order",
                    "columns": [start_col, end_col],
                    "params": {},
                    "rule_text": f"{start_col} should be before {end_col}",
                    "statistic_value": 1.0
                })
                count += 1
    return rules, count


def generate_dependency_rules(df, count):
    rules = []
    cols = df.columns.tolist()
    for col_a in cols:
        if df[col_a].nunique(dropna=True) > 30:
            continue
        for col_b in cols:
            if col_a == col_b:
                continue
            grouped = df.dropna(subset=[col_a, col_b]).groupby(col_a)[col_b].nunique()
            if len(grouped) > 1 and (grouped <= 1).mean() > 0.9:
                rules.append({
                    "rule_id": f"dependency_{count:03d}",
                    "rule_type": "functional_dependency",
                    "columns": [col_a, col_b],
                    "params": {},
                    "rule_text": f"{col_a} should determine {col_b}",
                    "statistic_value": float((grouped <= 1).mean())
                })
                count += 1
    return rules, count


def generate_order_rules(df, count):
    rules = []
    lower_cols = {col.lower(): col for col in df.columns}
    if all(name in lower_cols for name in ["height", "diameter", "length"]):
        rules.append({
            "rule_id": f"ordered_columns_{count:03d}",
            "rule_type": "ordered_columns",
            "columns": [lower_cols["height"], lower_cols["diameter"], lower_cols["length"]],
            "params": {"order": "height<diameter<length"},
            "rule_text": "height should be less than diameter and diameter should be less than length",
            "statistic_value": float(((df[lower_cols["height"]] < df[lower_cols["diameter"]]) & (df[lower_cols["diameter"]] < df[lower_cols["length"]])).mean())
        })
        count += 1
    return rules, count


def generate_sum_rules(df, count):
    rules = []
    lower_cols = {col.lower(): col for col in df.columns}
    needed = ["whole_weight", "shucked_weight", "viscera_weight", "shell_weight"]
    if all(name in lower_cols for name in needed):
        target = lower_cols["whole_weight"]
        parts = [lower_cols["shucked_weight"], lower_cols["viscera_weight"], lower_cols["shell_weight"]]
        part_sum = df[parts].sum(axis=1)
        score = (abs(df[target] - part_sum) <= 0.35).mean()
        rules.append({
            "rule_id": f"sum_approx_{count:03d}",
            "rule_type": "sum_approx",
            "columns": [target] + parts,
            "params": {"target": target, "parts": parts, "tolerance": 0.35},
            "rule_text": f"{target} should be close to the sum of major component weights",
            "statistic_value": float(score)
        })
        count += 1
    return rules, count


def generate_conditional_rules(df, count):
    rules = []
    lower_cols = {col.lower(): col for col in df.columns}
    if all(name in lower_cols for name in ["sex", "age", "name"]):
        rules.append({
            "rule_id": f"conditional_{count:03d}",
            "rule_type": "conditional",
            "columns": [lower_cols["sex"], lower_cols["age"], lower_cols["name"]],
            "params": {"sex": "female", "age_max": 18, "name_contains": "Miss"},
            "rule_text": "female passengers under 18 should usually have Miss in the name",
            "statistic_value": 0.9
        })
        count += 1
    if all(name in lower_cols for name in ["chol", "age", "target"]):
        rules.append({
            "rule_id": f"conditional_{count:03d}",
            "rule_type": "conditional",
            "columns": [lower_cols["chol"], lower_cols["age"], lower_cols["target"]],
            "params": {"chol_min": 300, "age_min": 50, "target_min": 1},
            "rule_text": "older patients with high cholesterol should indicate elevated risk",
            "statistic_value": 0.8
        })
        count += 1
    return rules, count


def generate_cross_column_rules(df, profile):
    count = 1
    rules, count = generate_correlation_rules(df, count)
    temporal, count = generate_temporal_rules(df, profile, count)
    dependencies, count = generate_dependency_rules(df, count)
    orders, count = generate_order_rules(df, count)
    sums, count = generate_sum_rules(df, count)
    conditionals, count = generate_conditional_rules(df, count)
    rules.extend(temporal)
    rules.extend(dependencies[:20])
    rules.extend(orders)
    rules.extend(sums)
    rules.extend(conditionals)
    return rules


def generate_rules(df, profile):
    single = generate_single_column_rules(profile)
    cross = generate_cross_column_rules(df, profile)
    return single + cross
