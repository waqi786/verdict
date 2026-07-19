import pandas as pd
import numpy as np


def run_heuristic_baseline(df):
    rules = []
    count = 1
    for col in df.columns:
        series = df[col]
        if series.isna().mean() < 0.05:
            rules.append({
                "rule_id": f"heuristic_not_null_{count:03d}",
                "rule_type": "not_null",
                "column": col,
                "rule_text": f"{col} should not be null",
                "confidence_score": float(series.notna().mean()),
                "coverage": "single-column only"
            })
            count += 1
        if pd.api.types.is_numeric_dtype(series):
            clean = series.dropna()
            if len(clean):
                rules.append({
                    "rule_id": f"heuristic_range_{count:03d}",
                    "rule_type": "range",
                    "column": col,
                    "params": {"min": float(clean.min()), "max": float(clean.max())},
                    "rule_text": f"{col} should be in observed range",
                    "confidence_score": 1.0,
                    "coverage": "single-column only"
                })
                count += 1
        if series.dropna().nunique() == len(series.dropna()) and len(series.dropna()) > 0:
            rules.append({
                "rule_id": f"heuristic_unique_{count:03d}",
                "rule_type": "unique",
                "column": col,
                "rule_text": f"{col} should be unique",
                "confidence_score": 1.0,
                "coverage": "single-column only"
            })
            count += 1
        rules.append({
            "rule_id": f"heuristic_type_{count:03d}",
            "rule_type": "type",
            "column": col,
            "params": {"data_type": "numeric" if pd.api.types.is_numeric_dtype(series) else "categorical"},
            "rule_text": f"{col} should keep its observed type",
            "confidence_score": 1.0,
            "coverage": "single-column only"
        })
        count += 1
    return rules
