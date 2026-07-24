import pandas as pd
import numpy as np

from src.statistical_extensions import compute_ses


def detect_imputed_columns(df):
    columns = {}
    for col in df.columns:
        null_pct = float(df[col].isna().mean() * 100)
        if null_pct > 0:
            columns[col] = null_pct
    return columns


def get_rule_columns(rule):
    if "column" in rule:
        return [rule["column"]]
    return rule.get("columns", [])


def get_imputation_uncertainty(column, method):
    values = {
        "mean": 0.20,
        "median": 0.15,
        "knn": 0.10,
        "mice": 0.05
    }
    return values.get(str(method).lower(), 0.20)


def apply_imputation_discount(validated_rules, df, imputation_method="mean"):
    imputed = detect_imputed_columns(df)
    method_multiplier = {
        "mean": 0.80,
        "median": 0.85,
        "knn": 0.90,
        "mice": 0.95
    }.get(str(imputation_method).lower(), 0.80)
    adjusted = []
    for rule in validated_rules:
        result = dict(rule)
        cols = get_rule_columns(rule)
        discount = 1.0
        affected = []
        for col in cols:
            null_pct = imputed.get(col, 0)
            if null_pct > 10:
                discount *= max(0.0, 1 - null_pct / 100) * method_multiplier
                affected.append(col)
        result["imputation_discount_applied"] = bool(affected)
        result["imputed_columns"] = affected
        result["original_confidence_score"] = float(result.get("confidence_score", 0))
        result["confidence_score"] = float(result.get("confidence_score", 0) * discount)
        adjusted.append(result)
    return adjusted


def apply_evidence_score(validated_rules, df, n0=100, imputation_method="mean"):
    imputed = {column: value / 100.0 for column, value in detect_imputed_columns(df).items()}
    method_multiplier = {
        "mean": 0.80,
        "median": 0.85,
        "knn": 0.90,
        "mice": 0.95
    }.get(str(imputation_method).lower(), 0.80)
    adjusted = []
    for rule in validated_rules:
        result = dict(rule)
        columns = get_rule_columns(rule)
        ses = compute_ses(
            q_value=result.get("adjusted_p_value", result.get("p_value", 1.0)),
            sample_size=result.get("sample_size", len(df)),
            n0=n0,
            missingness_by_column=imputed,
            columns=columns,
            lambda_value=method_multiplier,
        )
        result["small_dq_evidence_score"] = float(ses)
        result["ses_n0"] = int(n0)
        adjusted.append(result)
    return adjusted
