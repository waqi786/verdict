import re
import pandas as pd
import numpy as np
from scipy.stats import binomtest

from src.statistical_extensions import compute_adaptive_budget, compute_min_budget, grouped_fdr_correction


def evaluate_rule(rule, df):
    rule_type = rule.get("rule_type")
    if rule_type == "range":
        col = rule.get("column")
        params = rule.get("params", {})
        clean = df[col].dropna()
        if len(clean) == 0:
            return 0.0
        return float(((clean >= params.get("min")) & (clean <= params.get("max"))).mean())
    if rule_type == "not_null":
        return float(df[rule.get("column")].notna().mean())
    if rule_type == "unique":
        series = df[rule.get("column")].dropna()
        return float(series.nunique() / max(len(series), 1))
    if rule_type == "type":
        col = rule.get("column")
        expected = rule.get("params", {}).get("data_type")
        series = df[col].dropna()
        if len(series) == 0:
            return 0.0
        if expected == "numeric":
            return float(pd.to_numeric(series, errors="coerce").notna().mean())
        if expected == "datetime":
            return float(pd.to_datetime(series, errors="coerce").notna().mean())
        if expected == "boolean":
            values = series.astype(str).str.lower()
            return float(values.isin(["true", "false", "0", "1", "yes", "no"]).mean())
        return 1.0
    if rule_type == "regex":
        series = df[rule.get("column")].dropna().astype(str)
        if len(series) == 0:
            return 0.0
        return float(series.str.match(rule.get("params", {}).get("pattern", "")).mean())
    if rule_type == "positive":
        col = rule.get("column")
        low = rule.get("params", {}).get("min", 0)
        clean = df[col].dropna()
        if len(clean) == 0:
            return 0.0
        return float((clean >= low).mean())
    if rule_type == "correlation":
        col_a, col_b = rule.get("columns")
        values = df[[col_a, col_b]].dropna()
        if len(values) < 3:
            return 0.0
        return float(abs(values[col_a].corr(values[col_b])))
    if rule_type == "temporal_order":
        col_a, col_b = rule.get("columns")
        values = df[[col_a, col_b]].dropna()
        if len(values) == 0:
            return 0.0
        start = pd.to_datetime(values[col_a], errors="coerce")
        end = pd.to_datetime(values[col_b], errors="coerce")
        valid = start.notna() & end.notna()
        if valid.sum() == 0:
            return 0.0
        return float((start[valid] <= end[valid]).mean())
    if rule_type == "functional_dependency":
        col_a, col_b = rule.get("columns")
        values = df[[col_a, col_b]].dropna()
        if len(values) == 0:
            return 0.0
        grouped = values.groupby(col_a)[col_b].nunique()
        return float((grouped <= 1).mean())
    if rule_type == "ordered_columns":
        cols = rule.get("columns", [])
        values = df[cols].dropna()
        if len(values) == 0 or len(cols) < 2:
            return 0.0
        passed = pd.Series(True, index=values.index)
        for i in range(len(cols) - 1):
            passed = passed & (values[cols[i]] < values[cols[i + 1]])
        return float(passed.mean())
    if rule_type == "sum_approx":
        params = rule.get("params", {})
        target = params.get("target")
        parts = params.get("parts", [])
        tolerance = params.get("tolerance", 0.1)
        values = df[[target] + parts].dropna()
        if len(values) == 0:
            return 0.0
        return float((abs(values[target] - values[parts].sum(axis=1)) <= tolerance).mean())
    if rule_type == "approximate_ratio":
        col_a, col_b = rule.get("columns")
        params = rule.get("params", {})
        values = df[[col_a, col_b]].dropna()
        if len(values) == 0:
            return 0.0
        ratio = params.get("ratio", 1)
        tolerance = params.get("tolerance", 1)
        return float((abs(values[col_a] - ratio * values[col_b]) <= tolerance).mean())
    if rule_type == "conditional":
        params = rule.get("params", {})
        cols = rule.get("columns", [])
        values = df[cols].dropna()
        if len(values) == 0:
            return 1.0
        if "sex" in params:
            sex_col, age_col, name_col = cols
            mask = (values[sex_col].astype(str).str.lower() == params["sex"]) & (values[age_col] < params["age_max"])
            if mask.sum() == 0:
                return 1.0
            return float(values.loc[mask, name_col].astype(str).str.contains(params["name_contains"], regex=False).mean())
        if "chol_min" in params:
            chol_col, age_col, target_col = cols
            mask = (values[chol_col] > params["chol_min"]) & (values[age_col] > params["age_min"])
            if mask.sum() == 0:
                return 1.0
            return float((values.loc[mask, target_col] >= params["target_min"]).mean())
    return 0.0


def functional_dependency_pair_score(rule, df):
    """Estimate FD support using comparable row pairs within each LHS group."""
    cols = rule.get("columns", [])
    params = rule.get("params", {})
    lhs_cols = params.get("lhs") or cols[:-1]
    rhs = params.get("rhs") or (cols[-1] if cols else None)
    if not lhs_cols or rhs is None:
        return 0.0, 0
    needed = list(lhs_cols) + [rhs]
    if any(col not in df.columns for col in needed):
        return 0.0, 0
    values = df[needed].dropna()
    if len(values) < 2:
        return 0.0, 0

    matching_pairs = 0
    total_pairs = 0
    group_key = lhs_cols[0] if len(lhs_cols) == 1 else lhs_cols
    for _, group in values.groupby(group_key, dropna=True):
        size = len(group)
        if size < 2:
            continue
        pairs = size * (size - 1) // 2
        total_pairs += pairs
        rhs_counts = group[rhs].value_counts(dropna=True)
        matching_pairs += int(sum(count * (count - 1) // 2 for count in rhs_counts))
    if total_pairs == 0:
        return 0.0, 0
    return float(matching_pairs / total_pairs), int(total_pairs)


def binomial_test_single_column(rule, df, null_rate=0.95):
    observed = evaluate_rule(rule, df)
    col = rule.get("column")
    if not col or col not in df.columns:
        return 1.0, observed
    n = int(df[col].notna().sum()) if rule.get("rule_type") != "not_null" else int(len(df))
    if n == 0:
        return 1.0, observed
    successes = int(round(observed * n))
    p_value = binomtest(successes, n, null_rate, alternative="greater").pvalue
    return float(p_value), float(observed)


def bootstrap_stability_single_column(rule, df, n_permutations=1000):
    observed = evaluate_rule(rule, df)
    col = rule.get("column")
    if not col or col not in df.columns:
        return 1.0, observed
    rng = np.random.default_rng(42)
    values = df[col].values
    null_values = []
    for i in range(n_permutations):
        sampled = df.copy()
        sampled[col] = rng.choice(values, size=len(values), replace=True)
        null_values.append(evaluate_rule(rule, sampled))
    p_value = (sum(value <= observed for value in null_values) + 1) / (n_permutations + 1)
    return float(min(p_value, 1 - p_value) * 2), float(observed)


def permutation_test_single_column(rule, df, n_permutations=1000):
    return binomial_test_single_column(rule, df)


def permutation_test_cross_column(rule, df, n_permutations=1000):
    observed = evaluate_rule(rule, df)
    cols = rule.get("columns", [])
    if len(cols) < 2:
        return 1.0, observed
    rng = np.random.default_rng(42)
    null_values = []
    for i in range(n_permutations):
        shuffled = df.copy()
        shuffled[cols[1]] = rng.permutation(shuffled[cols[1]].values)
        null_values.append(evaluate_rule(rule, shuffled))
    p_value = (sum(value >= observed for value in null_values) + 1) / (n_permutations + 1)
    return float(p_value), float(observed)


def permutation_test_functional_dependency(rule, df, n_permutations=1000):
    observed, pair_count = functional_dependency_pair_score(rule, df)
    cols = rule.get("columns", [])
    params = rule.get("params", {})
    rhs = params.get("rhs") or (cols[-1] if cols else None)
    if rhs is None or rhs not in df.columns or pair_count == 0:
        return 1.0, observed, pair_count
    rng = np.random.default_rng(42)
    null_values = []
    for i in range(n_permutations):
        shuffled = df.copy()
        shuffled[rhs] = rng.permutation(shuffled[rhs].values)
        null_score, _ = functional_dependency_pair_score(rule, shuffled)
        null_values.append(null_score)
    p_value = (sum(value >= observed for value in null_values) + 1) / (n_permutations + 1)
    return float(p_value), float(observed), int(pair_count)


def benjamini_hochberg_adjust(p_values):
    """Return BH-adjusted q-values in original order."""
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted_ranked = np.empty(m, dtype=float)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        value = min(running_min, ranked[i] * m / rank)
        running_min = value
        adjusted_ranked[i] = min(value, 1.0)
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_ranked
    return adjusted.tolist()


def bonferroni_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    return [float(min(p * m, 1.0)) for p in p_values]


def adjust_p_values(p_values, method="fdr_bh"):
    if method in [None, "none", "raw"]:
        return [float(p) for p in p_values]
    if method == "fdr_bh":
        return benjamini_hochberg_adjust(p_values)
    if method == "bonferroni":
        return bonferroni_adjust(p_values)
    raise ValueError(f"Unsupported multiple testing correction: {method}")


def validate_all_rules(
    candidate_rules,
    df,
    n_permutations=200,
    alpha=0.05,
    multiple_testing="fdr_bh",
    adaptive_permutation_budget=False,
    permutation_safety_factor=2.0,
):
    requested_permutations = int(n_permutations)
    budget_min = compute_min_budget(len(candidate_rules), alpha)
    if adaptive_permutation_budget:
        n_permutations = compute_adaptive_budget(
            len(candidate_rules),
            alpha=alpha,
            requested_budget=requested_permutations,
            safety_factor=permutation_safety_factor,
        )
    tested = []
    for rule in candidate_rules:
        if rule.get("rule_type") in ["range", "not_null", "unique", "regex", "type", "positive"]:
            p_value, observed = binomial_test_single_column(rule, df)
            method = "exact_binomial_quality_test"
            extra = {}
        elif rule.get("rule_type") == "functional_dependency":
            p_value, observed, pair_count = permutation_test_functional_dependency(rule, df, n_permutations=n_permutations)
            method = "functional_dependency_pair_permutation_test"
            extra = {"fd_comparable_pairs": int(pair_count)}
        else:
            p_value, observed = permutation_test_cross_column(rule, df, n_permutations=n_permutations)
            method = "cross_column_permutation_test"
            extra = {}
        result = dict(rule)
        result.update({
            "raw_p_value": float(p_value),
            "n_permutations": int(n_permutations),
            "requested_permutation_budget": int(requested_permutations),
            "minimum_feasible_permutation_budget": int(budget_min),
            "adaptive_permutation_budget_enabled": bool(adaptive_permutation_budget),
            "sample_size": int(len(df)),
            "observed_statistic": float(observed),
            "calibration_method": method
        })
        result.update(extra)
        tested.append(result)

    if multiple_testing == "grouped_fdr":
        grouped = grouped_fdr_correction(tested, alpha=alpha)
        adjusted = [rule["inner_group_q_value"] for rule in grouped]
        grouped_acceptance = [rule["grouped_fdr_accepted"] for rule in grouped]
        grouped_metadata = grouped
    else:
        adjusted = adjust_p_values([rule["raw_p_value"] for rule in tested], method=multiple_testing)
        grouped_acceptance = None
        grouped_metadata = None
    validated = []
    rejected = []
    for idx, (result, adjusted_p) in enumerate(zip(tested, adjusted)):
        confidence = max(0.0, min(1.0, 1 - adjusted_p))
        accepted = bool(grouped_acceptance[idx]) if grouped_acceptance is not None else bool(adjusted_p < alpha)
        if grouped_metadata is not None:
            result.update({
                "group_id": grouped_metadata[idx]["group_id"],
                "group_q_value": grouped_metadata[idx]["group_q_value"],
                "inner_group_q_value": grouped_metadata[idx]["inner_group_q_value"],
            })
        result.update({
            "accepted": accepted,
            "p_value": float(adjusted_p),
            "adjusted_p_value": float(adjusted_p),
            "confidence_score": float(confidence),
            "alpha": float(alpha),
            "multiple_testing_correction": multiple_testing,
            "number_of_hypotheses": int(len(tested))
        })
        if result["accepted"]:
            validated.append(result)
        else:
            result["rejection_reason"] = "adjusted p-value above significance threshold"
            rejected.append(result)
    return {"accepted_rules": validated, "rejected_rules": rejected, "tested_rules": tested}
