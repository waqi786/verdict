import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def discretize(series, max_bins=8):
    clean = series.copy()
    if pd.api.types.is_numeric_dtype(clean):
        unique = clean.nunique(dropna=True)
        if unique > max_bins:
            try:
                return pd.qcut(clean, q=max_bins, duplicates="drop").astype(str)
            except ValueError:
                return clean.astype(str)
    return clean.astype(str)


def soft_fd_score(df, lhs, rhs):
    values = df[[lhs, rhs]].dropna()
    if len(values) == 0:
        return 0.0
    pair_distinct = values.drop_duplicates().shape[0]
    lhs_distinct = values[lhs].nunique(dropna=True)
    if pair_distinct == 0:
        return 0.0
    return float(lhs_distinct / pair_distinct)


def run_cords_baseline(df, sample_size=4000, p_threshold=0.05, soft_fd_threshold=0.95, max_rules=100):
    """CORDS-style correlation and soft-FD baseline using sampling and chi-square tests.

    This implements the public CORDS algorithmic ideas for a single-table setting:
    soft-key pruning, sampled chi-square dependency tests, and soft FD strength.
    It is not the original DB2 prototype.
    """
    sample = df.sample(min(sample_size, len(df)), random_state=42) if len(df) > sample_size else df.copy()
    columns = list(sample.columns)
    rules = []
    rule_id = 1
    for i, col_a in enumerate(columns):
        for col_b in columns[i + 1:]:
            a_unique = sample[col_a].nunique(dropna=True)
            b_unique = sample[col_b].nunique(dropna=True)
            if a_unique <= 1 or b_unique <= 1:
                continue
            if a_unique >= 0.98 * len(sample) or b_unique >= 0.98 * len(sample):
                continue

            score_ab = soft_fd_score(sample, col_a, col_b)
            score_ba = soft_fd_score(sample, col_b, col_a)
            if score_ab >= soft_fd_threshold:
                rules.append({
                    "rule_id": f"cords_soft_fd_{rule_id:03d}",
                    "rule_type": "functional_dependency",
                    "columns": [col_a, col_b],
                    "params": {"soft_fd_strength": score_ab, "direction": f"{col_a}->{col_b}"},
                    "rule_text": f"{col_a} softly determines {col_b}",
                    "statistic_value": score_ab
                })
                rule_id += 1
            if score_ba >= soft_fd_threshold:
                rules.append({
                    "rule_id": f"cords_soft_fd_{rule_id:03d}",
                    "rule_type": "functional_dependency",
                    "columns": [col_b, col_a],
                    "params": {"soft_fd_strength": score_ba, "direction": f"{col_b}->{col_a}"},
                    "rule_text": f"{col_b} softly determines {col_a}",
                    "statistic_value": score_ba
                })
                rule_id += 1

            try:
                table = pd.crosstab(discretize(sample[col_a]), discretize(sample[col_b]))
                if table.shape[0] > 1 and table.shape[1] > 1:
                    chi2, p_value, _, _ = chi2_contingency(table)
                    if np.isfinite(p_value) and p_value < p_threshold:
                        rules.append({
                            "rule_id": f"cords_corr_{rule_id:03d}",
                            "rule_type": "correlation",
                            "columns": [col_a, col_b],
                            "params": {"chi2": float(chi2), "p_value": float(p_value)},
                            "rule_text": f"{col_a} and {col_b} are statistically dependent",
                            "statistic_value": float(1 - p_value)
                        })
                        rule_id += 1
            except Exception:
                pass

            if len(rules) >= max_rules:
                return rules
    return rules
