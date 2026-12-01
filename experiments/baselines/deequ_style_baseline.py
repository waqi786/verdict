"""Python port of Deequ's default constraint-suggestion rules (Rules.DEFAULT).

Deequ (Schelter et al., PVLDB 2018) suggests constraints from column profiles.
The JVM library could not be run here (no Maven access), so this module ports
the six rules of `Rules.DEFAULT` from the Deequ source
(src/main/scala/com/amazon/deequ/suggestions, checked December 2026):

  CompleteIfCompleteRule          completeness == 1                 -> isComplete
  RetainCompletenessRule          0.2 < completeness < 1            -> hasCompleteness >= Wald 95% lower bound
  RetainTypeRule                  string column whose values parse as numbers -> hasDataType
  CategoricalRangeRule            String/Integral, <= 120 distinct, unique-value ratio <= 0.1
                                                                    -> isContainedIn(all observed values)
  FractionalCategoricalRangeRule  String/Integral, <= 120 distinct, unique-value ratio <= 0.4,
                                  top values reaching 90% coverage do not cover everything
                                                                    -> isContainedIn(top values) for >= Wald lower bound
  NonNegativeNumbersRule          numeric column with minimum >= 0  -> isNonNegative

The unique-value ratio is the share of distinct values that occur exactly once.
Wald lower bounds use z = 1.96 and are rounded down to two decimals, as in
WaldIntervalStrategy. Deequ's default rules suggest no numeric min-max ranges
and no uniqueness (UniqueIfApproximatelyUniqueRule is only in Rules.EXTENDED).
"""

import math

import pandas as pd

LOW_CARDINALITY_HISTOGRAM_THRESHOLD = 120   # ColumnProfiler.DEFAULT_CARDINALITY_THRESHOLD
TARGET_COVERAGE = 0.9                       # FractionalCategoricalRangeRule default


def canon(series):
    """Canonical string form of values, so 39, 39.0 and '39' compare equal."""
    def one(v):
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v)
    return series.map(one)


def wald_lower(p, n, z=1.96):
    return math.floor((p - z * math.sqrt(p * (1 - p) / max(n, 1))) * 100) / 100


def _kind(series):
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integral"
    if pd.api.types.is_numeric_dtype(series):
        return "fractional"
    return "string"


def run_deequ_style_baseline(df):
    rules = []
    n = len(df)
    for col in df.columns:
        s = df[col]
        clean = s.dropna()
        kind = _kind(s)
        completeness = float(s.notna().mean()) if n else 0.0
        if completeness == 1.0:
            rules.append({"rule_id": f"deequ_complete_{col}", "rule_type": "not_null", "column": col, "params": {}})
        elif completeness > 0.2:
            rules.append({"rule_id": f"deequ_completeness_{col}", "rule_type": "completeness_at_least",
                          "column": col, "params": {"min_completeness": wald_lower(completeness, n)}})
        if kind == "string" and len(clean) and pd.to_numeric(clean, errors="coerce").notna().all():
            rules.append({"rule_id": f"deequ_type_{col}", "rule_type": "type", "column": col,
                          "params": {"data_type": "numeric"}})
        if kind in ("integral", "fractional") and len(clean) and float(clean.min()) >= 0:
            rules.append({"rule_id": f"deequ_nonneg_{col}", "rule_type": "positive", "column": col,
                          "params": {"min": 0}})
        if kind not in ("string", "integral") or len(clean) == 0:
            continue
        counts = canon(clean).value_counts()
        if len(counts) > LOW_CARDINALITY_HISTOGRAM_THRESHOLD:
            continue
        unique_ratio = float((counts == 1).sum()) / len(counts)
        if unique_ratio <= 0.1:
            rules.append({"rule_id": f"deequ_domain_{col}", "rule_type": "domain", "column": col,
                          "params": {"values": sorted(counts.index.tolist())}})
        ratios = counts / n
        top, coverage = [], 0.0
        for value, r in ratios.items():
            if coverage < TARGET_COVERAGE:
                coverage += r
                top.append(value)
        if unique_ratio <= 0.4 and coverage < 1.0:
            rules.append({"rule_id": f"deequ_domain_fraction_{col}", "rule_type": "domain_fraction",
                          "column": col, "params": {"values": sorted(top),
                                                    "min_fraction": wald_lower(coverage, n)}})
    return rules
