def run_fd_discovery_baseline(df, max_lhs_cardinality=30, support_threshold=0.95, max_rules=50):
    """Local functional-dependency discovery baseline inspired by TANE-style FD search."""
    rules = []
    count = 1
    columns = df.columns.tolist()
    for lhs in columns:
        if df[lhs].nunique(dropna=True) > max_lhs_cardinality:
            continue
        for rhs in columns:
            if lhs == rhs:
                continue
            values = df[[lhs, rhs]].dropna()
            if len(values) == 0:
                continue
            grouped = values.groupby(lhs)[rhs].nunique()
            score = float((grouped <= 1).mean())
            if len(grouped) > 1 and score >= support_threshold:
                rules.append({
                    "rule_id": f"fd_baseline_{count:03d}",
                    "rule_type": "functional_dependency",
                    "columns": [lhs, rhs],
                    "params": {"support_threshold": support_threshold},
                    "rule_text": f"{lhs} functionally determines {rhs}",
                    "statistic_value": score
                })
                count += 1
                if len(rules) >= max_rules:
                    return rules
    return rules
