from itertools import combinations


def fd_holds(df, lhs, rhs, error_threshold=0.0):
    values = df[list(lhs) + [rhs]].dropna()
    if len(values) == 0:
        return False, 0.0
    grouped = values.groupby(list(lhs), dropna=True)[rhs].nunique()
    satisfaction = float((grouped <= 1).mean())
    return satisfaction >= 1.0 - error_threshold, satisfaction


def is_key_like_lhs(df, lhs, max_key_ratio=0.98):
    values = df[list(lhs)].dropna()
    if len(values) == 0:
        return True
    return values.drop_duplicates().shape[0] >= max_key_ratio * len(values)


def run_tane_baseline(df, max_lhs_size=2, error_threshold=0.0, max_rules=100):
    """Local levelwise exact-FD baseline following the TANE search idea.

    This is a genuine local implementation for reproducible experiments, but it
    is not the original authors' DB/research prototype.
    """
    columns = list(df.columns)
    rules = []
    rule_id = 1
    for lhs_size in range(1, max_lhs_size + 1):
        for lhs in combinations(columns, lhs_size):
            if is_key_like_lhs(df, lhs):
                continue
            lhs_set = set(lhs)
            for rhs in columns:
                if rhs in lhs_set:
                    continue
                if lhs_size > 1:
                    redundant = False
                    for subset_col in lhs:
                        subset_holds, _ = fd_holds(df, (subset_col,), rhs, error_threshold=error_threshold)
                        if subset_holds:
                            redundant = True
                            break
                    if redundant:
                        continue
                holds, score = fd_holds(df, lhs, rhs, error_threshold=error_threshold)
                if holds:
                    rules.append({
                        "rule_id": f"tane_fd_{rule_id:03d}",
                        "rule_type": "functional_dependency",
                        "columns": list(lhs) + [rhs],
                        "params": {"lhs": list(lhs), "rhs": rhs, "error_threshold": error_threshold},
                        "rule_text": f"{', '.join(lhs)} -> {rhs}",
                        "statistic_value": score
                    })
                    rule_id += 1
                    if len(rules) >= max_rules:
                        return rules
    return rules
