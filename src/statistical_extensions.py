import math
from collections import defaultdict
from typing import Sequence

import numpy as np
from scipy.stats import beta, binom


def compute_min_budget(number_of_hypotheses, alpha=0.05):
    if number_of_hypotheses <= 0:
        return 0
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    return int(math.ceil(number_of_hypotheses / alpha) - 1)


def compute_adaptive_budget(number_of_hypotheses, alpha=0.05, requested_budget=200, safety_factor=2.0):
    theoretical_minimum = compute_min_budget(number_of_hypotheses, alpha)
    return int(max(requested_budget, math.ceil(safety_factor * theoretical_minimum)))


def adaptive_permutation_budget(alpha: float, epsilon: float, delta: float) -> int:
    if not (0 < alpha < 1 and 0 < epsilon < 1 and 0 < delta < 1):
        raise ValueError("alpha, epsilon, and delta must be in (0, 1)")
    return int(math.ceil(math.log(2.0 / delta) / (2.0 * epsilon * epsilon)))


def rule_columns(rule):
    if rule.get("column") is not None:
        return [rule["column"]]
    return list(rule.get("columns", []))


def primary_rule_column(rule):
    cols = rule_columns(rule)
    return str(cols[0]) if cols else "__global__"


def compute_ses(q_value, sample_size, n0, missingness_by_column=None, columns=None, lambda_value=0.80):
    if n0 <= 0:
        raise ValueError("n0 must be positive")
    q = min(max(float(q_value), 0.0), 1.0)
    n = max(int(sample_size), 0)
    missingness_by_column = missingness_by_column or {}
    columns = columns or []
    missingness_discount = 1.0
    for col in columns:
        m = float(missingness_by_column.get(col, 0.0))
        if m > 1:
            m = m / 100.0
        if m > 0.10:
            missingness_discount *= max(0.0, 1.0 - m) ** float(lambda_value)
    return float((1.0 - q) * (n / (n + n0)) * missingness_discount)


def small_dq_evidence_score(
    q_value: float, sample_size: int, missingness: float, scale: float = 100.0
) -> float:
    if sample_size < 0:
        raise ValueError("sample_size must be non-negative")
    q = min(max(float(q_value), 0.0), 1.0)
    m = min(max(float(missingness), 0.0), 1.0)
    n_term = 1.0 - np.exp(-float(sample_size) / float(scale))
    return float((1.0 - q) * n_term * (1.0 - m))


def calibrate_n0_by_auc(records, candidate_n0_values):
    from sklearn.metrics import roc_auc_score

    rows = []
    best = None
    for n0 in candidate_n0_values:
        labels = []
        scores = []
        for record in records:
            labels.append(int(record["true_label"]))
            scores.append(
                compute_ses(
                    record["q_value"],
                    record["sample_size"],
                    n0,
                    record.get("missingness", {}),
                    record.get("columns", []),
                    record.get("lambda_value", 0.80),
                )
            )
        auc = float(roc_auc_score(labels, scores)) if len(set(labels)) > 1 else float("nan")
        row = {"n0": int(n0), "auc": auc}
        rows.append(row)
        if best is None or (not math.isnan(auc) and auc > best["auc"]):
            best = row
    return best, rows


def clopper_pearson_interval(successes, trials, confidence=0.95):
    if trials <= 0:
        return 0.0, 1.0
    alpha = 1.0 - confidence
    lower = 0.0 if successes == 0 else beta.ppf(alpha / 2.0, successes, trials - successes + 1)
    upper = 1.0 if successes == trials else beta.ppf(1.0 - alpha / 2.0, successes + 1, trials - successes)
    return float(lower), float(upper)


def sequential_p_value_from_exceedances(exceedance_batches, threshold, batch_size=20, b_max=1000, confidence=0.95):
    used = 0
    exceed_count = 0
    for batch_exceedances in exceedance_batches:
        used += int(batch_size)
        exceed_count += int(batch_exceedances)
        lower, upper = clopper_pearson_interval(exceed_count, used, confidence=confidence)
        p_hat = (1.0 + exceed_count) / (used + 1.0)
        if upper < threshold:
            return {
                "decision": "accept_early",
                "p_hat": float(p_hat),
                "lower": lower,
                "upper": upper,
                "permutations_used": int(used),
            }
        if lower > threshold:
            return {
                "decision": "reject_early",
                "p_hat": float(p_hat),
                "lower": lower,
                "upper": upper,
                "permutations_used": int(used),
            }
        if used >= b_max:
            break
    p_hat = (1.0 + exceed_count) / (used + 1.0)
    return {
        "decision": "accept_at_max" if p_hat < threshold else "reject_at_max",
        "p_hat": float(p_hat),
        "lower": clopper_pearson_interval(exceed_count, used, confidence=confidence)[0],
        "upper": clopper_pearson_interval(exceed_count, used, confidence=confidence)[1],
        "permutations_used": int(used),
    }


def sequential_adaptive_decision(reference_accept: bool, adaptive_accept: bool) -> bool:
    return bool(reference_accept) == bool(adaptive_accept)


def exact_binomial_cutoff(n, pi0=0.95, alpha=0.05):
    for c in range(n + 1):
        if binom.sf(c - 1, n, pi0) <= alpha:
            return int(c), float(binom.sf(c - 1, n, pi0))
    return None, 1.0


def exact_binomial_power(n, pi0=0.95, pi1=0.98, alpha=0.05):
    cutoff, p_under_null = exact_binomial_cutoff(n, pi0, alpha)
    if cutoff is None:
        return {"n": int(n), "cutoff": None, "threshold_p_value": 1.0, "power": 0.0}
    return {
        "n": int(n),
        "cutoff": int(cutoff),
        "threshold_p_value": float(p_under_null),
        "power": float(binom.sf(cutoff - 1, n, pi1)),
    }


def minimum_n_for_power(pi0=0.95, pi1=0.98, alpha=0.05, target_power=0.80, n_start=10, n_max=100000):
    for n in range(int(n_start), int(n_max) + 1):
        result = exact_binomial_power(n, pi0=pi0, pi1=pi1, alpha=alpha)
        if result["power"] >= target_power:
            result.update(
                {
                    "pi0": float(pi0),
                    "pi1": float(pi1),
                    "alpha": float(alpha),
                    "target_power": float(target_power),
                }
            )
            return result
    return {
        "n": None,
        "cutoff": None,
        "threshold_p_value": None,
        "power": None,
        "pi0": float(pi0),
        "pi1": float(pi1),
        "alpha": float(alpha),
        "target_power": float(target_power),
    }


def empirical_power_simulation(n, cutoff, pi1, simulations=5000, seed=42):
    rng = np.random.default_rng(seed)
    draws = rng.binomial(int(n), float(pi1), size=int(simulations))
    return float(np.mean(draws >= int(cutoff)))


def benjamini_hochberg(p_values, alpha=None):
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    if m == 0:
        return [] if alpha is None else np.array([], dtype=bool)
    order = np.argsort(p_values)
    ranked = p_values[order]
    if alpha is not None:
        thresholds = float(alpha) * (np.arange(1, m + 1) / m)
        passed = ranked <= thresholds
        accepted = np.zeros(m, dtype=bool)
        if np.any(passed):
            k = np.max(np.where(passed)[0])
            accepted[order[: k + 1]] = True
        return accepted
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


def grouped_bh_fdr(groups: Sequence[str], p_values: Sequence[float], alpha: float = 0.05) -> np.ndarray:
    groups = np.asarray(groups)
    p = np.asarray(p_values, dtype=float)
    if groups.shape[0] != p.shape[0]:
        raise ValueError("groups and p_values must have the same length")
    accepted = np.zeros(p.shape[0], dtype=bool)
    for group in np.unique(groups):
        idx = np.where(groups == group)[0]
        accepted[idx] = benjamini_hochberg(p[idx], alpha=alpha)
    return accepted


def grouped_fdr_correction(tested_rules, alpha=0.05):
    groups = defaultdict(list)
    for idx, rule in enumerate(tested_rules):
        groups[primary_rule_column(rule)].append(idx)

    group_names = list(groups.keys())
    group_min_p = [min(float(tested_rules[idx]["raw_p_value"]) for idx in groups[name]) for name in group_names]
    group_q_values = benjamini_hochberg(group_min_p)
    group_pass = {name: group_q_values[i] < alpha for i, name in enumerate(group_names)}
    group_q = {name: group_q_values[i] for i, name in enumerate(group_names)}

    corrected = [None] * len(tested_rules)
    for name, indices in groups.items():
        inner_p = [float(tested_rules[idx]["raw_p_value"]) for idx in indices]
        inner_q = benjamini_hochberg(inner_p)
        for local_idx, idx in enumerate(indices):
            rule = dict(tested_rules[idx])
            rule["group_id"] = name
            rule["group_q_value"] = float(group_q[name])
            rule["inner_group_q_value"] = float(inner_q[local_idx])
            rule["grouped_fdr_accepted"] = bool(group_pass[name] and inner_q[local_idx] < alpha)
            corrected[idx] = rule
    return corrected


def monte_carlo_standard_error(p_hat: float, simulations: int) -> float:
    if simulations <= 0:
        raise ValueError("simulations must be positive")
    p = min(max(float(p_hat), 0.0), 1.0)
    return math.sqrt(p * (1.0 - p) / simulations)
