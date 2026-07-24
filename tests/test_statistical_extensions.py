import math

from src.statistical_extensions import (
    benjamini_hochberg,
    clopper_pearson_interval,
    compute_adaptive_budget,
    compute_min_budget,
    compute_ses,
    exact_binomial_power,
    grouped_fdr_correction,
    minimum_n_for_power,
    sequential_p_value_from_exceedances,
)


def test_minimum_permutation_budget_matches_theorem():
    assert compute_min_budget(10, 0.05) == 199
    assert compute_min_budget(0, 0.05) == 0
    assert compute_adaptive_budget(10, 0.05, requested_budget=30, safety_factor=2) == 398


def test_ses_is_bounded_and_monotone():
    low_n = compute_ses(0.02, 30, 100, {"x": 0.0}, ["x"])
    high_n = compute_ses(0.02, 300, 100, {"x": 0.0}, ["x"])
    missing = compute_ses(0.02, 300, 100, {"x": 0.5}, ["x"])
    assert 0.0 <= low_n <= 1.0
    assert 0.0 <= high_n <= 1.0
    assert high_n > low_n
    assert missing < high_n


def test_ses_asymptotic_limit_approaches_one_minus_q():
    score = compute_ses(0.07, 10_000_000, 100, {"x": 0.0}, ["x"])
    assert math.isclose(score, 0.93, rel_tol=1e-4)


def test_clopper_pearson_interval_contains_observed_rate():
    lower, upper = clopper_pearson_interval(3, 20, confidence=0.95)
    assert lower <= 3 / 20 <= upper


def test_sequential_permutation_accepts_and_rejects_early():
    accept = sequential_p_value_from_exceedances([0] * 50, threshold=0.05, batch_size=20, b_max=1000)
    reject = sequential_p_value_from_exceedances([10] * 50, threshold=0.05, batch_size=20, b_max=1000)
    assert accept["decision"] in {"accept_early", "accept_at_max"}
    assert reject["decision"] == "reject_early"
    assert accept["permutations_used"] <= 1000
    assert reject["permutations_used"] <= 1000


def test_inverse_power_recommender_reaches_target_power():
    result = minimum_n_for_power(pi0=0.95, pi1=0.98, alpha=0.05, target_power=0.80)
    assert result["n"] is not None
    assert result["power"] >= 0.80
    previous = exact_binomial_power(result["n"] - 1, pi0=0.95, pi1=0.98, alpha=0.05)
    assert previous["power"] < 0.80


def test_bh_q_values_are_order_consistent():
    q_values = benjamini_hochberg([0.001, 0.02, 0.7])
    assert q_values[0] <= q_values[1] <= q_values[2]
    assert all(0.0 <= q <= 1.0 for q in q_values)


def test_grouped_fdr_requires_group_and_rule_to_pass():
    rules = [
        {"rule_id": "a1", "column": "a", "raw_p_value": 0.001},
        {"rule_id": "a2", "column": "a", "raw_p_value": 0.04},
        {"rule_id": "b1", "column": "b", "raw_p_value": 0.8},
    ]
    corrected = grouped_fdr_correction(rules, alpha=0.05)
    assert corrected[0]["grouped_fdr_accepted"] is True
    assert corrected[2]["grouped_fdr_accepted"] is False
