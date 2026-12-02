import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.verdict import (  # noqa: E402
    certified_coverage,
    certify_rules,
    fisher_z_strength_pvalue,
    min_budget_sparse,
    wilks_min_sample_size,
    wilks_tolerance_pvalue,
)


def test_wilks_closed_form_matches_known_values():
    assert abs(wilks_tolerance_pvalue(59) - 0.1991) < 1e-3
    assert wilks_tolerance_pvalue(93) <= 0.05 < wilks_tolerance_pvalue(92)
    assert wilks_min_sample_size(0.95, 0.05) == 93


def test_wilks_matches_simulation():
    rng = np.random.default_rng(0)
    n, reps = 60, 20000
    u = rng.random((reps, n))
    cov = u.max(axis=1) - u.min(axis=1)
    assert abs((cov < 0.95).mean() - wilks_tolerance_pvalue(n)) < 0.01


def test_certified_coverage_is_inverse():
    for n in (30, 50, 200):
        g = certified_coverage(n)
        assert abs(wilks_tolerance_pvalue(n, g) - 0.05) < 1e-6


def test_fisher_z_strength():
    assert fisher_z_strength_pvalue(0.95, 50, 0.7) < 0.01
    assert fisher_z_strength_pvalue(0.72, 30, 0.7) > 0.3


def test_budget_bound_reduces_to_single_signal():
    assert min_budget_sparse(100, 0.05, s=1) == math.ceil(100 / 0.05) - 1
    assert min_budget_sparse(100, 0.05, s=100) == 19


def test_certify_rejects_small_range_and_accepts_large():
    rng = np.random.default_rng(1)
    small = pd.DataFrame({"x": rng.normal(size=60)})
    large = pd.DataFrame({"x": rng.normal(size=200)})
    rule = lambda df: {"rule_id": "r", "rule_type": "range", "column": "x",
                       "params": {"min": float(df.x.min()), "max": float(df.x.max())}}
    assert not certify_rules([rule(small)], small)["accepted_rules"]
    out = certify_rules([rule(large)], large)["accepted_rules"]
    assert out and out[0]["certified_coverage"] > 0.95


def test_fd_agreement_ignores_singletons_and_certifies_repeated_groups():
    from src.verdict import fd_agreement_pvalue
    # every LHS value appears once: no evidence at all
    singletons = pd.DataFrame({"a": range(100), "b": range(100)})
    assert fd_agreement_pvalue(singletons, "a", "b")[0] == 1.0
    # 5 LHS values, 40 rows each, exact dependency: strong evidence
    a = np.repeat(np.arange(5), 40)
    exact = pd.DataFrame({"a": a, "b": a * 10})
    p, rate, trials = fd_agreement_pvalue(exact, "a", "b")
    assert trials == 195 and rate == 1.0 and p < 1e-3
    # 30% of rows disagree: not certified
    rng = np.random.default_rng(0)
    noisy = exact.copy()
    flip = rng.random(len(noisy)) < 0.3
    noisy.loc[flip, "b"] = -1
    assert fd_agreement_pvalue(noisy, "a", "b")[0] > 0.05


def test_deequ_port_rules_and_canonical_domain():
    from experiments.baselines.deequ_style_baseline import run_deequ_style_baseline, canon
    df = pd.DataFrame({"code": [1, 2, 2, 3, 3, 3] * 10, "amount": [0.5, 1.0, 2.0, 3.0, 4.0, 5.0] * 10,
                       "city": ["a", "b", "b", "c", "c", "c"] * 10})
    rules = {(r["rule_type"], r["column"]) for r in run_deequ_style_baseline(df)}
    assert ("not_null", "city") in rules and ("positive", "amount") in rules
    assert ("domain", "code") in rules and ("domain", "city") in rules
    assert not any(t == "range" for t, _ in rules)          # Deequ default rules propose no ranges
    assert list(canon(pd.Series([39.0, 39, "39"]))) == ["39", "39", "39"]


def test_split_domain_certificate_valid_and_powerful():
    import numpy as np
    import pandas as pd
    from src.verdict import split_domain_pvalue
    rng = np.random.default_rng(1)
    # many rare categories: the observed domain covers well under 95%, so certification must be rare
    false = sum(split_domain_pvalue(pd.Series(rng.integers(0, 400, 150)))[0] < 0.05 for _ in range(200))
    assert false <= 20
    # five common categories: certified from 150 rows
    assert split_domain_pvalue(pd.Series(rng.integers(0, 5, 150)))[0] < 0.05
    # too few rows: two thirds of 80 rows cannot certify 95% coverage (0.95**54 > 0.05)
    assert split_domain_pvalue(pd.Series(rng.integers(0, 3, 80)))[0] > 0.05
    assert split_domain_pvalue(pd.Series(rng.integers(0, 3, 100)))[0] < 0.05


def test_graded_certificates():
    import numpy as np
    import pandas as pd
    from src.verdict import clopper_pearson_lower, graded_certify, graded_coverage
    assert abs(clopper_pearson_lower(30, 30) - 0.05 ** (1 / 30)) < 1e-9
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=30)})
    rule = {"rule_id": "r", "rule_type": "range", "column": "x",
            "params": {"min": float(df.x.min()), "max": float(df.x.max())}}
    assert abs(graded_coverage(rule, df) - 0.851) < 1e-3
    out = graded_certify([rule], df)["accepted_rules"]
    assert len(out) == 1 and out[0]["certificate"] == "graded" and out[0]["claimed_coverage"] < 0.95
    # Monte Carlo: the graded claim for a min-max range fails in at most about alpha of samples
    fails = 0
    for _ in range(2000):
        x = rng.uniform(size=30)
        fails += (x.max() - x.min()) < 0.851  # true coverage under U(0,1)
    assert fails / 2000 <= 0.065


def test_split_fd_and_nonneg_candidates():
    import numpy as np
    import pandas as pd
    from src.verdict import certify_rules, fd_split_candidates, nonnegativity_candidates
    rng = np.random.default_rng(3)
    a = rng.integers(0, 4, 400)
    df = pd.DataFrame({"a": a, "b": a * 10, "c": rng.normal(size=400), "d": rng.uniform(0, 5, 400)})
    cands = fd_split_candidates(df)
    assert any(r["columns"] == ["a", "b"] for r in cands)
    acc = certify_rules(cands, df)["accepted_rules"]
    assert any(r["columns"] == ["a", "b"] and r["calibration_method"] == "split_fd_row_agreement_test" for r in acc)
    cols = {r["column"] for r in nonnegativity_candidates(df)}
    assert "d" in cols and "c" not in cols


def test_dependent_thinning_refuses_strong_autocorrelation():
    import numpy as np
    import pandas as pd
    from src.verdict import certify_dependent, dependence_block_length
    rng = np.random.default_rng(5)
    iid = pd.DataFrame({"x": rng.normal(size=400)})
    assert dependence_block_length(iid)[0] <= 2
    x = np.zeros(300)
    for t in range(1, 300):
        x[t] = 0.98 * x[t - 1] + rng.normal()
    rule = {"rule_id": "r", "rule_type": "range", "column": "x", "params": {"min": float(x.min()), "max": float(x.max())}}
    res = certify_dependent([rule], pd.DataFrame({"x": x}))
    assert res["accepted_rules"] == []
