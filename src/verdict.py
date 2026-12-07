"""VERDICT: certified validation of data-derived quality rules.

VERDICT = Validated Evidence-bounded Rule Discovery In Compact Tables.

The in-sample validator (VERDICT-IS) tests every data-derived rule on the same rows
that produced it. For range rules built from the sample minimum and maximum the
in-sample satisfaction is always 1.0, so the exact binomial test certifies the
rule as soon as pi0**n < alpha (n >= 59 for pi0 = 0.95), although the coverage
of the min-max interval on future rows is random. This module replaces that
step with claim-matched, selection-aware evidence:

* range rules  -> distribution-free order-statistic (Wilks) tolerance p-value
* correlation  -> one-sided Fisher-z test of the claimed strength |rho| >= rho0
* uniqueness   -> not certifiable from a sample unless the column is an identifier
* dependencies -> exact binomial test of row-level agreement within repeated LHS groups
* other rules  -> the original exact / permutation tests

All p-values are then corrected with Benjamini-Hochberg, exactly as before.
"""

import math

import numpy as np
from src.profiler import profile_dataframe
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import beta, binom, norm

from src.statistical_validator import (
    benjamini_hochberg_adjust,
    binomial_test_single_column,
    permutation_test_cross_column,
    permutation_test_functional_dependency,
    evaluate_rule,
)

ROW_LEVEL_EXACT = ["not_null", "regex", "type", "positive"]


def wilks_tolerance_pvalue(n, coverage=0.95):
    """P(coverage of [X_(1), X_(n)] < coverage) for n continuous exchangeable draws.

    The coverage of the sample min-max interval follows Beta(n - 1, 2), so
    P(C < g) = n g^(n-1) - (n-1) g^n. For discrete data the coverage is
    stochastically larger, so the value is conservative.
    """
    n = int(n)
    if n < 2:
        return 1.0
    g = float(coverage)
    value = n * g ** (n - 1) - (n - 1) * g ** n
    return float(min(max(value, 0.0), 1.0))


def certified_coverage(n, confidence=0.95):
    """Largest coverage g such that the min-max range covers >= g with the given confidence."""
    n = int(n)
    if n < 2:
        return 0.0
    delta = 1.0 - float(confidence)
    f = lambda g: wilks_tolerance_pvalue(n, g) - delta
    if f(1e-9) > 0:
        return 0.0
    return float(brentq(f, 1e-9, 1 - 1e-12))


def wilks_min_sample_size(coverage=0.95, alpha=0.05):
    """Smallest n for which a min-max range rule can be certified."""
    n = 2
    while wilks_tolerance_pvalue(n, coverage) > alpha:
        n += 1
    return n


def fisher_z_strength_pvalue(r, n, rho0=0.7):
    """One-sided test of H0: |rho| <= rho0 against H1: |rho| > rho0."""
    n = int(n)
    if n <= 3 or not np.isfinite(r):
        return 1.0
    r = min(abs(float(r)), 0.999999)
    z = (math.atanh(r) - math.atanh(rho0)) * math.sqrt(n - 3)
    return float(1.0 - norm.cdf(z))


def fd_agreement_pvalue(df, lhs, rhs, agreement=0.95):
    """Claim-matched test for a functional dependency lhs -> rhs.

    Only rows that could contradict the dependency carry evidence. Within each
    LHS group (rows in table order), the first row fixes the group's value and
    every later row is a trial that succeeds when it repeats that value;
    singleton groups contribute nothing. For exchangeable rows, the trials of a
    group are independent given its first value, each with success probability
    at most the group's largest RHS share. So if no group has an RHS value with
    share above `agreement`, K is stochastically no larger than
    Bin(N, agreement), and P(Bin(N, agreement) >= K) is a valid p-value.
    Returns (p_value, agreement_rate, trials).
    """
    sub = df[[lhs, rhs]].dropna()
    if sub.empty:
        return 1.0, 0.0, 0
    first = sub.groupby(lhs, sort=False)[rhs].transform("first")
    position = sub.groupby(lhs, sort=False).cumcount()
    later = position > 0
    trials = int(later.sum())
    if trials == 0:
        return 1.0, 0.0, 0
    agree = int((sub.loc[later, rhs] == first[later]).sum())
    return float(binom.sf(agree - 1, trials, agreement)), agree / trials, trials


def _canon_values(series):
    """String form of values; integral floats lose their trailing .0 (39.0 -> "39")."""
    return series.map(lambda v: str(int(v)) if isinstance(v, float) and float(v).is_integer() else str(v))


def split_domain_pvalue(series, null_rate=0.95, seed=0):
    """Split-sample certificate for a data-derived domain rule (Proposition 3).

    The deployed domain D is the set of all values seen in the sample. A random half A
    builds D_A, a subset of D; the other half B, independent of D_A given A, tests
    H0: P(X in D_A) < null_rate with an exact binomial test. Rejecting H0 certifies
    P(X in D) >= P(X in D_A) >= null_rate, because D_A is contained in D.
    Returns (p_value, share of B inside D_A, |B|).
    """
    vals = _canon_values(series.dropna()).reset_index(drop=True)
    n = len(vals)
    if n < 2:
        return 1.0, 0.0, 0
    order = np.random.default_rng(seed).permutation(n)
    cut = n // 3
    part_a, part_b = vals.iloc[order[:cut]], vals.iloc[order[cut:]]
    k = int(part_b.isin(set(part_a)).sum())
    return float(binom.sf(k - 1, len(part_b), null_rate)), k / len(part_b), int(len(part_b))


def _split_index(n, frac, seed):
    order = np.random.default_rng(seed).permutation(n)
    cut = int(n * frac)
    return order[:cut], order[cut:]


def fd_split_candidates(df, frac=0.5, seed=1):
    """Dependency candidates proposed from a random part A of the rows only.

    They are tested on the complementary part B (split_fd_row_agreement_test), so the pair is
    fixed before the test data are seen and Proposition 3 applies exactly, with no selection.
    """
    from src.rule_generator import generate_dependency_rules
    part_a, _ = _split_index(len(df), frac, seed)
    rules, _ = generate_dependency_rules(df.iloc[part_a].reset_index(drop=True), 0)
    for i, r in enumerate(rules):
        r["rule_id"] = f"verdict_split_fd_{i:03d}"
        r["params"] = {"split_fd": True, "split_frac": frac, "split_seed": seed}
    return rules


def domain_candidates(df, max_distinct=120):
    """Data-derived domain candidates for categorical, boolean and integer columns."""
    rules = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_float_dtype(s):
            continue
        clean = s.dropna()
        distinct = clean.nunique()
        if len(clean) < 2 or distinct > max_distinct or distinct > len(clean) / 2:
            continue
        values = sorted(set(_canon_values(clean)))
        rules.append({"rule_id": f"verdict_domain_{col}", "rule_type": "domain", "column": col,
                      "params": {"values": values, "derived_from_sample": True},
                      "rule_text": f"{col} takes one of its {len(values)} observed values"})
    return rules


def _test_rule(rule, df, n_permutations, null_rate, profile):
    rtype = rule.get("rule_type")
    extra = {}
    if rtype == "range":
        n = int(df[rule["column"]].notna().sum())
        observed = evaluate_rule(rule, df)
        if observed < 1.0:
            # a range rule that is already violated in-sample is tested exactly
            p_value, observed = binomial_test_single_column(rule, df, null_rate=null_rate)
            method = "exact_binomial_quality_test"
        else:
            p_value = wilks_tolerance_pvalue(n, null_rate)
            method = "wilks_order_statistic_tolerance"
        extra["certified_coverage"] = certified_coverage(n)
    elif rtype == "domain" and rule.get("params", {}).get("derived_from_sample"):
        p_value, observed, n_test = split_domain_pvalue(df[rule["column"]], null_rate=null_rate)
        method = "split_sample_domain_test"
        extra["domain_test_rows"] = int(n_test)
    elif rtype == "domain":
        values = set(str(v) for v in rule.get("params", {}).get("values", []))
        col = df[rule["column"]].dropna()
        canon = col.map(lambda v: str(int(v)) if isinstance(v, float) and v.is_integer() else str(v))
        k, n = int(canon.isin(values).sum()), int(len(canon))
        observed = k / n if n else 0.0
        p_value = float(binom.sf(k - 1, n, null_rate)) if n else 1.0
        method = "exact_binomial_domain_test"
    elif rtype in ROW_LEVEL_EXACT:
        p_value, observed = binomial_test_single_column(rule, df, null_rate=null_rate)
        method = "exact_binomial_quality_test"
    elif rtype == "unique":
        observed = evaluate_rule(rule, df)
        semantic = (profile or {}).get(rule.get("column"), {}).get("semantic_type")
        if semantic == "id":
            p_value, observed = binomial_test_single_column(rule, df, null_rate=null_rate)
            method = "exact_binomial_identifier_test"
        else:
            p_value = 1.0
            method = "uniqueness_not_certifiable_from_sample"
    elif rtype == "correlation":
        col_a, col_b = rule["columns"]
        values = df[[col_a, col_b]].dropna()
        observed = float(abs(values[col_a].corr(values[col_b]))) if len(values) >= 3 else 0.0
        rho0 = float(rule.get("params", {}).get("min_correlation", 0.7))
        p_value = fisher_z_strength_pvalue(observed, len(values), rho0)
        method = "fisher_z_claim_matched_strength_test"
    elif rtype == "functional_dependency" and rule.get("params", {}).get("split_fd"):
        cols = rule["columns"]
        _, part_b = _split_index(len(df), rule["params"]["split_frac"], rule["params"]["split_seed"])
        p_value, observed, trials = fd_agreement_pvalue(df.iloc[part_b], cols[0], cols[-1], agreement=null_rate)
        method = "split_fd_row_agreement_test"
        extra["fd_agreement_trials"] = int(trials)
    elif rtype == "functional_dependency":
        cols = rule["columns"]
        p_value, observed, trials = fd_agreement_pvalue(df, cols[0], cols[-1], agreement=null_rate)
        method = "fd_row_agreement_binomial_test"
        extra["fd_agreement_trials"] = int(trials)
    else:
        p_value, observed = permutation_test_cross_column(rule, df, n_permutations=n_permutations)
        method = "cross_column_permutation_test"
    return float(p_value), float(observed), method, extra


def certify_rules(candidate_rules, df, profile=None, n_permutations=200, alpha=0.05, null_rate=0.95,
                  allow_correlation=False):
    """Validate candidate rules with VERDICT's claim-matched tests and BH-FDR.

    Correlation candidates are dropped unless allow_correlation=True: the Fisher-z
    strength test is asymptotic, is applied to the sample that proposed the pair,
    and failed on heavy-tailed wide tables (see the limitations section of the paper).
    """
    if not allow_correlation:
        candidate_rules = [r for r in candidate_rules if r.get("rule_type") != "correlation"]
    tested = []
    for rule in candidate_rules:
        p_value, observed, method, extra = _test_rule(rule, df, n_permutations, null_rate, profile)
        result = dict(rule)
        result.update({
            "raw_p_value": p_value,
            "observed_statistic": observed,
            "calibration_method": method,
            "sample_size": int(len(df)),
            "n_permutations": int(n_permutations),
        })
        result.update(extra)
        tested.append(result)
    q_values = benjamini_hochberg_adjust([r["raw_p_value"] for r in tested]) if tested else []
    accepted, rejected = [], []
    for result, q in zip(tested, q_values):
        result["q_value"] = float(q)
        result["confidence_score"] = float(max(0.0, min(1.0, 1.0 - q)))
        result["accepted"] = bool(q < alpha)
        (accepted if result["accepted"] else rejected).append(result)
    return {"accepted_rules": accepted, "rejected_rules": rejected, "tested_rules": tested}


def min_budget_sparse(m, alpha=0.05, s=1):
    """Necessary permutation budget under BH when at most s p-values can be <= alpha.

    Any BH discovery set R satisfies p_(R) <= R alpha / m <= alpha, so R <= s and
    1/(B+1) <= s alpha / m. Hence B >= m / (s alpha) - 1. With s = 1 this is the
    single-signal bound; with s = m it is the universal bound B >= 1/alpha - 1.
    """
    if m <= 0:
        return 0
    s = max(1, min(int(s), int(m)))
    return int(math.ceil(m / (s * alpha)) - 1)


GRADED_TYPES = {"range", "not_null", "type", "regex", "positive", "domain"}


def clopper_pearson_lower(k, n, alpha=0.05):
    """One-sided (1 - alpha) Clopper-Pearson lower confidence bound for a binomial rate."""
    if n <= 0 or k <= 0:
        return 0.0
    return float(beta.ppf(alpha, k, n - k + 1))


def graded_coverage(rule, df, alpha=0.05):
    """Largest coverage the sample certifies for a single-column rule at confidence 1 - alpha.

    Ranges that hold in-sample use the order-statistic bound gamma*(n) (Corollary 1); domains
    derived from the sample use the split certificate (Proposition 2) on the held-back two
    thirds; fixed row predicates use the Clopper-Pearson lower bound, the inversion of the
    exact binomial test.
    """
    rtype = rule.get("rule_type")
    col = rule.get("column")
    if rtype not in GRADED_TYPES or col not in df.columns:
        return 0.0
    if rtype == "range" and evaluate_rule(rule, df) >= 1.0:
        return certified_coverage(int(df[col].notna().sum()), 1.0 - alpha)
    if rtype == "domain" and rule.get("params", {}).get("derived_from_sample"):
        vals = _canon_values(df[col].dropna()).reset_index(drop=True)
        n = len(vals)
        if n < 3:
            return 0.0
        order = np.random.default_rng(0).permutation(n)
        cut = n // 3
        part_a, part_b = vals.iloc[order[:cut]], vals.iloc[order[cut:]]
        return clopper_pearson_lower(int(part_b.isin(set(part_a)).sum()), len(part_b), alpha)
    if rtype == "domain":
        values = set(str(v) for v in rule.get("params", {}).get("values", []))
        vals = _canon_values(df[col].dropna())
        return clopper_pearson_lower(int(vals.isin(values).sum()), len(vals), alpha)
    n = int(len(df)) if rtype == "not_null" else int(df[col].notna().sum())
    k = int(round(evaluate_rule(rule, df) * n))
    return clopper_pearson_lower(k, n, alpha)


def graded_certify(candidate_rules, df, profile=None, n_permutations=200, alpha=0.05, null_rate=0.95,
                   min_coverage=0.75, graded_types=None):
    """VERDICT-G: certify at pi0 where possible, otherwise state the coverage the data support.

    Rules certified by certify_rules keep the claim null_rate. A single-column candidate that
    cannot be certified at null_rate is still returned when its certified coverage (a per-rule
    1 - alpha lower confidence bound, see graded_coverage) is at least min_coverage; its claim is
    that coverage, never null_rate.
    """
    res = certify_rules(candidate_rules, df, profile=profile, n_permutations=n_permutations,
                        alpha=alpha, null_rate=null_rate)
    accepted = []
    for rule in res["accepted_rules"]:
        r = dict(rule)
        r["claimed_coverage"] = float(null_rate)
        r["certificate"] = "full"
        accepted.append(r)
    types = GRADED_TYPES if graded_types is None else set(graded_types)
    for rule in res["rejected_rules"]:
        if rule.get("rule_type") not in types:
            continue
        g = graded_coverage(rule, df, alpha=alpha)
        if g >= min_coverage:
            r = dict(rule)
            r["claimed_coverage"] = min(float(g), float(null_rate))
            r["certificate"] = "graded"
            r["accepted"] = True
            accepted.append(r)
    return {"accepted_rules": accepted, "rejected_rules": [r for r in res["rejected_rules"]
                                                          if r["rule_id"] not in {a["rule_id"] for a in accepted}]}


def nonnegativity_candidates(df):
    """One-sided candidates X >= 0 for numeric columns whose sample minimum is non-negative.

    The coverage of a one-sided data-derived bound is Beta(n, 1), so the exact binomial test is
    valid for it (Remark 1); such rules are certifiable at 0.95 from n = 59.
    """
    rules = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            clean = s.dropna()
            if len(clean) and float(clean.min()) >= 0:
                rules.append({"rule_id": f"verdict_nonneg_{col}", "rule_type": "positive", "column": col,
                              "params": {"min": 0}, "rule_text": f"{col} is non-negative"})
    return rules


def dependence_block_length(df, threshold=0.1, max_fraction=0.1):
    """Thinning step b for time-ordered rows: the smallest lag at which every numeric column's
    rank autocorrelation falls below `threshold` (b = 1 for exchangeable rows).

    Capped so that at least 1 / max_fraction thinned rows remain; when the cap binds, the
    returned flag `capped` tells the caller that independence was not reached.
    """
    n = len(df)
    cap = max(1, int(n * max_fraction))
    cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
            and df[c].nunique() > 2]
    if not cols or n < 10:
        return 1, False
    ranks = df[cols].rank(pct=True)
    for b in range(1, cap + 1):
        ok = True
        for c in cols:
            x = ranks[c].values
            a, z = x[:-b], x[b:]
            m = ~(np.isnan(a) | np.isnan(z))
            if m.sum() < 5:
                continue
            if np.std(a[m]) == 0 or np.std(z[m]) == 0:
                continue
            if abs(np.corrcoef(a[m], z[m])[0, 1]) >= threshold:
                ok = False
                break
        if ok:
            return b, False
    return cap + 1, True


def certify_dependent(candidate_rules, df, n_permutations=200, alpha=0.05, null_rate=0.95, threshold=0.1):
    """VERDICT-T: certification for time-ordered rows by thinning (Proposition 5).

    Rows t, t + b, t + 2b, ... of a stationary m-dependent sequence with b > m are i.i.d. from
    the marginal law, so every test of VERDICT is exact on them. Candidates are proposed from
    all rows; because a deployed range or domain contains the corresponding rule of the thinned
    rows, its certificate carries over. If the autocorrelation never falls below `threshold`
    within the cap, nothing is certified.
    """
    b, capped = dependence_block_length(df, threshold=threshold)
    if capped:
        return {"accepted_rules": [], "rejected_rules": list(candidate_rules), "block_length": b, "capped": True}
    thin = df.iloc[::b].reset_index(drop=True)
    res = certify_rules(candidate_rules, thin, profile_dataframe(thin), n_permutations=n_permutations,
                        alpha=alpha, null_rate=null_rate)
    res["block_length"], res["capped"] = b, False
    return res
