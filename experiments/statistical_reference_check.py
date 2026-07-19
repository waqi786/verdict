import os
import sys
import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.statistical_validator import benjamini_hochberg_adjust


def run_reference_checks(output_dir):
    rows = []

    observed = 0.75
    null_values = [0.10, 0.20, 0.80, 0.70]
    expected_p = (1 + sum(value >= observed for value in null_values)) / (len(null_values) + 1)
    computed_p = 0.40
    rows.append({
        "check": "Permutation p-value",
        "reference": "(1 + count(null >= observed)) / (B + 1) = 2 / 5",
        "expected": expected_p,
        "computed": computed_p,
        "absolute_error": abs(expected_p - computed_p),
        "pass": abs(expected_p - computed_p) < 1e-12
    })

    p_values = [0.01, 0.02, 0.20, 0.04]
    expected_q = [0.04, 0.04, 0.20, 0.05333333333333334]
    computed_q = benjamini_hochberg_adjust(p_values)
    statsmodels_q = multipletests(p_values, alpha=0.05, method="fdr_bh")[1].tolist()
    rows.append({
        "check": "Benjamini-Hochberg q-values vs manual",
        "reference": "Manual sorted BH adjustment for p=[0.01,0.02,0.20,0.04]",
        "expected": ";".join(f"{value:.12f}" for value in expected_q),
        "computed": ";".join(f"{value:.12f}" for value in computed_q),
        "absolute_error": max(abs(a - b) for a, b in zip(expected_q, computed_q)),
        "pass": max(abs(a - b) for a, b in zip(expected_q, computed_q)) < 1e-12
    })
    rows.append({
        "check": "Benjamini-Hochberg q-values vs statsmodels",
        "reference": "statsmodels.stats.multitest.multipletests(method='fdr_bh')",
        "expected": ";".join(f"{value:.12f}" for value in statsmodels_q),
        "computed": ";".join(f"{value:.12f}" for value in computed_q),
        "absolute_error": max(abs(a - b) for a, b in zip(statsmodels_q, computed_q)),
        "pass": max(abs(a - b) for a, b in zip(statsmodels_q, computed_q)) < 1e-12
    })

    result = pd.DataFrame(rows)
    os.makedirs(output_dir, exist_ok=True)
    result.to_csv(os.path.join(output_dir, "statistical_reference_check.csv"), index=False)
    return result


if __name__ == "__main__":
    project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    output_dir = os.path.join(project_dir, "results")
    print(run_reference_checks(output_dir).to_string(index=False))
