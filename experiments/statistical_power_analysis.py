import os

import pandas as pd
from scipy.stats import binom, binomtest


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULT_DIR = os.path.join(PROJECT_DIR, "results")


def rejection_threshold(n, null_rate=0.95, alpha=0.05):
    for successes in range(n + 1):
        p_value = binomtest(successes, n, null_rate, alternative="greater").pvalue
        if p_value < alpha:
            return successes, float(p_value)
    return None, 1.0


def single_column_power(n, alternative_rate, null_rate=0.95, alpha=0.05):
    threshold, threshold_p_value = rejection_threshold(n, null_rate=null_rate, alpha=alpha)
    if threshold is None:
        return {
            "sample_size": int(n),
            "alternative_rate": float(alternative_rate),
            "null_rate": float(null_rate),
            "alpha": float(alpha),
            "rejection_success_threshold": "none",
            "threshold_p_value": float(threshold_p_value),
            "power": 0.0,
        }
    power = float(binom.sf(threshold - 1, n, alternative_rate))
    return {
        "sample_size": int(n),
        "alternative_rate": float(alternative_rate),
        "null_rate": float(null_rate),
        "alpha": float(alpha),
        "rejection_success_threshold": int(threshold),
        "threshold_p_value": float(threshold_p_value),
        "power": power,
    }


def run_power_analysis():
    os.makedirs(RESULT_DIR, exist_ok=True)
    rows = []
    for n in [30, 50, 100, 200, 500]:
        for alternative_rate in [0.98, 0.99, 1.00]:
            rows.append(single_column_power(n, alternative_rate))
    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(RESULT_DIR, "statistical_power_single_column.csv"), index=False)
    return result


if __name__ == "__main__":
    print(run_power_analysis().to_string(index=False))
