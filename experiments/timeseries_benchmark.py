"""Time-ordered table: rules mined from n consecutive hourly rows, judged on the next rows.

Data: Beijing PM2.5 hourly records 2010-2014 (UCI; 43,824 rows; PM2.5, dew point,
temperature, pressure, wind direction and speed, snow and rain hours). The calendar columns
year, month, day and the row number are dropped. For each n and seed, a random start gives n
consecutive rows as the mining sample and the next 2,000 rows (about 12 weeks) as the
incoming data. VERDICT-T thins the sample by the estimated dependence length (Proposition 5).
Output: results/timeseries_runs.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from src.profiler import profile_dataframe  # noqa: E402
from src.rule_generator import generate_rules  # noqa: E402
from src.statistical_validator import validate_all_rules  # noqa: E402
from src.verdict import certify_dependent, certify_rules, domain_candidates  # noqa: E402
from experiments.baselines.heuristic_baseline import run_heuristic_baseline  # noqa: E402
from experiments.baselines.deequ_style_baseline import run_deequ_style_baseline  # noqa: E402
import experiments.population_holdout_benchmark_v2 as v2  # noqa: E402

FUTURE = 2000


def load():
    d = pd.read_csv(os.path.join(ROOT, "experiments", "datasets", "timeseries", "beijing_pm25.csv"))
    return d.drop(columns=["No", "year", "month", "day"]).rename(columns={"pm2.5": "pm25"})


def main():
    full = load()
    rows = []
    for n in (200, 500, 1000, 2000):
        for seed in range(10):
            rng = np.random.default_rng(1000 * seed + n)
            start = int(rng.integers(0, len(full) - n - FUTURE))
            sample = full.iloc[start:start + n].reset_index(drop=True)
            future = full.iloc[start + n:start + n + FUTURE].reset_index(drop=True)
            profile = profile_dataframe(sample)
            cands = generate_rules(sample, profile) + domain_candidates(sample)
            dep = certify_dependent(cands, sample)
            methods = {
                "Heuristic profiling": run_heuristic_baseline(sample),
                "Deequ-style suggestion": run_deequ_style_baseline(sample),
                "SmallDQ in-sample": validate_all_rules(generate_rules(sample, profile), sample, n_permutations=200)["accepted_rules"],
                "VERDICT+D (i.i.d. tests)": certify_rules(cands, sample, profile)["accepted_rules"],
                "VERDICT-T (thinned)": dep["accepted_rules"],
            }
            for m, acc in methods.items():
                valid = []
                alarm = np.zeros(len(future), dtype=bool)
                for r in acc:
                    try:
                        valid.append(bool(v2.valid_on(r, future)))
                    except Exception:
                        valid.append(False)
                    if r.get("rule_type") in v2.ROW_LEVEL:
                        try:
                            f = v2.row_flags(r, future, sample)
                        except Exception:
                            f = None
                        if f is not None:
                            alarm |= np.asarray(f, dtype=bool)
                rows.append({"n": n, "seed": seed, "start": start, "method": m, "accepted": len(acc),
                             "invalid": len(valid) - sum(valid), "alarm_rate": float(alarm.mean()),
                             "block_length": dep["block_length"], "capped": dep["capped"]})
            print(n, seed, dep["block_length"], dep["capped"], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(ROOT, "results", "timeseries_runs.csv"), index=False)
    g = d.groupby(["n", "method"]).agg(acc=("accepted", "sum"), inv=("invalid", "sum"), alarm=("alarm_rate", "mean"))
    g["fdp_%"] = 100 * g.inv / g.acc.clip(lower=1)
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
