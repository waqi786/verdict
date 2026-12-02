"""Score in-sample and certified validation on the twelve-dataset labelled benchmark.

Uses exactly the same candidate generator, ground-truth files and rule-matching
function as experiments/experiment_runner.py, so the in-sample rows reproduce the
in-sample (VERDICT-IS) numbers and the certified rows isolate the effect of the
VERDICT certification layer. Output: results/labelled_benchmark_certified.csv
"""

import os
import sys
import time
import warnings

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from src.profiler import profile_dataframe  # noqa: E402
from src.rule_generator import generate_rules  # noqa: E402
from src.statistical_validator import validate_all_rules  # noqa: E402
from src.imputation_discount import apply_imputation_discount  # noqa: E402
from src.verdict import certify_rules  # noqa: E402
from experiments.experiment_runner import load_ground_truth, score_rules, rule_family  # noqa: E402

CORE = ["iris", "wine", "heart_disease", "titanic", "abalone", "breast_cancer", "diabetes",
        "digits", "linnerud", "german_credit", "adult_census", "air_quality"]


def main():
    rows = []
    for name in CORE:
        df = pd.read_csv(os.path.join(ROOT, "experiments", "datasets", f"{name}.csv"))
        truth = load_ground_truth(name)
        profile = profile_dataframe(df)
        candidates = generate_rules(df, profile)
        t0 = time.time()
        ins = validate_all_rules(candidates, df, n_permutations=30, alpha=0.05)["accepted_rules"]
        ins = apply_imputation_discount(ins, df)
        t_ins = time.time() - t0
        t0 = time.time()
        cert = certify_rules(candidates, df, profile=profile, n_permutations=30, alpha=0.05)["accepted_rules"]
        t_cert = time.time() - t0
        for method, rules, secs in [("VERDICT-IS (in-sample)", ins, t_ins), ("VERDICT (certified)", cert, t_cert)]:
            for family in ["all", "single_column", "cross_column"]:
                sel_rules = rules if family == "all" else [r for r in rules if rule_family(r) == family]
                sel_truth = truth if family == "all" else [r for r in truth if rule_family(r) == family]
                if family != "all" and not sel_truth:
                    continue
                p, r, f1, fpr, tp, fp, fn = score_rules(sel_rules, sel_truth)
                rows.append({"dataset": name, "rows": len(df), "method": method, "family": family,
                             "precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn,
                             "accepted": len(sel_rules), "seconds": secs})
        print(name, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "results", "labelled_benchmark_certified.csv"), index=False)
    print(out[out.family == "all"].groupby("method")[["precision", "recall", "f1"]].mean().round(3))
    print(out[out.family == "cross_column"].groupby("method")[["precision", "recall", "f1"]].mean().round(3))


if __name__ == "__main__":
    main()
