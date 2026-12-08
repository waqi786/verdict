"""VERDICT-G (graded certificates, ranges advisory) on the 20-dataset default grid: same samples, held-out
rows and injected errors as results/holdout_v3_runs.csv. Reuses holdout_v2_graded.py; only the dataset list
and output paths differ.
Outputs: results/holdout_v3_graded.csv and results/graded_calibration_v3.csv
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import experiments.holdout_v2_graded as gr  # noqa: E402
import experiments.population_holdout_benchmark_v2 as v2  # noqa: E402
from experiments.holdout_is_nocorr import V3_DATASETS  # noqa: E402

if __name__ == "__main__":
    v2.DATASETS = V3_DATASETS
    sys.argv = [sys.argv[0], "--workers", "2", "--no-graded-ranges", "--method", "VERDICT-G",
                "--out", os.path.join(ROOT, "results", "holdout_v3_graded.csv"),
                "--calib", os.path.join(ROOT, "results", "graded_calibration_v3.csv")]
    gr.main()
