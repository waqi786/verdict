"""Official Deequ constraint suggestions on the same samples as the 20-dataset hold-out.

Runs Amazon Deequ (via PyDeequ) on each training sample drawn exactly as in
experiments/population_holdout_benchmark_v2.py (rng = default_rng(10000*seed+n)), and writes one
JSON line per suggested constraint to results/deequ_official_suggestions.jsonl.
Evaluating those suggestions on the held-out rows is a separate step (same protocol as
run_deequ_style_baseline); this script only produces the official suggestions.

Environment (Java 11+, internet access to Maven Central for the jar):
  pip install pyspark==3.5.1 pydeequ==1.4.0 pandas numpy
  export SPARK_VERSION=3.5
  Spark config: spark.jars.packages = com.amazon.deequ:deequ:2.0.7-spark-3.5
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from pyspark.sql import SparkSession  # noqa: E402
from pydeequ.suggestions import ConstraintSuggestionRunner, DEFAULT  # noqa: E402

import experiments.population_holdout_benchmark_v2 as v2  # noqa: E402
from experiments.holdout_is_nocorr import V3_DATASETS  # noqa: E402

SIZES = [20, 30, 50, 60, 75, 90, 100, 150, 200, 300, 500]
SEEDS = range(int(os.environ.get("DEEQU_SEEDS", "12")))
OUT = os.path.join(ROOT, "results", "deequ_official_suggestions.jsonl")


def main():
    spark = (SparkSession.builder.appName("deequ-official")
             .config("spark.jars.packages", "com.amazon.deequ:deequ:2.0.7-spark-3.5")
             .config("spark.sql.legacy.allowUntypedScalaUDF", "true")
             .getOrCreate())
    with open(OUT, "w") as fh:
        for name in V3_DATASETS:
            full = v2.load(name)
            for n in SIZES:
                if n >= len(full) - 100:
                    continue
                for seed in SEEDS:
                    rng = np.random.default_rng(10_000 * seed + n)
                    idx = rng.permutation(len(full))
                    sample = full.iloc[idx[:n]].reset_index(drop=True)
                    sdf = spark.createDataFrame(sample.astype(str))
                    result = (ConstraintSuggestionRunner(spark).onData(sdf)
                              .addConstraintRule(DEFAULT()).run())
                    for sug in result["constraint_suggestions"]:
                        rec = {"dataset": name, "n": n, "seed": seed,
                               "column": sug.get("column_name"),
                               "constraint": sug.get("constraint_name"),
                               "description": sug.get("description"),
                               "code": sug.get("code_for_constraint")}
                        fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    print(name, n, seed, flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
