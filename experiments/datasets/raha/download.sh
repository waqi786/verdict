#!/usr/bin/env bash
# Downloads the dirty/clean table pairs distributed with Raha (Mahdavi et al., SIGMOD 2019;
# https://github.com/BigDaMa/raha, Apache-2.0) used by experiments/real_error_benchmark.py.
set -euo pipefail
cd "$(dirname "$0")"
for d in hospital flights beers rayyan movies_1 tax; do
  for f in dirty clean; do
    curl -sSfL -o "${d}_${f}.csv" "https://raw.githubusercontent.com/BigDaMa/raha/master/datasets/${d}/${f}.csv"
  done
done
sha256sum *.csv > SHA256SUMS.txt
echo "done"
