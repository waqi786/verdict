# Dataset Notes

SmallDQ uses verified public tabular datasets from scikit-learn, UCI Machine Learning Repository, and other public sources. Dataset names, expected shapes, and source links are recorded in:

- `dataset_audit.json`
- `dataset_provenance.json`

## Included in the Repository

Most datasets used in the experiments are included under `experiments/datasets/` because they are small enough for normal GitHub storage.

## Large Dataset Handling

`covertype.csv` is not committed as a raw CSV because it is larger than GitHub's standard 100 MB single-file limit. The loader in `src/utils.py` obtains it through:

```python
sklearn.datasets.fetch_covtype
```

This keeps the repository pushable while preserving the ability to reproduce the large-scale probe.

## Provenance

The dataset audit files record the expected row and column counts used during verification. If a public source changes, use the cached metadata to identify the mismatch before rerunning experiments.


## Datasets added for the 14-dataset hold-out benchmark (December 2026)

| File | Rows x columns | Source |
|---|---|---|
| `diamonds.csv` | 53,940 x 10 | seaborn-data repository (`mwaskom/seaborn-data`, `diamonds.csv`) |
| `nyc_taxis.csv` | 6,433 x 14 | seaborn-data repository (`taxis.csv`), NYC TLC trip records subset |
| `magic.csv` | 19,020 x 11 | PMLB (`EpistasisLab/pmlb`, `magic`), UCI MAGIC Gamma Telescope |
| `letter.csv` | 20,000 x 17 | PMLB (`letter`), UCI Letter Recognition |
| `nursery.csv` | 12,958 x 9 | PMLB (`nursery`), UCI Nursery; categorical attributes stored as integer codes |
| `shuttle.csv` | 58,000 x 10 | PMLB (`shuttle`), UCI Statlog Shuttle |

Files were downloaded unchanged (PMLB `.tsv.gz` converted to CSV, including the
`target` column). Citations: Olson et al., BioData Mining 10:36 (2017); Waskom,
JOSS 6(60):3021 (2021).

## Real-error tables (Raha benchmark)

`experiments/real_error_benchmark.py` uses the six dirty/clean table pairs distributed with
the Raha error-detection system (Mahdavi et al., SIGMOD 2019, doi:10.1145/3299869.3324956;
https://github.com/BigDaMa/raha, Apache-2.0): hospital, flights, beers, rayyan, movies_1 and
tax. They are not committed (tax alone is 29 MB); run
`bash experiments/datasets/raha/download.sh`, which fetches them from GitHub and writes
`SHA256SUMS.txt`. The checksums of the files used in the paper are committed in the same folder.
A row counts as erroneous when any cell differs between the dirty and the clean table.
