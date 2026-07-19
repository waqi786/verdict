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

