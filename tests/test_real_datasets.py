import os
import sys
import pandas as pd
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import DATASET_SOURCES


def test_saved_dataset_shapes_match_expected_sources():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "experiments", "datasets"))
    for name, expected in DATASET_SOURCES.items():
        path = os.path.join(base_dir, f"{name}.csv")
        if name == "covertype" and not os.path.exists(path):
            pytest.skip("Forest CoverType is documented in provenance but not committed as a raw CSV.")
        df = pd.read_csv(path)
        assert df.shape == (expected["rows"], expected["columns"])
