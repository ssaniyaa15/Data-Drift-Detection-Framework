"""Unit tests for clinical preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from src.preprocessing.pipeline import ClinicalPreprocessor


def _to_dense(array_like: object) -> np.ndarray:
    """Convert sparse/dense feature matrix to a dense ndarray."""
    if sparse.issparse(array_like):
        return array_like.toarray()
    return np.asarray(array_like)


def test_clinical_preprocessor_handles_missing_and_target_encoding(tmp_path) -> None:
    """Preprocessor should handle '?' markers and map readmitted labels correctly."""
    reference_df = pd.DataFrame(
        {
            "encounter_id": [1, 2, 3, 4, 5, 6],
            "num_lab_procedures": [41.0, 59.0, np.nan, 36.0, 44.0, 50.0],
            "diag_1": ["250.83", "?", "276", "414", "428", "250.83"],
            "race": ["Caucasian", "AfricanAmerican", "?", "Caucasian", "Asian", "Hispanic"],
            "readmitted": ["<30", ">30", "NO", "<30", "NO", ">30"],
        }
    )
    reference_df = reference_df.replace("?", np.nan)

    preprocessor = ClinicalPreprocessor(processed_data_dir=tmp_path)
    transformed_X, encoded_y = preprocessor.fit_transform(reference_df)

    dense_X = _to_dense(transformed_X)
    assert dense_X.shape[0] == len(reference_df)
    assert not np.isnan(dense_X).any()
    assert encoded_y.tolist() == [1, 0, 0, 1, 0, 0]
