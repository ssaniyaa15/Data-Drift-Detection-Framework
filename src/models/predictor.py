"""Model inference utilities for production drift monitoring."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class ModelPredictor:
    """Load persisted calibrated model/preprocessor artifacts and score incoming batches."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        preprocessor_path: str | Path | None = None,
        target_col: str = "readmitted",
    ) -> None:
        """Initialize artifact paths and load model components."""
        project_root = Path(__file__).resolve().parents[2]
        default_processed_dir = project_root / "data" / "processed"

        self.model_path = Path(model_path) if model_path else default_processed_dir / "model.joblib"
        self.preprocessor_path = (
            Path(preprocessor_path) if preprocessor_path else default_processed_dir / "preprocessor.joblib"
        )
        self.target_col = target_col

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at: {self.model_path}")
        if not self.preprocessor_path.exists():
            raise FileNotFoundError(f"Preprocessor not found at: {self.preprocessor_path}")

        # model.joblib now stores a calibrated classifier wrapper for probability-corrected inference.
        self.model = joblib.load(self.model_path)
        self.preprocessor = joblib.load(self.preprocessor_path)

    def predict_proba(self, batch_df: pd.DataFrame) -> np.ndarray:
        """Return positive-class probabilities for an incoming batch.

        The method drops the target column (if present) before preprocessing and
        model inference.
        """
        cleaned_batch = batch_df.replace("?", np.nan).copy()
        if self.target_col in cleaned_batch.columns:
            cleaned_batch = cleaned_batch.drop(columns=[self.target_col])

        transformed_batch = self.preprocessor.transform(cleaned_batch)
        probabilities = self.model.predict_proba(transformed_batch)[:, 1]
        return probabilities
