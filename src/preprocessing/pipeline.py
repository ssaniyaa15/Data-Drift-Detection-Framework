"""Preprocessing pipeline for clinical drift detection data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def get_feature_names(feature_names_path: str | Path | None = None) -> list[str]:
    """Load persisted transformed feature names from disk."""
    if feature_names_path is None:
        project_root = Path(__file__).resolve().parents[2]
        feature_names_path = project_root / "data" / "processed" / "feature_names.json"

    path = Path(feature_names_path)
    if not path.exists():
        return []

    with path.open("r", encoding="utf-8") as feature_file:
        loaded = json.load(feature_file)
    if not isinstance(loaded, list):
        return []
    return [str(name) for name in loaded]


class MissingnessColumnDropper(BaseEstimator, TransformerMixin):
    """Drop feature columns that exceed a missing-value ratio threshold."""

    def __init__(self, missing_threshold: float = 0.40) -> None:
        self.missing_threshold = missing_threshold
        self.keep_columns_: list[str] = []

    def fit(self, X: pd.DataFrame, y: Any = None) -> "MissingnessColumnDropper":
        """Learn which columns should be retained based on missingness."""
        missing_ratio = X.isna().mean()
        self.keep_columns_ = missing_ratio[missing_ratio <= self.missing_threshold].index.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame limited to retained columns."""
        available_columns = [column for column in self.keep_columns_ if column in X.columns]
        return X.loc[:, available_columns].copy()


class FrequencyCategoryGrouper(BaseEstimator, TransformerMixin):
    """Group low-frequency categories into 'Other' for selected columns."""

    def __init__(self, columns: list[str] | None = None, min_frequency: float = 0.01) -> None:
        self.columns = columns or []
        self.min_frequency = min_frequency
        self.keep_values_: dict[str, set[Any]] = {}

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FrequencyCategoryGrouper":
        """Learn frequent category values for each configured column."""
        self.keep_values_ = {}
        for column in self.columns:
            if column not in X.columns:
                continue
            frequencies = X[column].value_counts(normalize=True, dropna=True)
            self.keep_values_[column] = set(frequencies[frequencies >= self.min_frequency].index.tolist())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Replace rare categories with 'Other' in configured columns."""
        transformed = X.copy()
        for column, keep_set in self.keep_values_.items():
            if column not in transformed.columns:
                continue
            transformed[column] = transformed[column].where(
                transformed[column].isna() | transformed[column].isin(keep_set),
                "Other",
            )
        return transformed


class ClinicalPreprocessor:
    """Build and apply preprocessing pipeline for Diabetes readmission modeling."""

    def __init__(
        self,
        target_col: str = "readmitted",
        missing_threshold: float = 0.40,
        high_cardinality_columns: list[str] | None = None,
        rare_frequency_threshold: float = 0.01,
        processed_data_dir: str | Path | None = None,
    ) -> None:
        """Initialize preprocessing configuration and output paths."""
        project_root = Path(__file__).resolve().parents[2]
        self.processed_data_dir = (
            Path(processed_data_dir) if processed_data_dir else project_root / "data" / "processed"
        )

        self.target_col = target_col
        self.missing_threshold = missing_threshold
        self.high_cardinality_columns = high_cardinality_columns or ["diag_1", "diag_2", "diag_3"]
        self.rare_frequency_threshold = rare_frequency_threshold
        self.pipeline_path = self.processed_data_dir / "preprocessor.joblib"
        self.feature_names_path = self.processed_data_dir / "feature_names.json"

        self.pipeline: Pipeline | None = None

    @staticmethod
    def _encode_target(target: pd.Series) -> pd.Series:
        """Encode readmission target as binary: <30 -> 1, >30/NO -> 0."""
        mapping = {"<30": 1, ">30": 0, "NO": 0}
        return target.map(mapping).fillna(0).astype(int)

    def _build_pipeline(self) -> Pipeline:
        """Construct the sklearn pipeline for feature preprocessing."""
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "frequency_grouper",
                    FrequencyCategoryGrouper(
                        columns=self.high_cardinality_columns,
                        min_frequency=self.rare_frequency_threshold,
                    ),
                ),
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )

        feature_transformer = ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, make_column_selector(dtype_include=np.number)),
                ("cat", categorical_pipeline, make_column_selector(dtype_exclude=np.number)),
            ]
        )

        return Pipeline(
            steps=[
                ("drop_missing_columns", MissingnessColumnDropper(self.missing_threshold)),
                ("feature_transformer", feature_transformer),
            ]
        )

    def fit_transform(self, reference_df: pd.DataFrame) -> tuple[Any, pd.Series]:
        """Fit the preprocessing pipeline on reference data and transform it.

        Args:
            reference_df: Historical baseline DataFrame containing features and target.

        Returns:
            Tuple of transformed feature matrix and encoded binary target.
        """
        if self.target_col not in reference_df.columns:
            raise KeyError(f"Target column '{self.target_col}' is missing from input data.")

        feature_df = reference_df.drop(columns=[self.target_col]).copy()
        target = self._encode_target(reference_df[self.target_col].copy())

        self.pipeline = self._build_pipeline()
        transformed_features = self.pipeline.fit_transform(feature_df)

        feature_transformer = self.pipeline.named_steps["feature_transformer"]
        numeric_cols = [str(column) for column in feature_transformer.transformers_[0][2]]
        categorical_cols = [str(column) for column in feature_transformer.transformers_[1][2]]
        encoder = feature_transformer.named_transformers_["cat"].named_steps["encoder"]
        encoded_feature_names = [str(name) for name in encoder.get_feature_names_out(categorical_cols)]
        transformed_feature_names = numeric_cols + encoded_feature_names

        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, self.pipeline_path)
        with self.feature_names_path.open("w", encoding="utf-8") as feature_file:
            json.dump(transformed_feature_names, feature_file, indent=2)

        return transformed_features, target

    def transform(self, batch_df: pd.DataFrame) -> tuple[Any, pd.Series | None]:
        """Transform production batch features with the fitted pipeline.

        Args:
            batch_df: Incoming batch DataFrame from the production stream.

        Returns:
            Tuple of transformed feature matrix and optional encoded target.
            If the target column is absent in ``batch_df``, target is ``None``.
        """
        if self.pipeline is None:
            raise RuntimeError(
                "Pipeline is not fitted. Call fit_transform(reference_df) before transform(batch_df)."
            )

        if self.target_col in batch_df.columns:
            feature_df = batch_df.drop(columns=[self.target_col]).copy()
            target = self._encode_target(batch_df[self.target_col].copy())
        else:
            feature_df = batch_df.copy()
            target = None

        transformed_features = self.pipeline.transform(feature_df)
        return transformed_features, target
