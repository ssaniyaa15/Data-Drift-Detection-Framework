"""Concept drift monitoring utilities for model behavior in production."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import yaml
from sklearn.metrics import brier_score_loss, roc_auc_score
from scipy.stats import ks_2samp, spearmanr

from src.preprocessing.pipeline import get_feature_names

try:
    from evidently.report import Report
except ImportError:  # evidently>=0.7 exposes Report at top-level
    from evidently import Report

try:
    from evidently.metric_preset import DataDriftPreset
except ImportError:  # evidently>=0.7 moved presets namespace
    from evidently.presets import DataDriftPreset


class ConceptDriftMonitor:
    """Track prediction-distribution, importance, and calibration drift."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        model_path: str | Path | None = None,
        preprocessor_path: str | Path | None = None,
        reference_data_path: str | Path | None = None,
        target_col: str = "readmitted",
    ) -> None:
        """Initialize monitor artifacts, thresholds, and reference baselines."""
        project_root = Path(__file__).resolve().parents[2]
        processed_dir = project_root / "data" / "processed"

        self.config_path = Path(config_path) if config_path else project_root / "config.yaml"
        self.model_path = Path(model_path) if model_path else processed_dir / "model.joblib"
        self.preprocessor_path = (
            Path(preprocessor_path) if preprocessor_path else processed_dir / "preprocessor.joblib"
        )
        self.reference_data_path = (
            Path(reference_data_path) if reference_data_path else processed_dir / "reference.parquet"
        )
        self.feature_names_path = processed_dir / "feature_names.json"
        self.target_col = target_col

        self.config = self._load_config()
        self.ks_p_value_threshold = float(
            self.config.get("drift_thresholds", {}).get("ks_p_value", 0.05)
        )
        concept_cfg = self.config.get("concept_drift", {})
        self.importance_corr_threshold = float(concept_cfg.get("importance_corr_threshold", 0.7))
        self.calibration_gap_threshold = float(concept_cfg.get("calibration_gap_threshold", 0.1))
        self.shap_sample_size = int(concept_cfg.get("shap_sample_size", 2000))

        self.model = self._load_model()
        self.preprocessor = self._load_preprocessor()
        self.reference_df = self._load_reference_data()

        self.reference_predictions = self._predict_probabilities(self.reference_df)
        self.reference_importance_ranking = self._compute_top_feature_importance_ranking(self.reference_df)
        self.reference_calibration_df = self._build_calibration_frame(
            self.reference_predictions,
            self._extract_actual_labels(self.reference_df),
        )

    def _load_config(self) -> dict[str, Any]:
        """Load YAML configuration."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found at: {self.config_path}")
        with self.config_path.open("r", encoding="utf-8") as config_file:
            loaded = yaml.safe_load(config_file) or {}
        if not isinstance(loaded, dict):
            raise ValueError("config.yaml must define a top-level mapping.")
        return loaded

    def _load_model(self) -> Any:
        """Load the trained model artifact."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at: {self.model_path}")
        return joblib.load(self.model_path)

    def _load_preprocessor(self) -> Any:
        """Load the fitted preprocessing pipeline."""
        if not self.preprocessor_path.exists():
            raise FileNotFoundError(f"Preprocessor not found at: {self.preprocessor_path}")
        return joblib.load(self.preprocessor_path)

    def _load_reference_data(self) -> pd.DataFrame:
        """Load reference baseline data."""
        if not self.reference_data_path.exists():
            raise FileNotFoundError(f"Reference data not found at: {self.reference_data_path}")
        return pd.read_parquet(self.reference_data_path).replace("?", np.nan)

    @staticmethod
    def _encode_target(target_series: pd.Series) -> pd.Series:
        """Encode readmitted target to binary values."""
        mapping = {"<30": 1, ">30": 0, "NO": 0}
        return target_series.map(mapping).fillna(0).astype(int)

    def _extract_actual_labels(self, data_frame: pd.DataFrame) -> pd.Series | None:
        """Extract encoded actual labels if target column exists."""
        if self.target_col not in data_frame.columns:
            return None
        return self._encode_target(data_frame[self.target_col].copy())

    def _extract_features(self, data_frame: pd.DataFrame) -> pd.DataFrame:
        """Return features-only frame with missing markers normalized."""
        cleaned = data_frame.replace("?", np.nan).copy()
        if self.target_col in cleaned.columns:
            cleaned = cleaned.drop(columns=[self.target_col])
        return cleaned

    def _predict_probabilities(self, data_frame: pd.DataFrame) -> np.ndarray:
        """Generate positive-class probabilities for a data frame."""
        features = self._extract_features(data_frame)
        transformed = self.preprocessor.transform(features)
        probabilities = self.model.predict_proba(transformed)[:, 1]
        return np.asarray(probabilities, dtype=float)

    def _get_transformed_feature_names(self, n_features: int) -> list[str]:
        """Get transformed feature names with fallback for unavailable names."""
        persisted_names = get_feature_names(self.feature_names_path)
        if len(persisted_names) == n_features:
            return persisted_names
        try:
            names = self.preprocessor.get_feature_names_out()
            return [str(name) for name in names]
        except Exception:
            return [f"feature_{index}" for index in range(n_features)]

    def _compute_top_feature_importance_ranking(self, data_frame: pd.DataFrame) -> list[str]:
        """Compute top-10 SHAP mean-absolute-importance feature ranking."""
        features = self._extract_features(data_frame)
        transformed = self.preprocessor.transform(features)

        n_rows = transformed.shape[0]
        if n_rows == 0:
            return []

        if n_rows > self.shap_sample_size:
            sample_indices = np.random.default_rng(seed=42).choice(
                n_rows, size=self.shap_sample_size, replace=False
            )
            transformed_sample = transformed[sample_indices]
        else:
            transformed_sample = transformed

        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(transformed_sample)

        if isinstance(shap_values, list):
            shap_matrix = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0], dtype=float)
        else:
            shap_matrix = np.asarray(shap_values, dtype=float)

        mean_abs_importance = np.mean(np.abs(shap_matrix), axis=0)
        feature_names = self._get_transformed_feature_names(len(mean_abs_importance))
        importance_series = pd.Series(mean_abs_importance, index=feature_names, dtype=float)

        importance_frame = pd.DataFrame(
            {"feature": importance_series.index.tolist(), "importance": importance_series.values.tolist()}
        ).sort_values("importance", ascending=False)
        return importance_frame["feature"].head(10).tolist()

    @staticmethod
    def _compute_rank_correlation(reference_top10: list[str], current_top10: list[str]) -> float:
        """Compute Spearman correlation between top-10 reference/current rankings."""
        union_features = list(dict.fromkeys(reference_top10 + current_top10))
        if len(union_features) < 2:
            return 1.0

        max_rank = len(union_features) + 1
        reference_rank = {
            feature: reference_top10.index(feature) + 1 if feature in reference_top10 else max_rank
            for feature in union_features
        }
        current_rank = {
            feature: current_top10.index(feature) + 1 if feature in current_top10 else max_rank
            for feature in union_features
        }

        corr, _ = spearmanr(
            [reference_rank[feature] for feature in union_features],
            [current_rank[feature] for feature in union_features],
        )
        if corr is None or np.isnan(corr):
            return 0.0
        return float(corr)

    @staticmethod
    def _build_calibration_frame(
        predictions: np.ndarray,
        actuals: pd.Series | None,
    ) -> pd.DataFrame:
        """Create calibration frame used in Evidently drift calculations."""
        frame = pd.DataFrame({"predicted_probability": predictions})
        if actuals is not None:
            frame["actual_outcome"] = actuals.reset_index(drop=True).astype(int)
        return frame

    def _run_calibration_drift(self, batch_predictions: np.ndarray, batch_actuals: pd.Series | None) -> dict[str, Any]:
        """Compute calibration drift indicators and Evidently drift summary."""
        current_calibration = self._build_calibration_frame(batch_predictions, batch_actuals)

        report = Report(metrics=[DataDriftPreset()])
        snapshot = report.run(reference_data=self.reference_calibration_df, current_data=current_calibration)
        if hasattr(report, "as_dict"):
            evidently_output = report.as_dict()
        elif hasattr(snapshot, "dict"):
            evidently_output = snapshot.dict()
        elif hasattr(snapshot, "dump_dict"):
            evidently_output = snapshot.dump_dict()
        else:
            evidently_output = {"warning": "Unable to serialize Evidently report."}

        mean_predicted_probability = float(np.mean(batch_predictions)) if len(batch_predictions) > 0 else 0.0
        actual_positive_rate = (
            float(batch_actuals.mean()) if batch_actuals is not None and len(batch_actuals) > 0 else None
        )
        calibration_gap = (
            float(abs(mean_predicted_probability - actual_positive_rate))
            if actual_positive_rate is not None
            else None
        )

        calibration_drift = (
            bool(calibration_gap is not None and calibration_gap > self.calibration_gap_threshold)
        )

        return {
            "mean_predicted_probability": mean_predicted_probability,
            "actual_positive_rate": actual_positive_rate,
            "calibration_gap": calibration_gap,
            "calibration_gap_threshold": self.calibration_gap_threshold,
            "calibration_drift": calibration_drift,
            "evidently_data_drift": evidently_output,
        }

    @staticmethod
    def compute_calibration_metrics(y_true: np.ndarray, y_pred_proba: np.ndarray) -> dict[str, float]:
        """Compute Brier score and expected calibration error (ECE)."""
        y_true_array = np.asarray(y_true, dtype=int)
        y_pred_array = np.asarray(y_pred_proba, dtype=float)

        if y_true_array.size == 0 or y_pred_array.size == 0:
            return {
                "brier_score": 0.0,
                "ece": 0.0,
                "mean_predicted_proba": 0.0,
                "actual_positive_rate": 0.0,
            }

        brier = float(brier_score_loss(y_true_array, y_pred_array))
        auc_roc = float(roc_auc_score(y_true_array, y_pred_array)) if len(np.unique(y_true_array)) > 1 else 0.0
        bin_edges = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        total = float(y_pred_array.size)

        for lower, upper in zip(bin_edges[:-1], bin_edges[1:]):
            if upper == 1.0:
                mask = (y_pred_array >= lower) & (y_pred_array <= upper)
            else:
                mask = (y_pred_array >= lower) & (y_pred_array < upper)
            if not np.any(mask):
                continue
            bin_pred = y_pred_array[mask]
            bin_true = y_true_array[mask]
            mean_pred = float(np.mean(bin_pred))
            frac_pos = float(np.mean(bin_true))
            ece += (bin_pred.size / total) * abs(mean_pred - frac_pos)

        return {
            "brier_score": brier,
            "auc_roc": auc_roc,
            "ece": float(ece),
            "mean_predicted_proba": float(np.mean(y_pred_array)),
            "actual_positive_rate": float(np.mean(y_true_array)),
        }

    def summarize_drift(
        self,
        batch_df: pd.DataFrame,
        batch_predictions: np.ndarray | list[float],
    ) -> dict[str, Any]:
        """Generate a JSON-serializable concept drift report for one batch."""
        batch_predictions_array = np.asarray(batch_predictions, dtype=float)
        if batch_predictions_array.ndim != 1:
            raise ValueError("batch_predictions must be a 1D array-like of probabilities.")

        if len(batch_df) != len(batch_predictions_array):
            raise ValueError("batch_df and batch_predictions must have the same number of rows.")

        ks_statistic, ks_p_value = ks_2samp(self.reference_predictions, batch_predictions_array)
        prediction_distribution_drift = bool(ks_p_value < self.ks_p_value_threshold)

        current_top10 = self._compute_top_feature_importance_ranking(batch_df)
        spearman_correlation = self._compute_rank_correlation(self.reference_importance_ranking, current_top10)
        feature_importance_drift = bool(spearman_correlation < self.importance_corr_threshold)

        batch_actuals = self._extract_actual_labels(batch_df)
        calibration_report = self._run_calibration_drift(batch_predictions_array, batch_actuals)
        calibration_metrics = (
            self.compute_calibration_metrics(batch_actuals.to_numpy(), batch_predictions_array)
            if batch_actuals is not None
            else {
                "brier_score": 0.0,
                "auc_roc": 0.0,
                "ece": 0.0,
                "mean_predicted_proba": float(np.mean(batch_predictions_array)) if len(batch_predictions_array) > 0 else 0.0,
                "actual_positive_rate": 0.0,
            }
        )

        return {
            "prediction_distribution_drift": {
                "ks_statistic": float(ks_statistic),
                "ks_p_value": float(ks_p_value),
                "ks_p_value_threshold": self.ks_p_value_threshold,
                "drift_detected": prediction_distribution_drift,
            },
            "feature_importance_shift": {
                "reference_top_10_features": self.reference_importance_ranking,
                "current_top_10_features": current_top10,
                "spearman_rank_correlation": float(spearman_correlation),
                "correlation_threshold": self.importance_corr_threshold,
                "drift_detected": feature_importance_drift,
            },
            "calibration_drift": calibration_report,
            "calibration_metrics": calibration_metrics,
            "overall_drift_detected": bool(
                prediction_distribution_drift
                or feature_importance_drift
                or calibration_report["calibration_drift"]
            ),
        }
