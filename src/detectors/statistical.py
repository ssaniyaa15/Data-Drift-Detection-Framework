"""Statistical drift detection utilities for tabular clinical data."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import chi2_contingency, ks_2samp

from src.constants import ID_COLUMNS


class StatisticalDriftDetector:
    """Run feature-wise statistical drift tests against reference data."""

    EXCLUDED_COLUMNS = ID_COLUMNS

    def __init__(self, config_path: str | Path | None = None) -> None:
        """Load drift thresholds from configuration."""
        project_root = Path(__file__).resolve().parents[2]
        self.config_path = Path(config_path) if config_path else project_root / "config.yaml"
        self.drift_log_path = project_root / "data" / "processed" / "drift_log.jsonl"
        self.config = self._load_config(self.config_path)

        drift_thresholds = self.config.get("drift_thresholds", {})
        psi_levels = drift_thresholds.get("psi_levels", {}) if isinstance(drift_thresholds, dict) else {}
        self.psi_low_threshold = float(psi_levels.get("low", 0.1))
        self.psi_medium_threshold = float(psi_levels.get("medium", 0.2))
        self.psi_high_threshold = float(psi_levels.get("high", 0.2))
        self.psi_threshold = float(drift_thresholds.get("psi_threshold", self.psi_medium_threshold))
        self.ks_p_value_threshold = float(drift_thresholds.get("ks_p_value", 0.05))
        self.rolling_window_batches = int(self.config.get("rolling_window_batches", 5))
        self.min_psi_sample_size = int(self.config.get("min_psi_sample_size", 50))
        self.max_missing_ratio_for_psi = float(self.config.get("max_missing_ratio_for_psi", 0.95))
        self.min_unique_numeric_for_psi = int(self.config.get("min_unique_numeric_for_psi", 5))
        self.max_categorical_levels_for_psi = int(self.config.get("max_categorical_levels_for_psi", 50))
        feature_weights_cfg = self.config.get("feature_weights", {})
        self.feature_weights = feature_weights_cfg if isinstance(feature_weights_cfg, dict) else {}
        self.important_features = {str(name) for name in self.feature_weights.keys()}
        self._current_raw_psi_by_feature: dict[str, float] = {}

    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        """Safely cast values to float for robust metric parsing."""
        try:
            if value is None:
                return default
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _load_config(config_path: Path) -> dict[str, Any]:
        """Read YAML configuration from disk."""
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found at: {config_path}")
        with config_path.open("r", encoding="utf-8") as config_file:
            loaded = yaml.safe_load(config_file) or {}
        if not isinstance(loaded, dict):
            raise ValueError("config.yaml must define a top-level mapping.")
        return loaded

    @staticmethod
    def compute_ks_test(
        reference_col: pd.Series, current_col: pd.Series, column_name: str | None = None
    ) -> dict[str, float] | None:
        """Run two-sample Kolmogorov-Smirnov test on numeric columns."""
        if column_name in ID_COLUMNS:
            logging.warning("Skipping ID column from drift detection: %s", column_name)
            return None

        reference_clean = pd.to_numeric(reference_col, errors="coerce").dropna()
        current_clean = pd.to_numeric(current_col, errors="coerce").dropna()

        if reference_clean.empty or current_clean.empty:
            return {"statistic": 0.0, "p_value": 1.0}

        statistic, p_value = ks_2samp(reference_clean, current_clean)
        return {"statistic": float(statistic), "p_value": float(p_value)}

    @staticmethod
    def compute_chi_square(
        reference_col: pd.Series, current_col: pd.Series, column_name: str | None = None
    ) -> dict[str, float] | None:
        """Run chi-square test on categorical columns."""
        if column_name in ID_COLUMNS:
            logging.warning("Skipping ID column from drift detection: %s", column_name)
            return None

        reference_clean = reference_col.fillna("MISSING").astype(str)
        current_clean = current_col.fillna("MISSING").astype(str)

        categories = sorted(set(reference_clean.unique()).union(set(current_clean.unique())))
        reference_counts = reference_clean.value_counts().reindex(categories, fill_value=0)
        current_counts = current_clean.value_counts().reindex(categories, fill_value=0)

        contingency_table = np.vstack([reference_counts.values, current_counts.values])
        chi_stat, p_value, _, _ = chi2_contingency(contingency_table)
        return {"statistic": float(chi_stat), "p_value": float(p_value)}

    @staticmethod
    def _psi_interpretation(psi_value: float) -> str:
        """Return standard interpretation label for PSI magnitude."""
        if psi_value < 0.1:
            return "stable"
        if psi_value <= 0.2:
            return "moderate shift"
        return "significant shift"

    def compute_psi(
        self,
        reference_col: pd.Series,
        current_col: pd.Series,
        bins: int = 10,
        column_name: str | None = None,
    ) -> dict[str, float | str] | None:
        """Compute Population Stability Index using binned proportion log-ratios."""
        if column_name in ID_COLUMNS:
            logging.warning("Skipping ID column from drift detection: %s", column_name)
            return None

        reference_missing_ratio = float(reference_col.isna().mean()) if len(reference_col) > 0 else 1.0
        current_missing_ratio = float(current_col.isna().mean()) if len(current_col) > 0 else 1.0
        if (
            reference_missing_ratio > self.max_missing_ratio_for_psi
            or current_missing_ratio > self.max_missing_ratio_for_psi
        ):
            psi_value = 0.0
            return {
                "psi": psi_value,
                "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
                "valid": False,
            }

        reference_clean = pd.to_numeric(reference_col, errors="coerce").dropna().to_numpy()
        current_clean = pd.to_numeric(current_col, errors="coerce").dropna().to_numpy()
        if reference_clean.size < 2 or current_clean.size < 2:
            psi_value = 0.0
            return {
                "psi": psi_value,
                "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
                "valid": False,
            }
        if reference_clean.size < self.min_psi_sample_size or current_clean.size < self.min_psi_sample_size:
            psi_value = 0.0
            return {
                "psi": psi_value,
                "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
                "valid": False,
            }
        if np.unique(reference_clean).size < self.min_unique_numeric_for_psi:
            psi_value = 0.0
            return {
                "psi": psi_value,
                "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
                "valid": False,
            }

        if reference_clean.size == 0 or current_clean.size == 0:
            psi_value = 0.0
            return {
                "psi": psi_value,
                "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
                "valid": False,
            }

        quantile_edges = np.linspace(0, 100, bins + 1)
        breakpoints = np.percentile(reference_clean, quantile_edges)
        breakpoints = np.unique(breakpoints)

        if breakpoints.size < 2:
            psi_value = 0.0
            return {
                "psi": psi_value,
                "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
                "valid": False,
            }

        reference_hist, _ = np.histogram(reference_clean, bins=breakpoints)
        current_hist, _ = np.histogram(current_clean, bins=breakpoints)

        epsilon = 1e-6
        reference_prop = (reference_hist / max(reference_hist.sum(), 1.0)).astype(float)
        current_prop = (current_hist / max(current_hist.sum(), 1.0)).astype(float)
        if not self._distribution_is_valid(reference_prop) or not self._distribution_is_valid(current_prop):
            psi_value = 0.0
            return {
                "psi": psi_value,
                "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
                "valid": False,
            }
        reference_prop = np.clip(reference_prop, epsilon, None)
        current_prop = np.clip(current_prop, epsilon, None)
        reference_prop = reference_prop / reference_prop.sum()
        current_prop = current_prop / current_prop.sum()

        psi_value = float(
            np.sum((current_prop - reference_prop) * np.log((current_prop + epsilon) / (reference_prop + epsilon)))
        )
        return {
            "psi": psi_value,
            "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
            "valid": True,
        }

    def compute_categorical_psi(
        self,
        reference_col: pd.Series,
        current_col: pd.Series,
        column_name: str | None = None,
    ) -> dict[str, float | str | bool] | None:
        """Compute PSI for categorical columns with aligned category bins."""
        if column_name in ID_COLUMNS:
            logging.warning("Skipping ID column from drift detection: %s", column_name)
            return None

        reference_clean = reference_col.fillna("MISSING").astype(str)
        current_clean = current_col.fillna("MISSING").astype(str)
        reference_missing_ratio = float(reference_col.isna().mean()) if len(reference_col) > 0 else 1.0
        current_missing_ratio = float(current_col.isna().mean()) if len(current_col) > 0 else 1.0
        if (
            reference_missing_ratio > self.max_missing_ratio_for_psi
            or current_missing_ratio > self.max_missing_ratio_for_psi
        ):
            psi_value = 0.0
            return {
                "psi": psi_value,
                "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
                "valid": False,
            }
        if len(reference_clean) < 2 or len(current_clean) < 2:
            psi_value = 0.0
            return {
                "psi": psi_value,
                "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
                "valid": False,
            }

        reference_freq = reference_clean.value_counts(normalize=True)
        core_categories = set(reference_freq[reference_freq >= 0.01].index.tolist())
        if "MISSING" in set(reference_clean.unique()):
            core_categories.add("MISSING")
        categories = sorted(core_categories)
        if not categories:
            psi_value = 0.0
            return {
                "psi": psi_value,
                "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
                "valid": False,
            }
        if len(categories) > self.max_categorical_levels_for_psi:
            psi_value = 0.0
            return {
                "psi": psi_value,
                "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
                "valid": False,
            }
        mapped_reference = reference_clean.where(reference_clean.isin(categories), "__OTHER__")
        mapped_current = current_clean.where(current_clean.isin(categories), "__UNSEEN__")
        unseen_ratio = float((mapped_current == "__UNSEEN__").mean()) if len(mapped_current) > 0 else 0.0
        if unseen_ratio > 0.30:
            logging.warning(
                "Skipping categorical PSI for %s due high unseen-category ratio: %.3f",
                column_name,
                unseen_ratio,
            )
            psi_value = 0.0
            return {
                "psi": psi_value,
                "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
                "valid": False,
            }
        aligned_categories = categories.copy()
        if "__OTHER__" in set(mapped_reference.unique()):
            aligned_categories.append("__OTHER__")
        if "__UNSEEN__" in set(mapped_current.unique()):
            aligned_categories.append("__UNSEEN__")
        reference_counts = mapped_reference.value_counts().reindex(aligned_categories, fill_value=0).to_numpy(dtype=float)
        current_counts = mapped_current.value_counts().reindex(aligned_categories, fill_value=0).to_numpy(dtype=float)

        epsilon = 1e-3
        reference_prop = reference_counts / max(reference_counts.sum(), 1.0)
        current_prop = current_counts / max(current_counts.sum(), 1.0)
        if not self._distribution_is_valid(reference_prop) or not self._distribution_is_valid(current_prop):
            psi_value = 0.0
            return {
                "psi": psi_value,
                "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
                "valid": False,
            }
        reference_prop = np.clip(reference_prop, epsilon, None)
        current_prop = np.clip(current_prop, epsilon, None)
        reference_prop = reference_prop / reference_prop.sum()
        current_prop = current_prop / current_prop.sum()
        psi_value = float(
            np.sum((current_prop - reference_prop) * np.log((current_prop + epsilon) / (reference_prop + epsilon)))
        )
        return {
            "psi": psi_value,
            "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
            "valid": True,
        }

    @staticmethod
    def _is_numeric(series: pd.Series) -> bool:
        """Return whether a series should be treated as numeric."""
        return pd.api.types.is_numeric_dtype(series)

    @staticmethod
    def _distribution_is_valid(values: np.ndarray) -> bool:
        """Check whether normalized probabilities are finite and non-degenerate."""
        if values.size == 0:
            return False
        if not np.isfinite(values).all():
            return False
        total = float(values.sum())
        if total <= 0:
            return False
        return True

    def compute_rolling_psi(self, feature_name: str, drift_log_path: str | Path, window: int = 5) -> tuple[float, float]:
        """Return raw current PSI and rolling-mean PSI using recent drift-log history."""
        history: list[float] = []
        path = Path(drift_log_path)
        if path.exists():
            with path.open("r", encoding="utf-8") as log_file:
                for line in log_file:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    feature_payload = (
                        payload.get("statistical_drift", {})
                        .get("features", {})
                        .get(feature_name, {})
                    )
                    if not isinstance(feature_payload, dict):
                        continue
                    psi_payload = feature_payload.get("psi")
                    if isinstance(psi_payload, dict) and "psi" in psi_payload:
                        history.append(self._safe_float(psi_payload.get("psi", 0.0)))

        raw_current_psi = self._safe_float(
            self._current_raw_psi_by_feature.get(feature_name, history[-1] if history else 0.0)
        )
        effective_window = max(int(window), 1)
        if raw_current_psi is not None:
            history = history[-max(effective_window - 1, 0) :]
            psi_window = history + [raw_current_psi]
        else:
            psi_window = history[-effective_window:]

        if not psi_window:
            return 0.0, 0.0
        rolling_mean_psi = float(np.mean(psi_window))
        return raw_current_psi, rolling_mean_psi

    def run_full_report(self, reference_df: pd.DataFrame, current_df: pd.DataFrame) -> dict[str, Any]:
        """Compute feature-wise drift report with configured threshold flags."""
        excluded_columns: list[str] = []
        for col in ID_COLUMNS:
            if col in reference_df.columns or col in current_df.columns:
                logging.warning("Skipping ID column: %s", col)
                excluded_columns.append(col)

        reference_df = reference_df.drop(columns=[c for c in ID_COLUMNS if c in reference_df.columns])
        current_df = current_df.drop(columns=[c for c in ID_COLUMNS if c in current_df.columns])

        common_columns = [column for column in reference_df.columns if column in current_df.columns]
        report: dict[str, Any] = {
            "config_thresholds": {
                "psi_threshold": self.psi_threshold,
                "psi_low_threshold": self.psi_low_threshold,
                "psi_medium_threshold": self.psi_medium_threshold,
                "ks_p_value_threshold": self.ks_p_value_threshold,
            },
            "excluded_columns": excluded_columns,
            "features": {},
        }
        drifted_features: list[str] = []
        moderate_features: list[str] = []
        psi_scores: dict[str, float] = {}

        self._current_raw_psi_by_feature = {}
        for column in common_columns:
            reference_col = reference_df[column]
            current_col = current_df[column]

            if self._is_numeric(reference_col):
                ks_result = self.compute_ks_test(reference_col, current_col, column_name=column)
                psi_result = self.compute_psi(reference_col, current_col, column_name=column)
                if ks_result is None or psi_result is None:
                    continue
                raw_psi = float(psi_result["psi"])
                self._current_raw_psi_by_feature[column] = raw_psi
                _, rolling_mean_psi = self.compute_rolling_psi(
                    feature_name=column,
                    drift_log_path=self.drift_log_path,
                    window=self.rolling_window_batches,
                )
                drift_detected = bool(rolling_mean_psi >= self.psi_medium_threshold)

                report["features"][column] = {
                    "column_type": "numeric",
                    "ks_test": ks_result,
                    "psi": psi_result,
                    "rolling_psi": {
                        "psi": self._safe_float(rolling_mean_psi, default=0.0),
                        "valid": True,
                        "window_batches": self.rolling_window_batches,
                    },
                    "drift_detected": drift_detected,
                    "threshold_flags": {
                        "ks_p_value_below_threshold": bool(
                            ks_result["p_value"] < self.ks_p_value_threshold
                        ),
                        "psi_above_threshold": bool(rolling_mean_psi >= self.psi_medium_threshold),
                    },
                }
                psi_scores[column] = self._safe_float(rolling_mean_psi)
                if rolling_mean_psi >= self.psi_medium_threshold:
                    drifted_features.append(column)
                elif rolling_mean_psi >= self.psi_low_threshold:
                    moderate_features.append(column)
            else:
                chi_result = self.compute_chi_square(reference_col, current_col, column_name=column)
                cat_psi_result = self.compute_categorical_psi(reference_col, current_col, column_name=column)
                if chi_result is None:
                    continue
                cat_psi_value = self._safe_float(cat_psi_result.get("psi") if isinstance(cat_psi_result, dict) else 0.0)
                drift_detected = bool(cat_psi_value >= self.psi_medium_threshold)

                report["features"][column] = {
                    "column_type": "categorical",
                    "chi_square": chi_result,
                    "psi": cat_psi_result
                    if isinstance(cat_psi_result, dict)
                    else {
                        "psi": 0.0,
                        "interpretation": "stable",
                        "valid": False,
                    },
                    "rolling_psi": {
                        "psi": cat_psi_value,
                        "valid": bool(isinstance(cat_psi_result, dict) and cat_psi_result.get("valid")),
                        "window_batches": self.rolling_window_batches,
                    },
                    "drift_detected": drift_detected,
                    "threshold_flags": {
                        "chi_p_value_below_threshold": bool(chi_result["p_value"] < self.ks_p_value_threshold),
                        "psi_above_threshold": bool(cat_psi_value >= self.psi_medium_threshold),
                    },
                }
                psi_scores[column] = cat_psi_value
                if cat_psi_value >= self.psi_medium_threshold:
                    drifted_features.append(column)
                elif cat_psi_value >= self.psi_low_threshold:
                    moderate_features.append(column)

        important_set = self.important_features.intersection(set(common_columns))
        important_drifted_features = sorted(set(drifted_features).intersection(important_set))
        important_moderate_features = sorted(set(moderate_features).intersection(important_set))
        if important_set:
            has_drift = bool(important_drifted_features)
        else:
            has_drift = bool(drifted_features)
        top_drift = sorted(psi_scores.items(), key=lambda item: item[1], reverse=True)[:3]
        logging.info(
            "Drift summary | significant=%d moderate=%d top3=%s",
            len(drifted_features),
            len(moderate_features),
            top_drift,
        )
        report["summary"] = {
            "total_features_evaluated": len(report["features"]),
            "features_with_drift": int(
                sum(1 for feature in report["features"].values() if feature["drift_detected"])
            ),
            "has_drift": has_drift,
            "num_drifted_features": len(drifted_features),
            "num_moderate_features": len(moderate_features),
            "drifted_features": sorted(set(drifted_features)),
            "moderate_features": sorted(set(moderate_features)),
            "important_num_drifted_features": len(important_drifted_features),
            "important_num_moderate_features": len(important_moderate_features),
            "important_drifted_features": important_drifted_features,
            "important_moderate_features": important_moderate_features,
            "psi_scores": {k: float(v) for k, v in psi_scores.items()},
        }
        self._current_raw_psi_by_feature = {}
        return report
