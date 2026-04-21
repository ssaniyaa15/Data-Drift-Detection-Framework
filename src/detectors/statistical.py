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
        self.psi_threshold = float(drift_thresholds.get("psi_threshold", 0.2))
        self.ks_p_value_threshold = float(drift_thresholds.get("ks_p_value", 0.05))
        self.rolling_window_batches = int(self.config.get("rolling_window_batches", 5))
        self._current_raw_psi_by_feature: dict[str, float] = {}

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

    @staticmethod
    def compute_psi(
        reference_col: pd.Series,
        current_col: pd.Series,
        bins: int = 10,
        column_name: str | None = None,
    ) -> dict[str, float | str] | None:
        """Compute Population Stability Index using binned proportion log-ratios."""
        if column_name in ID_COLUMNS:
            logging.warning("Skipping ID column from drift detection: %s", column_name)
            return None

        reference_clean = pd.to_numeric(reference_col, errors="coerce").dropna().to_numpy()
        current_clean = pd.to_numeric(current_col, errors="coerce").dropna().to_numpy()

        if reference_clean.size == 0 or current_clean.size == 0:
            psi_value = 0.0
            return {
                "psi": psi_value,
                "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
            }

        quantile_edges = np.linspace(0, 100, bins + 1)
        breakpoints = np.percentile(reference_clean, quantile_edges)
        breakpoints = np.unique(breakpoints)

        if breakpoints.size < 2:
            psi_value = 0.0
            return {
                "psi": psi_value,
                "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
            }

        reference_hist, _ = np.histogram(reference_clean, bins=breakpoints)
        current_hist, _ = np.histogram(current_clean, bins=breakpoints)

        epsilon = 1e-6
        reference_prop = (reference_hist / max(reference_hist.sum(), 1)).astype(float)
        current_prop = (current_hist / max(current_hist.sum(), 1)).astype(float)

        reference_prop = np.clip(reference_prop, epsilon, None)
        current_prop = np.clip(current_prop, epsilon, None)

        psi_value = float(np.sum((current_prop - reference_prop) * np.log(current_prop / reference_prop)))
        return {
            "psi": psi_value,
            "interpretation": StatisticalDriftDetector._psi_interpretation(psi_value),
        }

    @staticmethod
    def _is_numeric(series: pd.Series) -> bool:
        """Return whether a series should be treated as numeric."""
        return pd.api.types.is_numeric_dtype(series)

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
                        history.append(float(psi_payload.get("psi", 0.0)))

        raw_current_psi = float(self._current_raw_psi_by_feature.get(feature_name, history[-1] if history else 0.0))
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
                "ks_p_value_threshold": self.ks_p_value_threshold,
            },
            "excluded_columns": excluded_columns,
            "features": {},
        }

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
                drift_detected = bool(
                    (ks_result["p_value"] < self.ks_p_value_threshold)
                    or (rolling_mean_psi > self.psi_threshold)
                )

                report["features"][column] = {
                    "column_type": "numeric",
                    "ks_test": ks_result,
                    "psi": psi_result,
                    "rolling_psi": {
                        "psi": rolling_mean_psi,
                        "window_batches": self.rolling_window_batches,
                    },
                    "drift_detected": drift_detected,
                    "threshold_flags": {
                        "ks_p_value_below_threshold": bool(
                            ks_result["p_value"] < self.ks_p_value_threshold
                        ),
                        "psi_above_threshold": bool(rolling_mean_psi > self.psi_threshold),
                    },
                }
            else:
                chi_result = self.compute_chi_square(reference_col, current_col, column_name=column)
                if chi_result is None:
                    continue
                drift_detected = bool(chi_result["p_value"] < self.ks_p_value_threshold)

                report["features"][column] = {
                    "column_type": "categorical",
                    "chi_square": chi_result,
                    "rolling_psi": {
                        "psi": None,
                        "window_batches": self.rolling_window_batches,
                    },
                    "drift_detected": drift_detected,
                    "threshold_flags": {
                        "chi_p_value_below_threshold": bool(
                            chi_result["p_value"] < self.ks_p_value_threshold
                        )
                    },
                }

        report["summary"] = {
            "total_features_evaluated": len(report["features"]),
            "features_with_drift": int(
                sum(1 for feature in report["features"].values() if feature["drift_detected"])
            ),
        }
        self._current_raw_psi_by_feature = {}
        return report
