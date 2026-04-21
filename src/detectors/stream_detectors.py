"""Streaming drift detector wrappers built on top of river."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from river import drift

from src.constants import ID_COLUMNS


logger = logging.getLogger(__name__)


class _BaseStreamDetector:
    """Shared behavior for river-based streaming drift detectors."""

    detector_name: str = "base"

    def __init__(self, config_path: str | Path | None = None) -> None:
        project_root = Path(__file__).resolve().parents[2]
        self.config_path = Path(config_path) if config_path else project_root / "config.yaml"
        self.config = self._load_config()

        self._drift_detected: bool = False
        self._drift_history: list[dict[str, Any]] = []

        severity_levels = (
            self.config.get("drift_thresholds", {}).get("alert_severity_levels", ["low", "medium", "high"])
        )
        self.severity_levels = [str(level).lower() for level in severity_levels]
        self.severity_thresholds = self.config.get("stream_detectors", {}).get(
            "severity_thresholds",
            {"low": 0.2, "medium": 0.5},
        )

    def _load_config(self) -> dict[str, Any]:
        """Load YAML config for detector parameters and severity settings."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found at: {self.config_path}")
        with self.config_path.open("r", encoding="utf-8") as config_file:
            loaded = yaml.safe_load(config_file) or {}
        if not isinstance(loaded, dict):
            raise ValueError("config.yaml must define a top-level mapping.")
        return loaded

    @property
    def drift_detected(self) -> bool:
        """Return whether the most recent update triggered drift."""
        return self._drift_detected

    def get_drift_history(self) -> list[dict[str, Any]]:
        """Return all recorded drift events."""
        return self._drift_history.copy()

    def _compute_severity(self, metric_value: float) -> str:
        """Derive severity label from a metric magnitude and configured thresholds."""
        low_threshold = float(self.severity_thresholds.get("low", 0.2))
        medium_threshold = float(self.severity_thresholds.get("medium", 0.5))

        if metric_value < low_threshold:
            label = "low"
        elif metric_value < medium_threshold:
            label = "medium"
        else:
            label = "high"

        if label not in self.severity_levels:
            return self.severity_levels[-1] if self.severity_levels else "high"
        return label

    def _record_event(self, batch_index: int, metric_name: str, metric_value: float) -> None:
        """Store and log a structured drift event."""
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "detector_name": self.detector_name,
            "batch_index": int(batch_index),
            "metric_name": metric_name,
            "metric_value": float(metric_value),
            "severity": self._compute_severity(metric_value),
        }
        self._drift_history.append(event)

        logger.warning(
            "[%s] Drift detected at batch=%s metric=%s severity=%s value=%.6f",
            self.detector_name,
            batch_index,
            metric_name,
            event["severity"],
            metric_value,
        )

    @staticmethod
    def _should_skip_metric(metric_name: str) -> bool:
        """Return true when a metric refers to an ID column."""
        if metric_name in ID_COLUMNS:
            logger.warning("Skipping ID column: %s", metric_name)
            return True
        return False


class ADWINDetector(_BaseStreamDetector):
    """Wrap ``river.drift.ADWIN`` for streaming prediction-error drift detection."""

    detector_name = "ADWIN"

    def __init__(self, config_path: str | Path | None = None) -> None:
        super().__init__(config_path=config_path)
        adwin_config = self.config.get("stream_detectors", {}).get("adwin", {})
        delta = float(adwin_config.get("delta", 0.002))
        clock = int(adwin_config.get("clock", 32))
        max_buckets = int(adwin_config.get("max_buckets", 5))
        min_window_length = int(adwin_config.get("min_window_length", 5))
        grace_period = int(adwin_config.get("grace_period", 10))

        self.detector = drift.ADWIN(
            delta=delta,
            clock=clock,
            max_buckets=max_buckets,
            min_window_length=min_window_length,
            grace_period=grace_period,
        )

    def update(self, error_value: float, batch_index: int = -1, metric_name: str = "prediction_error") -> bool:
        """Update ADWIN with new error value and return drift state."""
        if self._should_skip_metric(metric_name):
            return self._drift_detected
        self.detector.update(float(error_value))
        self._drift_detected = bool(self.detector.drift_detected)

        if self._drift_detected:
            self._record_event(batch_index=batch_index, metric_name=metric_name, metric_value=float(error_value))
        return self._drift_detected


class DDMDetector(_BaseStreamDetector):
    """Wrap ``river.drift.DDM`` for classification error-rate drift detection."""

    detector_name = "DDM"

    def __init__(self, config_path: str | Path | None = None) -> None:
        super().__init__(config_path=config_path)
        ddm_config = self.config.get("stream_detectors", {}).get("ddm", {})
        warm_start = int(ddm_config.get("warm_start", 30))
        warning_threshold = float(ddm_config.get("warning_threshold", 2.0))
        drift_threshold = float(ddm_config.get("drift_threshold", 3.0))

        self.detector = drift.binary.DDM(
            warm_start=warm_start,
            warning_threshold=warning_threshold,
            drift_threshold=drift_threshold,
        )

    def update(self, error_value: float, batch_index: int = -1, metric_name: str = "classification_error") -> bool:
        """Update DDM with 0/1 error signal and return drift state."""
        if self._should_skip_metric(metric_name):
            return self._drift_detected
        error_signal = int(float(error_value) > 0.0)
        self.detector.update(error_signal)
        self._drift_detected = bool(self.detector.drift_detected)

        if self._drift_detected:
            self._record_event(batch_index=batch_index, metric_name=metric_name, metric_value=float(error_signal))
        return self._drift_detected


class PageHinkleyDetector(_BaseStreamDetector):
    """Wrap ``river.drift.PageHinkley`` for sudden probability-mean shift detection."""

    detector_name = "PageHinkley"

    def __init__(self, config_path: str | Path | None = None) -> None:
        super().__init__(config_path=config_path)
        ph_config = self.config.get("stream_detectors", {}).get("page_hinkley", {})
        min_instances = int(ph_config.get("min_instances", 30))
        delta = float(ph_config.get("delta", 0.005))
        threshold = float(ph_config.get("threshold", 50.0))
        alpha = float(ph_config.get("alpha", 0.9999))
        mode = str(ph_config.get("mode", "both"))

        self.detector = drift.PageHinkley(
            min_instances=min_instances,
            delta=delta,
            threshold=threshold,
            alpha=alpha,
            mode=mode,
        )

    def update(
        self,
        probability_value: float,
        batch_index: int = -1,
        metric_name: str = "prediction_probability",
    ) -> bool:
        """Update Page-Hinkley with probability stream value and return drift state."""
        if self._should_skip_metric(metric_name):
            return self._drift_detected
        self.detector.update(float(probability_value))
        self._drift_detected = bool(self.detector.drift_detected)

        if self._drift_detected:
            self._record_event(
                batch_index=batch_index,
                metric_name=metric_name,
                metric_value=float(probability_value),
            )
        return self._drift_detected
