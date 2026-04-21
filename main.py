"""Main orchestration loop for streaming clinical drift monitoring."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from rich.console import Console

from src.alerts.alert_engine import AlertEngine, AlertRecord
from src.detectors.concept_drift import ConceptDriftMonitor
from src.detectors.statistical import StatisticalDriftDetector
from src.detectors.stream_detectors import ADWINDetector
from src.ingestion.data_loader import DataLoader
from src.models.predictor import ModelPredictor
from src.models.train import train_and_evaluate
from src.preprocessing.pipeline import ClinicalPreprocessor
from src.validation.schema_validator import SchemaValidator


LOGGER = logging.getLogger(__name__)


def _setup_logging() -> None:
    """Configure application logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _encode_target_labels(target_series: pd.Series) -> pd.Series:
    """Encode readmission labels to binary values used in monitoring."""
    mapping = {"<30": 1, ">30": 0, "NO": 0}
    return target_series.map(mapping).fillna(0).astype(int)


def _ensure_artifacts(
    loader: DataLoader,
    preprocessor: ClinicalPreprocessor,
    model_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare reference/production windows and ensure preprocess/model artifacts exist."""
    reference_df, production_df = loader.prepare_windows()

    if not preprocessor.pipeline_path.exists():
        LOGGER.info("Fitting preprocessing pipeline from reference data.")
        preprocessor.fit_transform(reference_df)
    else:
        preprocessor.pipeline = joblib.load(preprocessor.pipeline_path)

    if not model_path.exists():
        LOGGER.info("Model artifact not found. Training baseline model.")
        train_and_evaluate()

    return reference_df, production_df


def _extract_drifted_features(statistical_report: dict[str, Any]) -> list[str]:
    """Collect feature names flagged for drift in the statistical report."""
    features_payload = statistical_report.get("features", {})
    return [
        feature_name
        for feature_name, feature_report in features_payload.items()
        if isinstance(feature_report, dict) and feature_report.get("drift_detected") is True
    ]


def _load_baseline_metrics(metrics_path: Path) -> dict[str, Any]:
    """Load baseline model metrics if available."""
    if not metrics_path.exists():
        return {}
    with metrics_path.open("r", encoding="utf-8") as metrics_file:
        return json.load(metrics_file)


def _ensure_required_columns(batch_df: pd.DataFrame, required_columns: list[str]) -> pd.DataFrame:
    """Add missing required columns as NaN to keep downstream processing robust."""
    missing = [column for column in required_columns if column not in batch_df.columns]
    if not missing:
        return batch_df
    patched = batch_df.copy()
    for column in missing:
        patched[column] = np.nan
    LOGGER.warning("Added missing required columns as NaN: %s", ", ".join(sorted(missing)))
    return patched


def _build_performance_report(
    batch_df: pd.DataFrame,
    batch_predictions: np.ndarray,
    baseline_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Compute simple batch-level performance degradation signal."""
    if "readmitted" not in batch_df.columns:
        return {"available": False, "performance_degradation": False}

    actuals = _encode_target_labels(batch_df["readmitted"])
    predicted_labels = (batch_predictions >= 0.5).astype(int)
    f1 = float(
        2
        * (np.sum((predicted_labels == 1) & (actuals.to_numpy() == 1)))
        / max(
            2 * np.sum((predicted_labels == 1) & (actuals.to_numpy() == 1))
            + np.sum((predicted_labels == 1) & (actuals.to_numpy() == 0))
            + np.sum((predicted_labels == 0) & (actuals.to_numpy() == 1)),
            1,
        )
    )

    baseline_f1 = baseline_metrics.get("f1", {})
    baseline_mean = float(baseline_f1.get("mean", 0.0))
    baseline_std = float(baseline_f1.get("std", 0.0))
    degradation_threshold = baseline_mean - baseline_std
    degraded = bool(f1 < degradation_threshold) if baseline_f1 else False

    return {
        "available": True,
        "f1": f1,
        "baseline_f1_mean": baseline_mean,
        "baseline_f1_std": baseline_std,
        "degradation_threshold": degradation_threshold,
        "performance_degradation": degraded,
    }


def _update_stream_detector(
    adwin_detector: ADWINDetector,
    batch_df: pd.DataFrame,
    batch_predictions: np.ndarray,
    batch_index: int,
) -> dict[str, Any]:
    """Update ADWIN using per-record prediction error signal."""
    if "readmitted" in batch_df.columns:
        actuals = _encode_target_labels(batch_df["readmitted"]).to_numpy()
        predicted_labels = (batch_predictions >= 0.5).astype(int)
        errors = np.abs(actuals - predicted_labels).astype(float)
    else:
        # If ground truth is unavailable, use confidence distance as a proxy signal.
        errors = np.abs(batch_predictions - 0.5) * 2.0

    for error_value in errors:
        adwin_detector.update(
            error_value=float(error_value),
            batch_index=batch_index,
            metric_name="prediction_error",
        )

    history = adwin_detector.get_drift_history()
    return {
        "drift_detected": adwin_detector.drift_detected,
        "detectors": {
            "ADWIN": {
                "drift_detected": adwin_detector.drift_detected,
                "events": history[-5:],
            }
        },
    }


def _append_jsonl(log_path: Path, payload: dict[str, Any]) -> None:
    """Append one JSON object line to drift log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(payload, default=str) + "\n")


def _print_batch_summary(
    console: Console,
    batch_id: str,
    drifted_features: list[str],
    concept_report: dict[str, Any],
    alert: AlertRecord | None,
) -> None:
    """Print colored batch summary line to the terminal."""
    if alert is None:
        level_label = "NONE"
        color = "green"
        action = "No alert triggered."
    else:
        level_label = alert.alert_level
        color = {"LOW": "yellow", "MEDIUM": "orange1", "HIGH": "red"}[alert.alert_level]
        action = alert.recommended_action

    features_text = ", ".join(drifted_features[:8])
    if len(drifted_features) > 8:
        features_text += ", ..."
    if not features_text:
        features_text = "None"

    console.print(
        f"[bold cyan]Batch[/] {batch_id} | "
        f"[bold {color}]Alert: {level_label}[/] | "
        f"[white]Drifted features:[/] {features_text}"
    )
    calibration_metrics = concept_report.get("calibration_metrics", {}) if isinstance(concept_report, dict) else {}
    brier_score = calibration_metrics.get("brier_score")
    if isinstance(brier_score, (int, float)):
        if brier_score < 0.10:
            brier_color = "green"
        elif brier_score <= 0.15:
            brier_color = "yellow"
        else:
            brier_color = "red"
        ece_value = calibration_metrics.get("ece")
        mean_pred = calibration_metrics.get("mean_predicted_proba")
        actual_rate = calibration_metrics.get("actual_positive_rate")
        console.print(
            f"[white]Calibration:[/] "
            f"Brier=[bold {brier_color}]{float(brier_score):.4f}[/], "
            f"ECE={float(ece_value):.4f} | "
            f"Mean p={float(mean_pred):.4f}, Actual+={float(actual_rate):.4f}"
        )
    console.print(f"[dim]Action:[/] {action}")


def main() -> None:
    """Run project entrypoint with train/monitor/dashboard modes."""
    parser = argparse.ArgumentParser(description="Clinical drift detection framework runner.")
    parser.add_argument(
        "--mode",
        choices=["train", "monitor", "dashboard"],
        default="monitor",
        help="Execution mode: train model, monitor stream, or launch dashboard.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Batch size for monitor mode streaming loop.",
    )
    args = parser.parse_args()

    _setup_logging()
    project_root = Path(__file__).resolve().parent
    processed_dir = project_root / "data" / "processed"
    model_path = processed_dir / "model.joblib"

    loader = DataLoader()
    preprocessor = ClinicalPreprocessor()

    if args.mode == "train":
        reference_df, _ = loader.prepare_windows()
        preprocessor.fit_transform(reference_df)
        train_and_evaluate()
        LOGGER.info("Training mode complete.")
        return

    if args.mode == "dashboard":
        dashboard_path = project_root / "src" / "dashboard" / "app.py"
        command = [sys.executable, "-m", "streamlit", "run", str(dashboard_path)]
        LOGGER.info("Launching dashboard: %s", " ".join(command))
        subprocess.run(command, check=True)
        return

    console = Console()
    drift_log_path = processed_dir / "drift_log.jsonl"
    baseline_metrics_path = processed_dir / "baseline_metrics.json"
    reference_df, _ = _ensure_artifacts(loader, preprocessor, model_path)
    predictor = ModelPredictor(model_path=model_path, preprocessor_path=preprocessor.pipeline_path)
    statistical_detector = StatisticalDriftDetector()
    adwin_detector = ADWINDetector()
    concept_monitor = ConceptDriftMonitor()
    alert_engine = AlertEngine()
    schema_validator = SchemaValidator()
    baseline_metrics = _load_baseline_metrics(baseline_metrics_path)

    for batch_index, batch_df in enumerate(loader.stream_batch(batch_size=args.batch_size), start=1):
        batch_id = f"batch_{batch_index}"
        timestamp = datetime.now(timezone.utc).isoformat()

        try:
            batch_df = _ensure_required_columns(batch_df, list(SchemaValidator.EXPECTED_SCHEMA.keys()))
            validation_report = schema_validator.validate(batch_df)
            if validation_report.get("passed") is False:
                LOGGER.warning(
                    "Data validation warnings for %s: %s",
                    batch_id,
                    validation_report.get("warnings", []),
                )

            _ = preprocessor.transform(batch_df)
            batch_predictions = predictor.predict_proba(batch_df)

            statistical_report = statistical_detector.run_full_report(reference_df, batch_df)
            stream_report = _update_stream_detector(adwin_detector, batch_df, batch_predictions, batch_index)
            concept_report = concept_monitor.summarize_drift(batch_df, batch_predictions)
            performance_report = _build_performance_report(batch_df, batch_predictions, baseline_metrics)

            unified_report: dict[str, Any] = {
                "batch_id": batch_id,
                "timestamp": timestamp,
                "statistical_drift": statistical_report,
                "stream_drift": stream_report,
                "concept_drift": concept_report,
                "data_validation": validation_report,
                "data_quality_warning": bool(validation_report.get("critical_warning_count", 0) > 3),
            }

            alert = alert_engine.process_reports(
                batch_id=batch_id,
                statistical_report=statistical_report,
                stream_report=stream_report,
                concept_report=concept_report,
                performance_report=performance_report,
                data_validation_report=validation_report,
            )

            if alert is not None:
                unified_report["alert"] = alert.model_dump()
            unified_report["performance"] = performance_report

            _append_jsonl(drift_log_path, unified_report)
            _print_batch_summary(
                console=console,
                batch_id=batch_id,
                drifted_features=_extract_drifted_features(statistical_report),
                concept_report=concept_report,
                alert=alert,
            )
        except Exception as exc:
            LOGGER.exception("Error processing %s: %s", batch_id, exc)
            error_report = {
                "batch_id": batch_id,
                "timestamp": timestamp,
                "statistical_drift": {},
                "stream_drift": {},
                "concept_drift": {},
                "error": str(exc),
            }
            _append_jsonl(drift_log_path, error_report)
            console.print(f"[bold red]Batch {batch_id} failed:[/] {exc}")


if __name__ == "__main__":
    main()
