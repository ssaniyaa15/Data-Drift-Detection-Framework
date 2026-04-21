"""Alert generation and persistence for drift monitoring outputs."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from src.constants import ID_COLUMNS


AlertLevel = Literal["LOW", "MEDIUM", "HIGH"]
FEATURE_WEIGHTS = {
    "A1Cresult": 3.0,
    "max_glu_serum": 3.0,
    "insulin": 2.5,
    "metformin": 2.0,
    "num_medications": 2.0,
    "time_in_hospital": 2.0,
    "num_lab_procedures": 1.5,
    "num_diagnoses": 1.5,
    "age": 1.0,
}
FEATURE_CLINICAL_CONTEXT = {
    "A1Cresult": (
        "HbA1c test result - a key diabetes control indicator. "
        "Drift here suggests the patient population glycemic profile has changed."
    ),
    "max_glu_serum": (
        "Maximum serum glucose category - drift indicates shifting acute glycemic severity at admission."
    ),
    "insulin": (
        "Insulin prescription pattern - drift suggests treatment protocol changes across the hospital system."
    ),
    "metformin": (
        "Metformin prescribing pattern - drift may reflect changing outpatient diabetes management or formulary policy."
    ),
    "num_medications": (
        "Total medications prescribed - drift often correlates with patient complexity shifts."
    ),
    "time_in_hospital": (
        "Length of stay - drift may indicate changes in discharge protocols or patient severity mix."
    ),
    "num_lab_procedures": (
        "Laboratory testing intensity - drift can reflect altered diagnostic workups or case complexity."
    ),
    "num_diagnoses": (
        "Number of documented diagnoses - drift suggests evolving multimorbidity burden in incoming patients."
    ),
    "age": (
        "Patient age distribution - drift indicates demographic shifts that can alter baseline readmission risk."
    ),
}


def generate_batch_summary(batch_record: dict[str, Any], baseline_metrics: dict[str, Any]) -> str:
    """Generate a concise 3-sentence narrative for batch replay analysis."""
    batch_id = str(batch_record.get("batch_id", "unknown_batch"))
    timestamp = str(batch_record.get("timestamp", "unknown time"))
    statistical = batch_record.get("statistical_drift", {})
    features = statistical.get("features", {}) if isinstance(statistical, dict) else {}
    drifted_features = [
        feature_name
        for feature_name, payload in features.items()
        if isinstance(payload, dict) and payload.get("drift_detected") is True
    ]

    psi_rank = sorted(
        (
            (
                feature_name,
                float(
                    (
                        payload.get("psi", {})
                        if isinstance(payload.get("psi"), dict)
                        else {}
                    ).get("psi", 0.0)
                ),
            )
            for feature_name, payload in features.items()
            if isinstance(payload, dict)
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    top_features = [feature for feature, _ in psi_rank[:2] if feature]

    concept = batch_record.get("concept_drift", {})
    calibration_metrics = concept.get("calibration_metrics", {}) if isinstance(concept, dict) else {}
    batch_auc = calibration_metrics.get("auc_roc") if isinstance(calibration_metrics, dict) else None

    baseline_auc = None
    baseline_auc_payload = baseline_metrics.get("auc_roc", {}) if isinstance(baseline_metrics, dict) else {}
    if isinstance(baseline_auc_payload, dict) and isinstance(baseline_auc_payload.get("mean"), (int, float)):
        baseline_auc = float(baseline_auc_payload.get("mean"))

    sentence_1 = (
        f"In {batch_id} (processed at {timestamp}), "
        f"{len(drifted_features)} features showed significant drift compared to the training baseline."
    )
    if top_features:
        sentence_2 = (
            f"The most affected were {', '.join(top_features)}, "
            "suggesting a possible shift in patient acuity or care pathway mix."
        )
    else:
        sentence_2 = (
            "No single dominant feature drove the shift, indicating broader low-intensity distributional movement."
        )

    if isinstance(batch_auc, (int, float)) and baseline_auc is not None:
        sentence_3 = (
            f"Model AUC in this batch was {float(batch_auc):.2f}, "
            f"compared with a baseline of {baseline_auc:.2f}."
        )
    elif isinstance(batch_auc, (int, float)):
        sentence_3 = f"Model AUC in this batch was {float(batch_auc):.2f}."
    elif baseline_auc is not None:
        sentence_3 = f"Baseline training AUC is {baseline_auc:.2f}; batch-level AUC was unavailable."
    else:
        sentence_3 = "Batch-level and baseline AUC values were unavailable for direct comparison."

    return f"{sentence_1} {sentence_2} {sentence_3}"


class AlertRecord(BaseModel):
    """Validated alert payload stored in SQLite."""

    timestamp: str
    batch_id: str
    alert_level: AlertLevel
    detector_name: str
    affected_features: list[str] = Field(default_factory=list)
    drift_score: float
    recommended_action: str
    suppressed_by_cooldown: bool = False
    root_cause_narrative: str = ""


class AlertEngine:
    """Classify drift events and store structured alert records."""

    def __init__(self, config_path: str | Path | None = None, db_path: str | Path | None = None) -> None:
        """Initialize config, database path, and schema."""
        project_root = Path(__file__).resolve().parents[2]
        processed_dir = project_root / "data" / "processed"

        self.config_path = Path(config_path) if config_path else project_root / "config.yaml"
        self.db_path = Path(db_path) if db_path else processed_dir / "alerts.db"
        self.config = self._load_config()

        self.psi_threshold = float(self.config.get("drift_thresholds", {}).get("psi_threshold", 0.2))
        self.significance_p_value = float(self.config.get("drift_thresholds", {}).get("ks_p_value", 0.05))
        self.alert_cooldown_batches = int(self.config.get("alert_cooldown_batches", 5))
        self._last_high_alert_time: str | None = None
        self._last_high_alert_batch_index: int | None = None
        self._latest_feature_psi: dict[str, float] = {}

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_database()

    def _load_config(self) -> dict[str, Any]:
        """Load YAML configuration."""
        if not self.config_path.exists():
            return {}
        with self.config_path.open("r", encoding="utf-8") as config_file:
            loaded = yaml.safe_load(config_file) or {}
        if not isinstance(loaded, dict):
            return {}
        return loaded

    def _initialize_database(self) -> None:
        """Create the alerts table if it does not exist."""
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    alert_level TEXT NOT NULL,
                    detector_name TEXT NOT NULL,
                    affected_features TEXT NOT NULL,
                    drift_score REAL NOT NULL,
                    recommended_action TEXT NOT NULL,
                    suppressed_by_cooldown INTEGER NOT NULL DEFAULT 0,
                    root_cause_narrative TEXT NOT NULL DEFAULT ''
                );
                """
            )
            existing_columns = {
                str(row[1]) for row in connection.execute("PRAGMA table_info(alerts);").fetchall()
            }
            if "suppressed_by_cooldown" not in existing_columns:
                connection.execute(
                    "ALTER TABLE alerts ADD COLUMN suppressed_by_cooldown INTEGER NOT NULL DEFAULT 0;"
                )
            if "root_cause_narrative" not in existing_columns:
                connection.execute(
                    "ALTER TABLE alerts ADD COLUMN root_cause_narrative TEXT NOT NULL DEFAULT '';"
                )
            connection.commit()

    @staticmethod
    def _utc_timestamp() -> str:
        """Return UTC timestamp in ISO format."""
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _recommended_action(alert_level: AlertLevel, affected_count: int) -> str:
        """Generate human-readable action recommendation by alert level."""
        if alert_level == "HIGH":
            return (
                f"Significant distribution shift detected in {affected_count} features. "
                "Model retraining recommended."
            )
        if alert_level == "MEDIUM":
            return (
                f"Noticeable drift detected in {affected_count} features. "
                "Increase monitoring frequency and review model performance."
            )
        return (
            f"Early drift signal detected in {affected_count} features. "
            "Continue observation and validate feature data quality."
        )

    def _extract_statistical_signals(self, statistical_report: dict[str, Any] | None) -> dict[str, Any]:
        """Parse statistical detector report into standardized counts and scores."""
        if not statistical_report:
            return {
                "drifted_features": [],
                "feature_psi": {},
                "weighted_drift_score": 0.0,
                "statistical_drift_detected": False,
            }

        features = statistical_report.get("features", {})
        drifted_features: list[str] = []
        feature_psi: dict[str, float] = {}
        weighted_drift_score = 0.0

        for feature_name, feature_payload in features.items():
            weight = self._feature_weight(feature_name)
            if weight == 0.0:
                continue

            if not isinstance(feature_payload, dict):
                continue

            rolling_psi_info = feature_payload.get("rolling_psi")
            psi_info = rolling_psi_info if isinstance(rolling_psi_info, dict) else feature_payload.get("psi")
            psi_value = 0.0
            if isinstance(psi_info, dict) and "psi" in psi_info:
                psi_value = float(psi_info.get("psi", 0.0))

            if feature_payload.get("drift_detected") is True:
                drifted_features.append(feature_name)
                feature_psi[feature_name] = psi_value
                weighted_drift_score += psi_value * weight

        return {
            "drifted_features": drifted_features,
            "feature_psi": feature_psi,
            "weighted_drift_score": float(weighted_drift_score),
            "statistical_drift_detected": bool(len(drifted_features) > 0),
        }

    @staticmethod
    def _stream_triggered(stream_report: dict[str, Any] | None) -> bool:
        """Return whether any stream detector indicates drift."""
        if not stream_report:
            return False
        if isinstance(stream_report.get("drift_detected"), bool):
            return bool(stream_report.get("drift_detected"))

        detector_payloads = stream_report.get("detectors", stream_report)
        if isinstance(detector_payloads, dict):
            for payload in detector_payloads.values():
                if isinstance(payload, dict) and payload.get("drift_detected") is True:
                    return True
        return False

    @staticmethod
    def _concept_triggered(concept_report: dict[str, Any] | None) -> bool:
        """Return whether concept drift indicates meaningful movement."""
        return bool(concept_report and concept_report.get("overall_drift_detected"))

    @staticmethod
    def _parse_batch_index(batch_id: str) -> int | None:
        """Parse integer index from ``batch_###`` identifiers."""
        suffix = str(batch_id).split("_")[-1]
        return int(suffix) if suffix.isdigit() else None

    @staticmethod
    def _feature_weight(feature_name: str) -> float:
        """Return configured feature weight with ID safeguards."""
        if feature_name in ID_COLUMNS:
            return 0.0
        return float(FEATURE_WEIGHTS.get(feature_name, 1.0))

    def generate_narrative(self, alert_record: AlertRecord) -> str:
        """Build human-readable root cause and clinical action narrative."""
        top_features = sorted(
            (
                feature
                for feature in alert_record.affected_features
                if feature in self._latest_feature_psi
            ),
            key=lambda feature_name: self._latest_feature_psi.get(feature_name, 0.0),
            reverse=True,
        )[:3]
        if not top_features:
            focus_sentence = (
                "No dominant feature-level shift was isolated for this batch, but aggregate drift signals remain active."
            )
        else:
            context_parts = [
                FEATURE_CLINICAL_CONTEXT.get(
                    feature,
                    f"{feature} shifted meaningfully and may indicate a change in patient mix or workflow dynamics.",
                )
                for feature in top_features
            ]
            focus_sentence = " ".join(context_parts)

        if alert_record.alert_level == "HIGH":
            action_sentence = "Trigger model retraining and notify clinical informatics team."
        elif alert_record.alert_level == "MEDIUM":
            action_sentence = "Review model predictions for affected patient subgroups."
        else:
            action_sentence = "Continue monitoring."

        if top_features:
            dominant = ", ".join(top_features)
            intro = f"Most influential drifted features in this alert are {dominant}."
        else:
            intro = "This alert is driven by a broad distributional shift rather than one isolated feature."
        return f"{intro} {focus_sentence} {action_sentence}"

    def _classify_alert(
        self,
        batch_id: str,
        stats_signals: dict[str, Any],
        stream_triggered: bool,
        concept_triggered: bool,
    ) -> tuple[AlertLevel | None, list[str], float, bool]:
        """Apply LOW/MEDIUM/HIGH classification rules from detector outputs."""
        features = [
            feature
            for feature in list(dict.fromkeys(stats_signals.get("drifted_features", [])))
            if feature not in ID_COLUMNS
        ]
        self._latest_feature_psi = {
            feature: float(score)
            for feature, score in stats_signals.get("feature_psi", {}).items()
            if feature in features
        }
        weighted_drift_score = float(stats_signals.get("weighted_drift_score", 0.0))
        statistical_drift_detected = bool(stats_signals.get("statistical_drift_detected", False))
        combined_signal = stream_triggered or concept_triggered

        if not statistical_drift_detected and not combined_signal:
            return None, [], 0.0, False

        if weighted_drift_score < 1.0:
            level: AlertLevel = "LOW"
        elif weighted_drift_score <= 3.0:
            level = "MEDIUM"
        else:
            level = "HIGH"

        if level == "HIGH" and (not statistical_drift_detected or not combined_signal):
            level = "MEDIUM"
        elif level == "MEDIUM" and not statistical_drift_detected and combined_signal:
            level = "MEDIUM"

        suppressed_by_cooldown = False
        if level == "HIGH":
            current_batch_index = self._parse_batch_index(batch_id)
            if (
                current_batch_index is not None
                and self._last_high_alert_batch_index is not None
                and (current_batch_index - self._last_high_alert_batch_index) <= self.alert_cooldown_batches
            ):
                level = "MEDIUM"
                suppressed_by_cooldown = True
            else:
                self._last_high_alert_batch_index = current_batch_index
                self._last_high_alert_time = self._utc_timestamp()

        return level, features, weighted_drift_score, suppressed_by_cooldown

    def _save_alert(self, alert: AlertRecord) -> None:
        """Persist one alert record into SQLite."""
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO alerts (
                    timestamp, batch_id, alert_level, detector_name,
                    affected_features, drift_score, recommended_action, suppressed_by_cooldown,
                    root_cause_narrative
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    alert.timestamp,
                    alert.batch_id,
                    alert.alert_level,
                    alert.detector_name,
                    json.dumps(alert.affected_features),
                    alert.drift_score,
                    alert.recommended_action,
                    int(alert.suppressed_by_cooldown),
                    alert.root_cause_narrative,
                ),
            )
            connection.commit()

    def process_reports(
        self,
        batch_id: str,
        statistical_report: dict[str, Any] | None = None,
        stream_report: dict[str, Any] | None = None,
        concept_report: dict[str, Any] | None = None,
        performance_report: dict[str, Any] | None = None,
    ) -> AlertRecord | None:
        """Create and persist an alert from combined detector reports.

        Args:
            batch_id: Stream batch identifier.
            statistical_report: Output from the statistical drift detector.
            stream_report: Output from stream detectors (ADWIN/DDM/PageHinkley).
            concept_report: Output from the concept drift monitor.
            performance_report: Optional model performance status report.

        Returns:
            Validated alert record or ``None`` when no alert condition is met.
        """
        stats_signals = self._extract_statistical_signals(statistical_report)
        stream_trigger = self._stream_triggered(stream_report)
        concept_trigger = self._concept_triggered(concept_report)

        level, affected_features, drift_score, suppressed_by_cooldown = self._classify_alert(
            batch_id=batch_id,
            stats_signals=stats_signals,
            stream_triggered=stream_trigger,
            concept_triggered=concept_trigger,
        )

        if level is None:
            return None

        recommended_action = self._recommended_action(level, len(affected_features))
        alert = AlertRecord(
            timestamp=self._utc_timestamp(),
            batch_id=batch_id,
            alert_level=level,
            detector_name="combined_drift_engine",
            affected_features=affected_features,
            drift_score=float(drift_score),
            recommended_action=recommended_action,
            suppressed_by_cooldown=suppressed_by_cooldown,
        )
        alert.root_cause_narrative = self.generate_narrative(alert)
        self._save_alert(alert)
        return alert

    def get_recent_alerts(self, n: int = 50) -> list[dict[str, Any]]:
        """Return the most recent ``n`` alerts from SQLite."""
        query = """
            SELECT timestamp, batch_id, alert_level, detector_name,
                   affected_features, drift_score, recommended_action, suppressed_by_cooldown,
                   root_cause_narrative
            FROM alerts
            ORDER BY id DESC
            LIMIT ?;
        """
        with sqlite3.connect(self.db_path) as connection:
            rows = connection.execute(query, (int(n),)).fetchall()

        results: list[dict[str, Any]] = []
        for (
            timestamp,
            batch_id,
            alert_level,
            detector_name,
            affected_features,
            drift_score,
            action,
            suppressed_by_cooldown,
            root_cause_narrative,
        ) in rows:
            results.append(
                {
                    "timestamp": timestamp,
                    "batch_id": batch_id,
                    "alert_level": alert_level,
                    "detector_name": detector_name,
                    "affected_features": json.loads(affected_features),
                    "drift_score": float(drift_score),
                    "recommended_action": action,
                    "suppressed_by_cooldown": bool(suppressed_by_cooldown),
                    "root_cause_narrative": str(root_cause_narrative or ""),
                }
            )
        return results
