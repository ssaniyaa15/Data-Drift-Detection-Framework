"""PDF exporter for drift monitoring summaries across batch ranges."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Spacer, Paragraph, Table, TableStyle


class DriftReportExporter:
    """Generate PDF summaries from drift logs and alert history."""

    def __init__(
        self,
        drift_log_path: str | Path | None = None,
        alerts_db_path: str | Path | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parents[1]
        processed_dir = project_root / "data" / "processed"
        self.drift_log_path = Path(drift_log_path) if drift_log_path else processed_dir / "drift_log.jsonl"
        self.alerts_db_path = Path(alerts_db_path) if alerts_db_path else processed_dir / "alerts.db"

    @staticmethod
    def _parse_batch_number(batch_id: str) -> int | None:
        """Extract numeric batch index from IDs like 'batch_12'."""
        if not isinstance(batch_id, str):
            return None
        if not batch_id.startswith("batch_"):
            return None
        suffix = batch_id.split("_")[-1]
        if not suffix.isdigit():
            return None
        return int(suffix)

    def _load_drift_log(self) -> pd.DataFrame:
        """Load drift report JSONL file into a DataFrame."""
        if not self.drift_log_path.exists():
            return pd.DataFrame()

        rows: list[dict[str, Any]] = []
        with self.drift_log_path.open("r", encoding="utf-8") as log_file:
            for line in log_file:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        if not rows:
            return pd.DataFrame()
        frame = pd.DataFrame(rows)
        frame["batch_number"] = frame["batch_id"].apply(self._parse_batch_number)
        return frame

    def _load_alerts(self) -> pd.DataFrame:
        """Load alert records from SQLite."""
        if not self.alerts_db_path.exists():
            return pd.DataFrame()

        query = """
            SELECT timestamp, batch_id, alert_level, detector_name,
                   affected_features, drift_score, recommended_action
            FROM alerts
        """
        with sqlite3.connect(self.alerts_db_path) as connection:
            alerts = pd.read_sql_query(query, connection)
        alerts["batch_number"] = alerts["batch_id"].apply(self._parse_batch_number)
        return alerts

    @staticmethod
    def _table_style() -> TableStyle:
        """Return a consistent table style for PDF sections."""
        return TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
                ("TOPPADDING", (0, 1), (-1, -1), 4),
            ]
        )

    @staticmethod
    def _summarize_feature_drift(selected_drift: pd.DataFrame) -> list[list[Any]]:
        """Create feature drift summary table rows."""
        feature_counter: Counter[str] = Counter()
        psi_tracker: dict[str, list[float]] = {}

        for _, row in selected_drift.iterrows():
            statistical = row.get("statistical_drift")
            if not isinstance(statistical, dict):
                continue
            features = statistical.get("features", {})
            if not isinstance(features, dict):
                continue
            for feature_name, payload in features.items():
                if not isinstance(payload, dict):
                    continue
                if payload.get("drift_detected") is True:
                    feature_counter[feature_name] += 1

                psi_payload = payload.get("psi")
                if isinstance(psi_payload, dict) and isinstance(psi_payload.get("psi"), (int, float)):
                    psi_tracker.setdefault(feature_name, []).append(float(psi_payload["psi"]))

        rows = [["Feature", "Batches Flagged", "Mean PSI"]]
        for feature_name, count in feature_counter.most_common(20):
            psi_values = psi_tracker.get(feature_name, [])
            mean_psi = float(sum(psi_values) / len(psi_values)) if psi_values else 0.0
            rows.append([feature_name, count, f"{mean_psi:.4f}"])
        if len(rows) == 1:
            rows.append(["No drifted features in range", 0, "0.0000"])
        return rows

    @staticmethod
    def _summarize_alert_counts(selected_alerts: pd.DataFrame) -> list[list[Any]]:
        """Create alert count table rows by severity."""
        rows = [["Alert Level", "Count"]]
        if selected_alerts.empty:
            rows.extend([["LOW", 0], ["MEDIUM", 0], ["HIGH", 0]])
            return rows

        counts = selected_alerts["alert_level"].value_counts().to_dict()
        for level in ["LOW", "MEDIUM", "HIGH"]:
            rows.append([level, int(counts.get(level, 0))])
        return rows

    def export_batch_range(
        self,
        start_batch: int,
        end_batch: int,
        output_path: str | Path | None = None,
    ) -> Path:
        """Export a PDF summary report for a selected inclusive batch range."""
        if start_batch > end_batch:
            raise ValueError("start_batch must be <= end_batch.")

        selected_output = (
            Path(output_path)
            if output_path
            else Path(__file__).resolve().parents[1]
            / "data"
            / "processed"
            / f"drift_report_batches_{start_batch}_{end_batch}.pdf"
        )
        selected_output.parent.mkdir(parents=True, exist_ok=True)

        drift_df = self._load_drift_log()
        alerts_df = self._load_alerts()

        selected_drift = drift_df[
            (drift_df["batch_number"] >= start_batch) & (drift_df["batch_number"] <= end_batch)
        ].copy()
        selected_alerts = alerts_df[
            (alerts_df["batch_number"] >= start_batch) & (alerts_df["batch_number"] <= end_batch)
        ].copy()

        styles = getSampleStyleSheet()
        story = []

        story.append(Paragraph("Clinical Drift Monitoring Report", styles["Title"]))
        story.append(Spacer(1, 8))
        story.append(
            Paragraph(
                (
                    f"Batch range: {start_batch} to {end_batch}<br/>"
                    f"Generated at: {datetime.now(timezone.utc).isoformat()}<br/>"
                    f"Total batches covered: {len(selected_drift)}"
                ),
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 12))

        summary_rows = [
            ["Metric", "Value"],
            ["Batches processed in range", len(selected_drift)],
            ["Batches with alerts", int(selected_alerts["batch_id"].nunique()) if not selected_alerts.empty else 0],
            ["Total alerts", len(selected_alerts)],
        ]
        summary_table = Table(summary_rows, hAlign="LEFT")
        summary_table.setStyle(self._table_style())
        story.append(summary_table)
        story.append(Spacer(1, 12))

        story.append(Paragraph("Feature Drift Summary", styles["Heading2"]))
        feature_rows = self._summarize_feature_drift(selected_drift)
        feature_table = Table(feature_rows, hAlign="LEFT")
        feature_table.setStyle(self._table_style())
        story.append(feature_table)
        story.append(Spacer(1, 12))

        story.append(Paragraph("Alert Count Summary", styles["Heading2"]))
        alert_rows = self._summarize_alert_counts(selected_alerts)
        alert_table = Table(alert_rows, hAlign="LEFT")
        alert_table.setStyle(self._table_style())
        story.append(alert_table)

        if not selected_alerts.empty:
            story.append(Spacer(1, 12))
            story.append(Paragraph("Recent Alerts in Selected Range", styles["Heading2"]))
            detail_rows = [["Timestamp", "Batch", "Level", "Detector", "Drift Score"]]
            for _, row in selected_alerts.sort_values("timestamp", ascending=False).head(20).iterrows():
                detail_rows.append(
                    [
                        str(row.get("timestamp", "")),
                        str(row.get("batch_id", "")),
                        str(row.get("alert_level", "")),
                        str(row.get("detector_name", "")),
                        f"{float(row.get('drift_score', 0.0)):.4f}",
                    ]
                )
            details_table = Table(detail_rows, hAlign="LEFT")
            details_table.setStyle(self._table_style())
            story.append(details_table)

        document = SimpleDocTemplate(str(selected_output), pagesize=letter)
        document.build(story)
        return selected_output
