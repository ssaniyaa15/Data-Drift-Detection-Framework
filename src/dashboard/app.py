"""Streamlit dashboard for clinical drift monitoring."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.alerts.alert_engine import generate_batch_summary
from src.constants import ID_COLUMNS
from src.detectors.concept_drift import ConceptDriftMonitor
from src.detectors.statistical import StatisticalDriftDetector
from src.detectors.stream_detectors import ADWINDetector
from src.ingestion.data_loader import DataLoader
from src.models.predictor import ModelPredictor
from src.preprocessing.pipeline import get_feature_names


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DRIFT_LOG_PATH = PROCESSED_DIR / "drift_log.jsonl"
ALERTS_DB_PATH = PROCESSED_DIR / "alerts.db"
BASELINE_METRICS_PATH = PROCESSED_DIR / "baseline_metrics.json"
LOGGER = logging.getLogger(__name__)


def _parse_timestamp(value: str) -> datetime:
    """Parse ISO timestamp into timezone-aware datetime."""
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return datetime.now(timezone.utc)


def _is_id_column(column_name: str) -> bool:
    """Return true when feature/column name is an excluded ID column."""
    return str(column_name) in ID_COLUMNS


@st.cache_data(show_spinner=False)
def load_feature_names() -> list[str]:
    """Load transformed feature names for feature-index mapping."""
    return get_feature_names(PROCESSED_DIR / "feature_names.json")


def _resolve_feature_name(feature_name: str, feature_names: list[str]) -> str:
    """Map ``feature_<index>`` labels back to transformed feature names."""
    match = re.fullmatch(r"feature_(\d+)", str(feature_name))
    if not match:
        return str(feature_name)
    index = int(match.group(1))
    if 0 <= index < len(feature_names):
        return str(feature_names[index])
    return str(feature_name)


@st.cache_data(show_spinner=False)
def load_drift_log(log_path: str) -> pd.DataFrame:
    """Load drift JSONL log as a DataFrame."""
    path = Path(log_path)
    if not path.exists():
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as log_file:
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
    if "timestamp" in frame.columns:
        frame["timestamp"] = frame["timestamp"].astype(str)
        frame["parsed_timestamp"] = frame["timestamp"].apply(_parse_timestamp)
    return frame


@st.cache_data(show_spinner=False)
def load_alerts(db_path: str) -> pd.DataFrame:
    """Load alerts from SQLite."""
    path = Path(db_path)
    if not path.exists():
        return pd.DataFrame()

    with sqlite3.connect(path) as connection:
        try:
            alerts_df = pd.read_sql_query(
                """
                SELECT timestamp, batch_id, alert_level, detector_name,
                       affected_features, drift_score, recommended_action, root_cause_narrative
                FROM alerts
                ORDER BY id DESC
                """,
                connection,
            )
        except Exception:
            alerts_df = pd.read_sql_query(
                """
                SELECT timestamp, batch_id, alert_level, detector_name,
                       affected_features, drift_score, recommended_action
                FROM alerts
                ORDER BY id DESC
                """,
                connection,
            )
            alerts_df["root_cause_narrative"] = ""

    if alerts_df.empty:
        return alerts_df

    feature_names = load_feature_names()
    alerts_df["affected_features"] = alerts_df["affected_features"].apply(
        lambda x: ", ".join(json.loads(x)) if isinstance(x, str) else ""
    )
    alerts_df["affected_features"] = alerts_df["affected_features"].apply(
        lambda value: ", ".join(
            resolved_feature
            for feature in str(value).split(",")
            for resolved_feature in [_resolve_feature_name(feature.strip(), feature_names)]
            if feature.strip() and not _is_id_column(resolved_feature)
        )
    )
    alerts_df["parsed_timestamp"] = alerts_df["timestamp"].astype(str).apply(_parse_timestamp)
    return alerts_df


@st.cache_data(show_spinner=False)
def load_baseline_metrics(metrics_path: str) -> dict[str, Any]:
    """Load baseline training metrics from JSON."""
    path = Path(metrics_path)
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as metrics_file:
            payload = json.load(metrics_file)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _encode_target_labels(target_series: pd.Series) -> pd.Series:
    """Encode readmission target labels for metric calculations."""
    mapping = {"<30": 1, ">30": 0, "NO": 0}
    return target_series.map(mapping).fillna(0).astype(int)


def _extract_batch_index(batch_id: str) -> int | None:
    """Parse batch index from ``batch_###`` identifiers."""
    suffix = str(batch_id).split("_")[-1]
    return int(suffix) if suffix.isdigit() else None


def _build_calibration_curve_for_batch(
    batch_df: pd.DataFrame, predictor: ModelPredictor
) -> tuple[pd.DataFrame, float] | None:
    """Compute 10-bin calibration curve and Brier score for one batch."""
    if "readmitted" not in batch_df.columns:
        return None

    y_true = _encode_target_labels(batch_df["readmitted"])
    if y_true.nunique() < 2:
        return None

    y_pred = predictor.predict_proba(batch_df)
    bins = np.linspace(0.0, 1.0, 11)
    rows: list[dict[str, Any]] = []
    for lower, upper in zip(bins[:-1], bins[1:]):
        if upper == 1.0:
            mask = (y_pred >= lower) & (y_pred <= upper)
        else:
            mask = (y_pred >= lower) & (y_pred < upper)
        if not np.any(mask):
            continue
        rows.append(
            {
                "mean_predicted_probability": float(np.mean(y_pred[mask])),
                "actual_positive_rate": float(np.mean(y_true.to_numpy()[mask])),
            }
        )
    if not rows:
        return None
    brier_score = float(brier_score_loss(y_true.to_numpy(), y_pred))
    return pd.DataFrame(rows), brier_score


def _build_auc_over_time(
    drift_df: pd.DataFrame,
    all_batches: list[pd.DataFrame],
    predictor: ModelPredictor,
) -> pd.DataFrame:
    """Build batch-level AUC history from drift log, with recompute fallback."""
    auc_rows: list[dict[str, Any]] = []
    if drift_df.empty:
        return pd.DataFrame(auc_rows)

    for _, row in drift_df.iterrows():
        batch_id = str(row.get("batch_id", ""))
        batch_index = _extract_batch_index(batch_id)
        if batch_index is None:
            continue

        auc_value = None
        concept_payload = row.get("concept_drift")
        if isinstance(concept_payload, dict):
            calibration_metrics = concept_payload.get("calibration_metrics", {})
            if isinstance(calibration_metrics, dict):
                candidate_auc = calibration_metrics.get("auc_roc")
                if isinstance(candidate_auc, (int, float)):
                    auc_value = float(candidate_auc)

        if auc_value is None and 1 <= batch_index <= len(all_batches):
            batch_df = all_batches[batch_index - 1]
            if "readmitted" in batch_df.columns:
                y_true = _encode_target_labels(batch_df["readmitted"])
                if y_true.nunique() > 1:
                    y_pred = predictor.predict_proba(batch_df)
                    auc_value = float(roc_auc_score(y_true.to_numpy(), y_pred))

        if auc_value is None:
            continue

        auc_rows.append({"batch_index": batch_index, "auc_roc": auc_value})

    auc_df = pd.DataFrame(auc_rows)
    if auc_df.empty:
        return auc_df
    return auc_df.sort_values("batch_index").drop_duplicates(subset=["batch_index"], keep="last")


def _extract_feature_metric_rows(drift_df: pd.DataFrame) -> pd.DataFrame:
    """Flatten per-feature statistical metrics for plotting."""
    feature_names = load_feature_names()
    records: list[dict[str, Any]] = []
    for _, row in drift_df.iterrows():
        if "statistical_drift" not in row or not isinstance(row["statistical_drift"], dict):
            continue

        features = row["statistical_drift"].get("features", {})
        if not isinstance(features, dict):
            continue

        for feature_name, payload in features.items():
            resolved_feature_name = _resolve_feature_name(str(feature_name), feature_names)
            if _is_id_column(resolved_feature_name):
                continue
            if not isinstance(payload, dict):
                continue
            psi_val = None
            ks_stat = None
            ks_p = None

            psi_payload = payload.get("psi")
            if isinstance(psi_payload, dict):
                psi_val = psi_payload.get("psi")
            rolling_psi_val = None
            rolling_window_batches = 5
            rolling_payload = payload.get("rolling_psi")
            if isinstance(rolling_payload, dict):
                rolling_psi_val = rolling_payload.get("psi")
                rolling_window_batches = int(rolling_payload.get("window_batches", 5))

            ks_payload = payload.get("ks_test")
            if isinstance(ks_payload, dict):
                ks_stat = ks_payload.get("statistic")
                ks_p = ks_payload.get("p_value")

            records.append(
                {
                    "batch_id": row.get("batch_id", ""),
                    "timestamp": row.get("parsed_timestamp"),
                    "feature": resolved_feature_name,
                    "psi": psi_val,
                    "rolling_psi": rolling_psi_val,
                    "rolling_window_batches": rolling_window_batches,
                    "ks_statistic": ks_stat,
                    "ks_p_value": ks_p,
                    "drift_detected": payload.get("drift_detected", False),
                }
            )
    return pd.DataFrame(records)


def _current_alert_level(alerts_df: pd.DataFrame) -> str:
    """Return most recent alert level."""
    if alerts_df.empty:
        return "NONE"
    return str(alerts_df.iloc[0]["alert_level"])


def _days_since_last_high(alerts_df: pd.DataFrame) -> int | None:
    """Return number of days since latest HIGH alert."""
    if alerts_df.empty:
        return None
    high_alerts = alerts_df[alerts_df["alert_level"] == "HIGH"]
    if high_alerts.empty:
        return None
    latest = high_alerts.iloc[0]["parsed_timestamp"]
    if not isinstance(latest, datetime):
        return None
    return max((datetime.now(timezone.utc) - latest).days, 0)


def _render_overview(
    drift_df: pd.DataFrame, feature_metrics_df: pd.DataFrame, alerts_df: pd.DataFrame
) -> pd.DataFrame:
    """Render Overview page."""
    st.subheader("Overview")
    total_batches = len(drift_df.index) if not drift_df.empty else 0
    drifted_batch_count = 0
    if not drift_df.empty and "statistical_drift" in drift_df.columns:
        for _, row in drift_df.iterrows():
            statistical_drift = row.get("statistical_drift")
            if not isinstance(statistical_drift, dict):
                continue

            feature_payloads: list[dict[str, Any]] = []
            nested_features = statistical_drift.get("features")
            if isinstance(nested_features, dict):
                feature_payloads.extend(
                    payload for payload in nested_features.values() if isinstance(payload, dict)
                )
            else:
                feature_payloads.extend(
                    payload
                    for payload in statistical_drift.values()
                    if isinstance(payload, dict)
                )

            # Count batches with any drift — never sum feature-level signals.
            if any(feature_payload.get("drift_flag") is True for feature_payload in feature_payloads):
                drifted_batch_count += 1

    pct_with_drift = min((drifted_batch_count / total_batches) * 100.0, 100.0) if total_batches else 0.0

    last_high_days = _days_since_last_high(alerts_df)
    last_high_label = str(last_high_days) if last_high_days is not None else "N/A"
    quality_warning_batches = 0
    if not drift_df.empty and "data_quality_warning" in drift_df.columns:
        quality_warning_batches = int(pd.Series(drift_df["data_quality_warning"]).fillna(False).astype(bool).sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Batches Processed", total_batches)
    c2.metric("% Batches with Any Drift", f"{pct_with_drift:.1f}%")
    c3.metric("Current Alert Level", _current_alert_level(alerts_df))
    c4.metric("Days Since Last HIGH Alert", last_high_label)
    c5.metric("Data quality warnings", quality_warning_batches)

    st.markdown("---")
    st.markdown("#### PSI Trend per Feature")
    if feature_metrics_df.empty or feature_metrics_df["psi"].dropna().empty:
        st.info("No PSI data available in `drift_log.jsonl` yet.")
        return pd.DataFrame()

    psi_plot_df = feature_metrics_df.dropna(subset=["psi"]).copy()
    fig = px.line(
        psi_plot_df,
        x="timestamp",
        y="psi",
        color="feature",
        title="PSI Scores per Feature Over Batches",
        markers=True,
    )
    fig.update_layout(xaxis_title="Batch Time", yaxis_title="PSI")
    st.plotly_chart(fig, use_container_width=True)
    return psi_plot_df


def _render_feature_drift(
    drift_df: pd.DataFrame, feature_metrics_df: pd.DataFrame, reference_df: pd.DataFrame, latest_batch_df: pd.DataFrame
) -> pd.DataFrame:
    """Render Feature Drift page."""
    st.subheader("Feature Drift")
    if feature_metrics_df.empty:
        st.info("No feature-level drift metrics available.")
        return pd.DataFrame()

    feature_options = sorted(
        feature
        for feature in feature_metrics_df["feature"].dropna().unique().tolist()
        if not _is_id_column(str(feature))
    )
    if not feature_options:
        st.info("No non-ID feature-level drift metrics available.")
        return pd.DataFrame()
    selected_feature = st.selectbox("Select Feature", options=feature_options)
    selected_feature_df = feature_metrics_df[feature_metrics_df["feature"] == selected_feature].copy()

    st.markdown("#### PSI Trend (Raw vs Rolling Mean)")
    psi_trend = selected_feature_df.dropna(subset=["timestamp"]).copy()
    has_raw = "psi" in psi_trend.columns and psi_trend["psi"].notna().any()
    has_rolling = "rolling_psi" in psi_trend.columns and psi_trend["rolling_psi"].notna().any()
    if not has_raw and not has_rolling:
        st.info("No PSI trend data available for this feature.")
    else:
        rolling_window_batches = int(
            psi_trend["rolling_window_batches"].dropna().iloc[-1]
            if "rolling_window_batches" in psi_trend.columns and psi_trend["rolling_window_batches"].notna().any()
            else 5
        )
        fig_psi = go.Figure()
        if has_raw:
            raw_df = psi_trend.dropna(subset=["psi"])
            fig_psi.add_trace(
                go.Scatter(
                    x=raw_df["timestamp"],
                    y=raw_df["psi"],
                    mode="lines+markers",
                    name="Raw PSI",
                    line=dict(color="#1f77b4", width=1.5),
                )
            )
        if has_rolling:
            rolling_df = psi_trend.dropna(subset=["rolling_psi"])
            fig_psi.add_trace(
                go.Scatter(
                    x=rolling_df["timestamp"],
                    y=rolling_df["rolling_psi"],
                    mode="lines+markers",
                    name=f"Rolling mean ({rolling_window_batches} batches)",
                    line=dict(color="#d62728", width=4),
                )
            )
        fig_psi.update_layout(
            title=f"{selected_feature}: PSI Drift Trend",
            xaxis_title="Batch Time",
            yaxis_title="PSI",
            legend_title="Series",
        )
        st.plotly_chart(fig_psi, use_container_width=True)

    st.markdown("#### Distribution Overlay (Reference vs Latest Batch)")
    if selected_feature not in reference_df.columns or selected_feature not in latest_batch_df.columns:
        st.warning("Selected feature is not present in reference/latest batch data.")
    else:
        ref_series = reference_df[selected_feature].dropna()
        cur_series = latest_batch_df[selected_feature].dropna()
        if pd.api.types.is_numeric_dtype(reference_df[selected_feature]):
            fig_hist = go.Figure()
            fig_hist.add_trace(
                go.Histogram(
                    x=ref_series,
                    name="Reference",
                    opacity=0.6,
                    histnorm="probability density",
                )
            )
            fig_hist.add_trace(
                go.Histogram(
                    x=cur_series,
                    name="Latest Batch",
                    opacity=0.6,
                    histnorm="probability density",
                )
            )
            fig_hist.update_layout(
                barmode="overlay",
                title=f"{selected_feature}: Reference vs Latest Batch",
                xaxis_title=selected_feature,
                yaxis_title="Density",
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            ref_counts = ref_series.astype(str).value_counts(normalize=True).head(15)
            cur_counts = cur_series.astype(str).value_counts(normalize=True).head(15)
            merged = (
                pd.DataFrame({"Reference": ref_counts, "Latest Batch": cur_counts})
                .fillna(0)
                .reset_index()
            )
            LOGGER.info("Feature drift merged columns before melt: %s", merged.columns.tolist())

            if merged is None or merged.empty:
                st.warning("No categorical distribution data available for this feature.")
                return selected_feature_df

            if "category" not in merged.columns:
                candidate_columns = ["feature", "Feature", "Category", "category_name", "index"]
                matched = next((col for col in candidate_columns if col in merged.columns), None)

                if matched is None:
                    # Fall back to first non-measure column if present.
                    non_measure = [col for col in merged.columns if col not in {"Reference", "Latest Batch"}]
                    if non_measure:
                        matched = non_measure[0]

                if matched is not None:
                    merged = merged.rename(columns={matched: "category"})
                else:
                    available_cols = merged.columns.tolist()
                    raise ValueError(
                        "Unable to identify category column for categorical drift plot. "
                        f"Available columns: {available_cols}"
                    )

            if "category" not in merged.columns:
                available_cols = merged.columns.tolist()
                raise ValueError(
                    "Expected 'category' column missing after normalization. "
                    f"Available columns: {available_cols}"
                )

            fig_cat = px.bar(
                merged.melt(id_vars="category", var_name="dataset", value_name="proportion"),
                x="category",
                y="proportion",
                color="dataset",
                barmode="group",
                title=f"{selected_feature}: Category Proportions",
            )
            st.plotly_chart(fig_cat, use_container_width=True)

    st.markdown("#### KS Statistic and p-value Trend")
    if selected_feature_df["ks_statistic"].dropna().empty:
        st.info("KS metrics are only available for numeric features.")
    else:
        trend_df = selected_feature_df.dropna(subset=["ks_statistic", "ks_p_value"]).copy()
        fig_ks = go.Figure()
        fig_ks.add_trace(
            go.Scatter(
                x=trend_df["timestamp"],
                y=trend_df["ks_statistic"],
                mode="lines+markers",
                name="KS Statistic",
                yaxis="y1",
            )
        )
        fig_ks.add_trace(
            go.Scatter(
                x=trend_df["timestamp"],
                y=trend_df["ks_p_value"],
                mode="lines+markers",
                name="KS p-value",
                yaxis="y2",
            )
        )
        fig_ks.update_layout(
            title=f"{selected_feature}: KS Trend",
            xaxis_title="Batch Time",
            yaxis=dict(title="KS Statistic"),
            yaxis2=dict(
                title="KS p-value",
                overlaying="y",
                side="right",
            ),
        )
        st.plotly_chart(fig_ks, use_container_width=True)
    return selected_feature_df


def _top10_rank_frame(features: list[str], label: str) -> pd.DataFrame:
    """Convert top-10 feature list into a rank-scored frame for bar charts."""
    feature_names = load_feature_names()
    resolved_features = [_resolve_feature_name(str(feature), feature_names) for feature in features]
    filtered_features = [feature for feature in resolved_features if not _is_id_column(str(feature))]
    if not filtered_features:
        return pd.DataFrame(columns=["feature", "score", "group"])
    rows = []
    total = len(filtered_features)
    for idx, feature in enumerate(filtered_features, start=1):
        rows.append({"feature": feature, "score": total - idx + 1, "group": label})
    return pd.DataFrame(rows)


def _render_prediction_drift(
    drift_df: pd.DataFrame,
    latest_batch_df: pd.DataFrame,
    all_batches: list[pd.DataFrame],
    predictor: ModelPredictor | None,
    baseline_metrics: dict[str, Any],
) -> pd.DataFrame:
    """Render Prediction Drift page."""
    st.subheader("Prediction Drift")
    if drift_df.empty or "concept_drift" not in drift_df.columns:
        st.info("No concept drift data available in the log.")
        return pd.DataFrame()

    trend_rows: list[dict[str, Any]] = []
    latest_concept: dict[str, Any] | None = None
    for _, row in drift_df.iterrows():
        concept = row.get("concept_drift")
        if not isinstance(concept, dict):
            continue
        cal = concept.get("calibration_drift", {})
        if isinstance(cal, dict):
            trend_rows.append(
                {
                    "batch_id": row.get("batch_id", ""),
                    "timestamp": row.get("parsed_timestamp"),
                    "mean_predicted_probability": cal.get("mean_predicted_probability"),
                    "actual_positive_rate": cal.get("actual_positive_rate"),
                    "calibration_gap": cal.get("calibration_gap"),
                }
            )
        latest_concept = concept

    trend_df = pd.DataFrame(trend_rows)
    st.markdown("#### Prediction Probability Drift Over Time")
    if trend_df.empty:
        st.info("Prediction probability trend is not yet available.")
    else:
        fig_prob = go.Figure()
        fig_prob.add_trace(
            go.Scatter(
                x=trend_df["timestamp"],
                y=trend_df["mean_predicted_probability"],
                mode="lines+markers",
                name="Mean Predicted Probability",
            )
        )
        if trend_df["actual_positive_rate"].notna().any():
            fig_prob.add_trace(
                go.Scatter(
                    x=trend_df["timestamp"],
                    y=trend_df["actual_positive_rate"],
                    mode="lines+markers",
                    name="Actual Positive Rate",
                )
            )
        fig_prob.update_layout(xaxis_title="Batch Time", yaxis_title="Value")
        st.plotly_chart(fig_prob, use_container_width=True)

    st.markdown("#### Calibration and AUC Monitoring")
    calibration_col, auc_col = st.columns(2)

    with calibration_col:
        st.markdown("##### Model calibration - current batch")
        if predictor is None:
            st.info("Model artifact unavailable, cannot compute current-batch calibration.")
        else:
            calibration_bundle = _build_calibration_curve_for_batch(latest_batch_df, predictor)
            if calibration_bundle is None:
                st.info("Current batch lacks sufficient labeled outcomes for calibration plotting.")
            else:
                calibration_df, brier_score = calibration_bundle
                fig_cal = go.Figure()
                fig_cal.add_trace(
                    go.Scatter(
                        x=calibration_df["mean_predicted_probability"],
                        y=calibration_df["actual_positive_rate"],
                        mode="lines+markers",
                        name="Current batch",
                        marker=dict(size=8, color="#1f77b4"),
                        line=dict(width=2, color="#1f77b4"),
                    )
                )
                fig_cal.add_trace(
                    go.Scatter(
                        x=[0.0, 1.0],
                        y=[0.0, 1.0],
                        mode="lines",
                        name="Perfect calibration",
                        line=dict(dash="dash", color="gray", width=1.5),
                    )
                )
                fig_cal.update_layout(
                    title=f"Model calibration - current batch<br><sup>Brier score: {brier_score:.4f}</sup>",
                    xaxis_title="Mean predicted probability",
                    yaxis_title="Actual positive rate",
                    xaxis=dict(range=[0, 1]),
                    yaxis=dict(range=[0, 1]),
                    legend_title="Series",
                )
                st.plotly_chart(fig_cal, use_container_width=True)

    with auc_col:
        st.markdown("##### AUC-ROC over batches")
        if predictor is None:
            st.info("Model artifact unavailable, cannot compute AUC over time.")
        else:
            auc_df = _build_auc_over_time(drift_df, all_batches, predictor)
            if auc_df.empty:
                st.info("No AUC values available yet.")
            else:
                baseline_auc = None
                auc_payload = baseline_metrics.get("auc_roc", {}) if isinstance(baseline_metrics, dict) else {}
                if isinstance(auc_payload, dict):
                    candidate = auc_payload.get("mean")
                    if isinstance(candidate, (int, float)):
                        baseline_auc = float(candidate)

                degraded_mask = (
                    (auc_df["auc_roc"] < (baseline_auc - 0.05)) if baseline_auc is not None else False
                )
                fig_auc = go.Figure()
                fig_auc.add_trace(
                    go.Scatter(
                        x=auc_df.loc[~degraded_mask, "batch_index"] if baseline_auc is not None else auc_df["batch_index"],
                        y=auc_df.loc[~degraded_mask, "auc_roc"] if baseline_auc is not None else auc_df["auc_roc"],
                        mode="lines+markers",
                        name="AUC-ROC",
                        line=dict(color="#1f77b4", width=2),
                    )
                )
                if baseline_auc is not None and np.any(degraded_mask):
                    fig_auc.add_trace(
                        go.Scatter(
                            x=auc_df.loc[degraded_mask, "batch_index"],
                            y=auc_df.loc[degraded_mask, "auc_roc"],
                            mode="lines+markers",
                            name="AUC-ROC (< baseline - 0.05)",
                            line=dict(color="red", width=2.5),
                        )
                    )
                    fig_auc.add_hline(
                        y=baseline_auc,
                        line_dash="dash",
                        line_color="gray",
                        annotation_text=f"Baseline AUC: {baseline_auc:.3f}",
                        annotation_position="top left",
                    )
                elif baseline_auc is not None:
                    fig_auc.add_hline(
                        y=baseline_auc,
                        line_dash="dash",
                        line_color="gray",
                        annotation_text=f"Baseline AUC: {baseline_auc:.3f}",
                        annotation_position="top left",
                    )
                fig_auc.update_layout(
                    xaxis_title="Batch number",
                    yaxis_title="AUC-ROC",
                    yaxis=dict(range=[0.0, 1.0]),
                )
                st.plotly_chart(fig_auc, use_container_width=True)

    st.markdown("#### SHAP Top-10 Feature Importance Comparison")
    if latest_concept is None:
        st.info("No feature-importance shift data found.")
        return trend_df if not trend_df.empty else pd.DataFrame()
    feat_shift = latest_concept.get("feature_importance_shift", {})
    reference_top = feat_shift.get("reference_top_10_features", [])
    current_top = feat_shift.get("current_top_10_features", [])

    comparison = pd.concat(
        [
            _top10_rank_frame(reference_top, "Reference"),
            _top10_rank_frame(current_top, "Current"),
        ],
        ignore_index=True,
    )
    if comparison.empty:
        st.info("Top feature rankings are unavailable.")
        return

    fig_bar = px.bar(
        comparison,
        x="score",
        y="feature",
        color="group",
        orientation="h",
        barmode="group",
        title="Top-10 Feature Importance (Rank-Based SHAP Comparison)",
    )
    fig_bar.update_layout(xaxis_title="Relative Rank Score (10=most important)", yaxis_title="Feature")
    st.plotly_chart(fig_bar, use_container_width=True)
    return trend_df


def _render_alerts_log(alerts_df: pd.DataFrame) -> pd.DataFrame:
    """Render Alerts Log page."""
    st.subheader("Alerts Log")
    if alerts_df.empty:
        st.info("No alerts found in `alerts.db`.")
        return pd.DataFrame()

    level_filter = st.multiselect(
        "Filter by alert level",
        options=["LOW", "MEDIUM", "HIGH"],
        default=["LOW", "MEDIUM", "HIGH"],
    )
    filtered = alerts_df[alerts_df["alert_level"].isin(level_filter)].copy()

    def _badge_style(value: str) -> str:
        if value == "HIGH":
            return "background-color: #ffdddd; color: #b30000; font-weight: 700;"
        if value == "MEDIUM":
            return "background-color: #fff4d6; color: #9a6700; font-weight: 700;"
        if value == "LOW":
            return "background-color: #e8f5e9; color: #1b5e20; font-weight: 700;"
        return ""

    styled = filtered[
        [
            "timestamp",
            "batch_id",
            "alert_level",
            "detector_name",
            "affected_features",
            "drift_score",
            "recommended_action",
            "root_cause_narrative",
        ]
    ].style.map(_badge_style, subset=["alert_level"])
    st.dataframe(styled, use_container_width=True, hide_index=True)
    return filtered


@st.cache_resource(show_spinner=False)
def _get_replay_components() -> tuple[DataLoader, ModelPredictor, StatisticalDriftDetector, ConceptDriftMonitor]:
    """Initialize reusable components for batch replay."""
    loader = DataLoader()
    predictor = ModelPredictor()
    stat_detector = StatisticalDriftDetector()
    concept_monitor = ConceptDriftMonitor()
    return loader, predictor, stat_detector, concept_monitor


def _rerun_batch_report(batch_number: int) -> dict[str, Any]:
    """Recompute drift report for a selected historical batch."""
    loader, predictor, stat_detector, concept_monitor = _get_replay_components()
    reference_df, _ = loader.prepare_windows()
    batches = list(loader.stream_batch(batch_size=500))
    if batch_number < 1 or batch_number > len(batches):
        raise ValueError(f"Batch number {batch_number} is out of range (1-{len(batches)}).")

    batch_df = batches[batch_number - 1]
    predictions = predictor.predict_proba(batch_df)
    statistical = stat_detector.run_full_report(reference_df, batch_df)
    concept = concept_monitor.summarize_drift(batch_df, predictions)

    adwin = ADWINDetector()
    if "readmitted" in batch_df.columns:
        actuals = batch_df["readmitted"].map({"<30": 1, ">30": 0, "NO": 0}).fillna(0).astype(int).to_numpy()
        pred_labels = (predictions >= 0.5).astype(int)
        errors = np.abs(actuals - pred_labels).astype(float)
    else:
        errors = np.abs(predictions - 0.5) * 2.0

    for error_value in errors:
        adwin.update(error_value=float(error_value), batch_index=batch_number, metric_name="prediction_error")

    stream = {
        "drift_detected": adwin.drift_detected,
        "detectors": {"ADWIN": {"drift_detected": adwin.drift_detected, "events": adwin.get_drift_history()}},
    }
    return {
        "batch_id": f"batch_{batch_number}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "statistical_drift": statistical,
        "stream_drift": stream,
        "concept_drift": concept,
    }


def _render_batch_replay(drift_df: pd.DataFrame, baseline_metrics: dict[str, Any]) -> pd.DataFrame:
    """Render Batch Replay page."""
    st.subheader("Batch Replay")
    if drift_df.empty or "batch_id" not in drift_df.columns:
        st.info("No batch history found in `drift_log.jsonl`.")
        return pd.DataFrame()

    available_batches = sorted(
        {
            int(str(batch_id).split("_")[-1])
            for batch_id in drift_df["batch_id"].dropna().tolist()
            if str(batch_id).startswith("batch_") and str(batch_id).split("_")[-1].isdigit()
        }
    )
    if not available_batches:
        st.info("No valid batch identifiers found.")
        return pd.DataFrame()

    selected_batch = st.slider(
        "Select batch number",
        min_value=min(available_batches),
        max_value=max(available_batches),
        value=max(available_batches),
    )
    selected_batch_df = drift_df[drift_df["batch_id"] == f"batch_{selected_batch}"].copy()
    if selected_batch_df.empty:
        st.info("Selected batch was not found in drift log.")
        return pd.DataFrame()

    batch_record = selected_batch_df.iloc[-1].to_dict()
    if "parsed_timestamp" in batch_record:
        batch_record["timestamp"] = batch_record.get("timestamp", str(batch_record["parsed_timestamp"]))

    summary_text = generate_batch_summary(batch_record, baseline_metrics)
    st.info(summary_text)

    statistical = batch_record.get("statistical_drift", {})
    features = statistical.get("features", {}) if isinstance(statistical, dict) else {}
    if not isinstance(features, dict) or not features:
        st.warning("No feature-level statistical payload found for this batch.")
        return pd.DataFrame()

    feature_names = load_feature_names()
    comparison_rows: list[dict[str, Any]] = []
    for feature_name, payload in features.items():
        if not isinstance(payload, dict):
            continue
        resolved_feature_name = _resolve_feature_name(str(feature_name), feature_names)
        psi_payload = payload.get("psi", {})
        batch_psi = float(psi_payload.get("psi", 0.0)) if isinstance(psi_payload, dict) else 0.0
        reference_psi = 0.0
        change = batch_psi - reference_psi
        if batch_psi < 0.1:
            status = "Stable"
        elif batch_psi <= 0.2:
            status = "Moderate"
        else:
            status = "Drifted"
        comparison_rows.append(
            {
                "Feature": resolved_feature_name,
                "Reference PSI": reference_psi,
                f"Batch {selected_batch} PSI": batch_psi,
                "Change": change,
                "Status": status,
            }
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values(by=f"Batch {selected_batch} PSI", ascending=False)
    if comparison_df.empty:
        st.warning("No comparable PSI metrics found for selected batch.")
        return pd.DataFrame()

    def _status_badge(value: str) -> str:
        if value == "Drifted":
            return "background-color: #ffdddd; color: #b30000; font-weight: 700;"
        if value == "Moderate":
            return "background-color: #fff4d6; color: #9a6700; font-weight: 700;"
        return "background-color: #e8f5e9; color: #1b5e20; font-weight: 700;"

    st.markdown("#### Reference vs Selected Batch Comparison")
    st.dataframe(
        comparison_df.style.map(_status_badge, subset=["Status"]).format(
            {
                "Reference PSI": "{:.4f}",
                f"Batch {selected_batch} PSI": "{:.4f}",
                "Change": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Top 3 Most Drifted Features")
    top3_df = comparison_df.head(3).copy()
    if top3_df.empty:
        st.info("No drift features available for charting.")
    else:
        bar_frame = top3_df.melt(
            id_vars=["Feature"],
            value_vars=["Reference PSI", f"Batch {selected_batch} PSI"],
            var_name="Dataset",
            value_name="PSI",
        )
        fig_top3 = px.bar(
            bar_frame,
            x="PSI",
            y="Feature",
            color="Dataset",
            orientation="h",
            barmode="group",
            title=f"Top drifted features: reference vs batch {selected_batch}",
        )
        st.plotly_chart(fig_top3, use_container_width=True)

    if st.button("Re-run Drift Computation", type="primary"):
        with st.spinner("Recomputing drift report..."):
            try:
                replay_report = _rerun_batch_report(selected_batch)
                st.success(f"Recomputed report for batch_{selected_batch}")
                st.json(replay_report)
            except Exception as exc:
                st.error(f"Replay failed: {exc}")
    return comparison_df


def _render_export_button(page_name: str, export_df: pd.DataFrame) -> None:
    """Render sidebar CSV export button for the active view."""
    st.sidebar.markdown("---")
    st.sidebar.markdown("#### Export Current View")
    if export_df.empty:
        st.sidebar.caption("No tabular data available to export for this view.")
        return

    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    filename = f"{page_name.lower().replace(' ', '_')}_drift_report.csv"
    st.sidebar.download_button(
        label="Download CSV",
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        use_container_width=True,
    )


def main() -> None:
    """Render Clinical Drift Monitor dashboard."""
    st.set_page_config(page_title="Clinical Drift Monitor", layout="wide")
    st.title("Clinical Drift Monitor")

    drift_df = load_drift_log(str(DRIFT_LOG_PATH))
    alerts_df = load_alerts(str(ALERTS_DB_PATH))
    baseline_metrics = load_baseline_metrics(str(BASELINE_METRICS_PATH))
    feature_metrics_df = _extract_feature_metric_rows(drift_df) if not drift_df.empty else pd.DataFrame()

    loader = DataLoader()
    reference_df, _ = loader.prepare_windows()
    all_batches = list(loader.stream_batch(batch_size=500))
    latest_batch_df = all_batches[-1] if all_batches else pd.DataFrame()
    try:
        predictor: ModelPredictor | None = ModelPredictor()
    except Exception:
        predictor = None

    page = st.sidebar.radio(
        "Navigation",
        options=["Overview", "Feature Drift", "Prediction Drift", "Alerts Log", "Batch Replay"],
    )
    export_df = pd.DataFrame()

    if page == "Overview":
        export_df = _render_overview(drift_df, feature_metrics_df, alerts_df)
    elif page == "Feature Drift":
        export_df = _render_feature_drift(drift_df, feature_metrics_df, reference_df, latest_batch_df)
    elif page == "Prediction Drift":
        export_df = _render_prediction_drift(
            drift_df=drift_df,
            latest_batch_df=latest_batch_df,
            all_batches=all_batches,
            predictor=predictor,
            baseline_metrics=baseline_metrics,
        )
    elif page == "Alerts Log":
        export_df = _render_alerts_log(alerts_df)
    elif page == "Batch Replay":
        export_df = _render_batch_replay(drift_df, baseline_metrics)

    _render_export_button(page_name=page, export_df=export_df)


if __name__ == "__main__":
    main()
