"""Unit tests for alert severity classification."""

from __future__ import annotations

from src.alerts.alert_engine import AlertEngine


def _make_stat_report(feature_psi: dict[str, float]) -> dict:
    """Build a minimal statistical report payload from feature PSI values."""
    features = {}
    for feature_name, psi_value in feature_psi.items():
        features[feature_name] = {
            "psi": {"psi": psi_value},
            "drift_detected": psi_value >= 0.1,
        }
    return {"features": features}


def test_alert_engine_classifies_low_alert(tmp_path) -> None:
    """LOW is emitted for 1-3 mildly shifted features."""
    engine = AlertEngine(db_path=tmp_path / "alerts.db")
    statistical_report = _make_stat_report({"f1": 0.12, "f2": 0.15})

    alert = engine.process_reports(batch_id="batch_1", statistical_report=statistical_report)

    assert alert is not None
    assert alert.alert_level == "LOW"
    assert "Early drift signal" in alert.recommended_action


def test_alert_engine_classifies_medium_alert(tmp_path) -> None:
    """MEDIUM is emitted when stream detector is triggered."""
    engine = AlertEngine(db_path=tmp_path / "alerts.db")
    stream_report = {"drift_detected": True, "detectors": {"ADWIN": {"drift_detected": True}}}

    alert = engine.process_reports(batch_id="batch_2", statistical_report=_make_stat_report({}), stream_report=stream_report)

    assert alert is not None
    assert alert.alert_level == "MEDIUM"
    assert "Increase monitoring frequency" in alert.recommended_action


def test_alert_engine_classifies_high_alert(tmp_path) -> None:
    """HIGH is emitted when more than five features exceed PSI > 0.2."""
    engine = AlertEngine(db_path=tmp_path / "alerts.db")
    statistical_report = _make_stat_report(
        {
            "f1": 0.25,
            "f2": 0.28,
            "f3": 0.35,
            "f4": 0.31,
            "f5": 0.26,
            "f6": 0.29,
        }
    )

    alert = engine.process_reports(batch_id="batch_3", statistical_report=statistical_report)

    assert alert is not None
    assert alert.alert_level == "HIGH"
    assert "Model retraining recommended" in alert.recommended_action
