"""Train and evaluate an XGBoost readmission model on reference data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier


def encode_readmitted_target(target: pd.Series) -> pd.Series:
    """Encode readmission labels as binary.

    Mapping:
    - ``<30`` -> 1
    - ``>30`` -> 0
    - ``NO`` -> 0
    """
    mapping = {"<30": 1, ">30": 0, "NO": 0}
    return target.map(mapping).fillna(0).astype(int)


def compute_scale_pos_weight(labels: pd.Series) -> float:
    """Compute XGBoost ``scale_pos_weight`` from class counts."""
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives == 0:
        return 1.0
    return negatives / positives


def get_processed_paths() -> dict[str, Path]:
    """Return canonical processed artifact paths."""
    project_root = Path(__file__).resolve().parents[2]
    processed_dir = project_root / "data" / "processed"
    return {
        "processed_dir": processed_dir,
        "reference_path": processed_dir / "reference.parquet",
        "preprocessor_path": processed_dir / "preprocessor.joblib",
        "model_path": processed_dir / "model.joblib",
        "baseline_metrics_path": processed_dir / "baseline_metrics.json",
    }


def load_preprocessed_reference_data(reference_path: Path, preprocessor_path: Path) -> tuple[Any, pd.Series]:
    """Load and preprocess reference data using the saved preprocessor pipeline."""
    if not reference_path.exists():
        raise FileNotFoundError(f"Reference data not found at: {reference_path}")
    if not preprocessor_path.exists():
        raise FileNotFoundError(
            f"Preprocessor not found at: {preprocessor_path}. "
            "Run preprocessing to create data/processed/preprocessor.joblib first."
        )

    reference_df = pd.read_parquet(reference_path).replace("?", np.nan)
    if "readmitted" not in reference_df.columns:
        raise KeyError("Target column 'readmitted' is missing from reference data.")

    y = encode_readmitted_target(reference_df["readmitted"])
    X_features = reference_df.drop(columns=["readmitted"])

    preprocessor = joblib.load(preprocessor_path)
    X_preprocessed = preprocessor.transform(X_features)
    return X_preprocessed, y


def train_and_evaluate() -> None:
    """Train with stratified 5-fold CV, then fit and persist final model/artifacts."""
    paths = get_processed_paths()
    paths["processed_dir"].mkdir(parents=True, exist_ok=True)

    X, y = load_preprocessed_reference_data(paths["reference_path"], paths["preprocessor_path"])
    X_train_base, X_calibration, y_train_base, y_calibration = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=42,
        stratify=y,
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics: dict[str, list[float]] = {"auc_roc": [], "precision": [], "recall": [], "f1": []}

    for fold_index, (train_idx, val_idx) in enumerate(skf.split(X_train_base, y_train_base), start=1):
        X_train, X_val = X_train_base[train_idx], X_train_base[val_idx]
        y_train, y_val = y_train_base.iloc[train_idx], y_train_base.iloc[val_idx]

        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=-1,
            scale_pos_weight=compute_scale_pos_weight(y_train),
        )
        model.fit(X_train, y_train)

        y_proba = model.predict_proba(X_val)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        fold_auc = roc_auc_score(y_val, y_proba)
        fold_precision = precision_score(y_val, y_pred, zero_division=0)
        fold_recall = recall_score(y_val, y_pred, zero_division=0)
        fold_f1 = f1_score(y_val, y_pred, zero_division=0)

        fold_metrics["auc_roc"].append(float(fold_auc))
        fold_metrics["precision"].append(float(fold_precision))
        fold_metrics["recall"].append(float(fold_recall))
        fold_metrics["f1"].append(float(fold_f1))

        print(
            f"Fold {fold_index} | "
            f"AUC-ROC: {fold_auc:.4f} | "
            f"Precision: {fold_precision:.4f} | "
            f"Recall: {fold_recall:.4f} | "
            f"F1: {fold_f1:.4f}"
        )

    xgb_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=-1,
        scale_pos_weight=compute_scale_pos_weight(y_train_base),
    )
    xgb_model.fit(X_train_base, y_train_base)
    try:
        calibrated_model = CalibratedClassifierCV(base_estimator=xgb_model, method="isotonic", cv="prefit")
    except TypeError:
        calibrated_model = CalibratedClassifierCV(estimator=xgb_model, method="isotonic", cv="prefit")
    # Isotonic calibration corrects the severe probability overestimation typical in XGBoost on imbalanced clinical data.
    calibrated_model.fit(X_calibration, y_calibration)
    joblib.dump(calibrated_model, paths["model_path"])

    calibration_probabilities = calibrated_model.predict_proba(X_calibration)[:, 1]
    mean_predicted_proba = float(np.mean(calibration_probabilities))
    actual_positive_rate = float(np.mean(y_calibration))
    print(
        "Calibration check | "
        f"mean_predicted_probability: {mean_predicted_proba:.4f} | "
        f"actual_positive_rate: {actual_positive_rate:.4f}"
    )

    baseline_metrics = {
        metric_name: {
            "mean": float(np.mean(metric_values)),
            "std": float(np.std(metric_values, ddof=1)) if len(metric_values) > 1 else 0.0,
        }
        for metric_name, metric_values in fold_metrics.items()
    }
    baseline_metrics["mean_predicted_proba"] = mean_predicted_proba
    baseline_metrics["actual_positive_rate"] = actual_positive_rate
    with paths["baseline_metrics_path"].open("w", encoding="utf-8") as metrics_file:
        json.dump(baseline_metrics, metrics_file, indent=2)

    print(f"Saved final model to: {paths['model_path']}")
    print(f"Saved baseline metrics to: {paths['baseline_metrics_path']}")


if __name__ == "__main__":
    train_and_evaluate()
