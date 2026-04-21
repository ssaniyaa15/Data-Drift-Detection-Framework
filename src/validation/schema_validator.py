"""Schema and data-quality validation for incoming monitoring batches."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd


LOGGER = logging.getLogger(__name__)


class SchemaValidator:
    """Validate incoming batches against expected schema and value constraints."""

    EXPECTED_SCHEMA: dict[str, dict[str, Any]] = {
        "time_in_hospital": {"dtype": "numeric", "min": 1, "max": 14},
        "num_lab_procedures": {"dtype": "numeric", "min": 0, "max": 200},
        "num_procedures": {"dtype": "numeric", "min": 0, "max": 20},
        "num_medications": {"dtype": "numeric", "min": 0, "max": 120},
        "number_outpatient": {"dtype": "numeric", "min": 0, "max": 50},
        "number_emergency": {"dtype": "numeric", "min": 0, "max": 50},
        "number_inpatient": {"dtype": "numeric", "min": 0, "max": 50},
        "num_diagnoses": {"dtype": "numeric", "min": 1, "max": 20},
        "age": {
            "dtype": "categorical",
            "categories": [
                "[0-10)",
                "[10-20)",
                "[20-30)",
                "[30-40)",
                "[40-50)",
                "[50-60)",
                "[60-70)",
                "[70-80)",
                "[80-90)",
                "[90-100)",
            ],
        },
        "gender": {"dtype": "categorical", "categories": ["Male", "Female", "Unknown/Invalid"]},
        "race": {
            "dtype": "categorical",
            "categories": ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "?"],
        },
        "max_glu_serum": {"dtype": "categorical", "categories": ["None", "Norm", ">200", ">300"]},
        "A1Cresult": {"dtype": "categorical", "categories": ["None", "Norm", ">7", ">8"]},
        "insulin": {
            "dtype": "categorical",
            "categories": ["No", "Steady", "Up", "Down"],
        },
        "metformin": {
            "dtype": "categorical",
            "categories": ["No", "Steady", "Up", "Down"],
        },
    }

    def __init__(self, missing_threshold: float = 0.50) -> None:
        self.missing_threshold = float(missing_threshold)

    def validate(self, batch_df: pd.DataFrame) -> dict[str, Any]:
        """Return schema/data-quality validation report for one batch."""
        warnings: list[str] = []
        critical_count = 0

        missing_columns = [col for col in self.EXPECTED_SCHEMA if col not in batch_df.columns]
        if missing_columns:
            message = f"Missing expected columns: {', '.join(sorted(missing_columns))}"
            warnings.append(message)
            critical_count += 1
            LOGGER.warning(message)

        for column in batch_df.columns:
            missing_ratio = float(batch_df[column].isna().mean()) if len(batch_df) > 0 else 0.0
            if missing_ratio > self.missing_threshold:
                message = (
                    f"Column '{column}' has {missing_ratio * 100:.1f}% missing values "
                    f"(threshold {self.missing_threshold * 100:.1f}%)."
                )
                warnings.append(message)
                critical_count += 1
                LOGGER.warning(message)

        for column in [c for c in self.EXPECTED_SCHEMA if c in batch_df.columns]:
            spec = self.EXPECTED_SCHEMA[column]
            col_series = batch_df[column]

            if spec.get("dtype") == "numeric":
                numeric_series = pd.to_numeric(col_series, errors="coerce")
                min_val = float(spec.get("min")) if spec.get("min") is not None else None
                max_val = float(spec.get("max")) if spec.get("max") is not None else None
                out_of_range_mask = pd.Series(False, index=numeric_series.index)
                if min_val is not None:
                    out_of_range_mask = out_of_range_mask | (numeric_series < min_val)
                if max_val is not None:
                    out_of_range_mask = out_of_range_mask | (numeric_series > max_val)
                out_of_range_mask = out_of_range_mask.fillna(False)
                out_of_range_pct = float(out_of_range_mask.mean()) * 100 if len(numeric_series) > 0 else 0.0
                if out_of_range_pct > 0:
                    message = (
                        f"Column '{column}' has {out_of_range_pct:.1f}% out-of-range values "
                        f"(expected {min_val} to {max_val})."
                    )
                    warnings.append(message)
                    critical_count += 1
                    LOGGER.warning(message)

            if spec.get("dtype") == "categorical":
                allowed = set(str(v) for v in spec.get("categories", []))
                unknown_values = sorted(
                    {
                        str(value)
                        for value in col_series.dropna().astype(str).unique().tolist()
                        if str(value) not in allowed
                    }
                )
                if unknown_values:
                    unknown_preview = ", ".join(unknown_values[:5])
                    message = f"Column '{column}' contains unknown categories: {unknown_preview}"
                    warnings.append(message)
                    critical_count += 1
                    LOGGER.warning(message)

        return {
            "passed": critical_count == 0,
            "warnings": warnings,
            "critical_warning_count": critical_count,
        }
