"""Unit tests for statistical drift detector metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.detectors.statistical import StatisticalDriftDetector


def test_psi_detects_significant_shift_above_threshold() -> None:
    """PSI should exceed 0.2 under a strong (roughly 40%) distribution shift."""
    rng = np.random.default_rng(seed=42)
    reference = rng.normal(0.0, 1.0, 10000)
    # 60% from baseline-like distribution, 40% from shifted distribution.
    current = np.concatenate(
        [
            rng.normal(0.0, 1.0, 6000),
            rng.normal(3.0, 1.0, 4000),
        ]
    )
    rng.shuffle(current)

    psi_result = StatisticalDriftDetector.compute_psi(pd.Series(reference), pd.Series(current), bins=10)
    assert float(psi_result["psi"]) > 0.2


def test_ks_returns_small_p_for_clearly_different_distributions() -> None:
    """KS p-value should be below 0.05 for clearly separated distributions."""
    rng = np.random.default_rng(seed=7)
    reference = rng.normal(0.0, 1.0, 5000)
    current = rng.normal(2.5, 1.0, 5000)

    ks_result = StatisticalDriftDetector.compute_ks_test(pd.Series(reference), pd.Series(current))
    assert float(ks_result["p_value"]) < 0.05


def test_psi_stays_low_for_identical_distributions() -> None:
    """PSI should remain below 0.1 when distributions are identical."""
    rng = np.random.default_rng(seed=101)
    reference = rng.normal(0.0, 1.0, 8000)
    current = reference.copy()

    psi_result = StatisticalDriftDetector.compute_psi(pd.Series(reference), pd.Series(current), bins=10)
    assert float(psi_result["psi"]) < 0.1
