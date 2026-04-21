"""Data loading and temporal window management utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd


class DataLoader:
    """Load, split, and stream the Diabetes 130-US hospitals dataset.

    This loader expects the CSV dataset to live in ``data/raw`` and uses
    ``encounter_id`` ordering to create:
    - a 70% historical reference window (baseline), and
    - a 30% production window (simulated live stream).
    """

    def __init__(
        self,
        raw_data_dir: str | Path | None = None,
        processed_data_dir: str | Path | None = None,
        dataset_filename: str = "diabetic_data.csv",
    ) -> None:
        """Initialize filesystem locations and internal data windows.

        Args:
            raw_data_dir: Optional override for the raw data directory.
            processed_data_dir: Optional override for processed outputs.
            dataset_filename: CSV filename in the raw data directory.
        """
        project_root = Path(__file__).resolve().parents[2]
        self.raw_data_dir = Path(raw_data_dir) if raw_data_dir else project_root / "data" / "raw"
        self.processed_data_dir = (
            Path(processed_data_dir) if processed_data_dir else project_root / "data" / "processed"
        )
        self.dataset_filename = dataset_filename

        self.reference_window: pd.DataFrame | None = None
        self.production_window: pd.DataFrame | None = None

    @property
    def dataset_path(self) -> Path:
        """Return the CSV path for the Diabetes 130-US hospitals dataset."""
        return self.raw_data_dir / self.dataset_filename

    def load_data(self) -> pd.DataFrame:
        """Load the raw CSV dataset and normalize missing-value markers.

        Returns:
            DataFrame with ``?`` markers replaced by ``NaN``.

        Raises:
            FileNotFoundError: If the dataset file does not exist.
        """
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found at: {self.dataset_path}")

        data = pd.read_csv(self.dataset_path)
        data = data.replace("?", np.nan)
        return data

    def split_reference_and_production(
        self, data: pd.DataFrame, reference_ratio: float = 0.70
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split records into reference and production windows by encounter order.

        The dataset is sorted by ``encounter_id`` to simulate time progression.

        Args:
            data: Full dataset to split.
            reference_ratio: Fraction assigned to the historical baseline.

        Returns:
            A tuple of ``(reference_window, production_window)``.

        Raises:
            KeyError: If ``encounter_id`` is not present in the dataset.
            ValueError: If ``reference_ratio`` is outside (0, 1).
        """
        if "encounter_id" not in data.columns:
            raise KeyError("Required column 'encounter_id' was not found in the dataset.")
        if not 0 < reference_ratio < 1:
            raise ValueError("reference_ratio must be between 0 and 1.")

        ordered = data.sort_values(by="encounter_id", kind="mergesort").reset_index(drop=True)
        split_idx = int(len(ordered) * reference_ratio)

        reference_window = ordered.iloc[:split_idx].reset_index(drop=True)
        production_window = ordered.iloc[split_idx:].reset_index(drop=True)
        return reference_window, production_window

    def save_reference_window(self, reference_window: pd.DataFrame) -> Path:
        """Persist the reference window to ``data/processed/reference.parquet``.

        Args:
            reference_window: The historical baseline DataFrame.

        Returns:
            Path to the saved parquet file.
        """
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.processed_data_dir / "reference.parquet"
        reference_window.to_parquet(output_path, index=False)
        return output_path

    def prepare_windows(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Load data, split windows, and save the reference baseline.

        Returns:
            A tuple of ``(reference_window, production_window)``.
        """
        data = self.load_data()
        self.reference_window, self.production_window = self.split_reference_and_production(data)
        self.save_reference_window(self.reference_window)
        return self.reference_window, self.production_window

    def stream_batch(self, batch_size: int = 500) -> Iterator[pd.DataFrame]:
        """Yield production records in fixed-size batches for stream simulation.

        Args:
            batch_size: Number of rows per yielded batch.

        Yields:
            Consecutive DataFrame batches from the production window.

        Raises:
            ValueError: If ``batch_size`` is less than 1.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        if self.production_window is None:
            self.prepare_windows()

        if self.production_window is None:
            return

        total_rows = len(self.production_window)
        for start in range(0, total_rows, batch_size):
            end = start + batch_size
            yield self.production_window.iloc[start:end].reset_index(drop=True)
