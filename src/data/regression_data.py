"""Loading and target preparation for the H2 ADR regression task."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGET_COLUMN = "ADR"


def resolve_default_dataset(project_root: Path) -> Path:
    """Find the notebook's cleaned H2 file, with sensible local fallbacks."""
    candidates = (
        project_root / "data" / "H2_cleaned_no_duplicates.csv",
        project_root / "data" / "H2_cleaned.csv",
        project_root / "data" / "H2.csv",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Could not find the H2 regression dataset. Checked these paths:\n" + searched
    )


def load_regression_dataset(
    csv_path: str | Path,
    *,
    zero_drop_fraction: float = 0.9,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load the cleaned H2 data and apply the notebook's ADR-zero sampling.

    The notebook's executed code samples 90% of rows with ADR == 0 for removal
    (rather than removing every zero-ADR row). Set ``zero_drop_fraction=1.0``
    to remove all zero-ADR rows, matching the notebook's written cleaning note.
    """
    if not 0.0 <= zero_drop_fraction <= 1.0:
        raise ValueError("zero_drop_fraction must be between 0.0 and 1.0")

    path = Path(csv_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    frame = pd.read_csv(path)
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Dataset must contain the target column '{TARGET_COLUMN}'")

    # The target itself must be present to supervise regression. Missing-target
    # rows cannot be used and are removed; predictor missing values are imputed
    # inside each fold by the model pipelines.
    frame[TARGET_COLUMN] = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    frame = frame.loc[frame[TARGET_COLUMN].notna()].copy()

    if zero_drop_fraction:
        zero_indices = frame.index[frame[TARGET_COLUMN].eq(0)]
        if len(zero_indices):
            sampled_indices = frame.loc[zero_indices].sample(
                frac=zero_drop_fraction,
                random_state=random_state,
            ).index
            frame = frame.drop(index=sampled_indices).copy()

    if frame.empty:
        raise ValueError("No rows remain after target cleaning")

    return frame
