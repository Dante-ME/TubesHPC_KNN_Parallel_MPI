"""
Stage 1 - Preprocessing script for parallel-knn-mpi.

Reads the raw diabetes CSV from data/raw/, selects and renames the relevant
columns, cleans and Min-Max normalizes the features, then writes a headerless,
index-free train/test split into data/processed/.

Output format (no header, 7 columns):
    feature1,feature2,feature3,feature4,feature5,feature6,label

Usage (from the project root):
    python scripts/preprocess.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Paths are resolved relative to this file so the script does not depend on the
# current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Columns we keep from the raw dataset (original Kaggle names).
SELECTED_COLUMNS = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
    "diabetes",
]

# Renaming for simpler downstream C++ processing.
RENAME_MAP = {
    "HbA1c_level": "hba1c",
    "blood_glucose_level": "blood_glucose",
}

LABEL_COLUMN = "diabetes"
# Feature columns, in fixed order, after renaming. The label is appended last.
FEATURE_COLUMNS = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "hba1c",
    "blood_glucose",
]


def find_input_csv() -> Path:
    """Return the first CSV file found in data/raw/."""
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Raw data directory does not exist: {RAW_DIR}\n"
            "Run 'python scripts/download_dataset.py' first."
        )
    csv_files = sorted(RAW_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV file found in {RAW_DIR}\n"
            "Run 'python scripts/download_dataset.py' first."
        )
    return csv_files[0]


def main() -> int:
    try:
        import numpy as np  # noqa: F401  (imported for completeness / clarity)
        import pandas as pd
        from sklearn.model_selection import train_test_split
    except ImportError as exc:
        print(
            f"ERROR: missing Python dependency ({exc.name}).\n"
            "Install with: pip install kagglehub pandas numpy scikit-learn",
            file=sys.stderr,
        )
        return 1

    try:
        input_csv = find_input_csv()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Input file used: {input_csv}")

    try:
        df = pd.read_csv(input_csv)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: failed to read {input_csv}: {exc}", file=sys.stderr)
        return 1

    print(f"Original dataset size: {len(df)} rows, {df.shape[1]} columns")

    # Validate required columns exist.
    missing = [c for c in SELECTED_COLUMNS if c not in df.columns]
    if missing:
        print(
            "ERROR: the following required columns are missing from the input "
            f"CSV: {missing}\nAvailable columns: {list(df.columns)}",
            file=sys.stderr,
        )
        return 1

    # Select, rename, drop missing values.
    df = df[SELECTED_COLUMNS].rename(columns=RENAME_MAP)
    df = df.dropna(subset=FEATURE_COLUMNS + [LABEL_COLUMN])
    print(f"Size after cleaning (dropna): {len(df)} rows")

    if df.empty:
        print("ERROR: no rows remain after cleaning.", file=sys.stderr)
        return 1

    # Ensure numeric features and integer label.
    try:
        features = df[FEATURE_COLUMNS].astype(float)
        labels = df[LABEL_COLUMN].astype(int)
    except (ValueError, TypeError) as exc:
        print(f"ERROR: failed to coerce columns to numeric: {exc}", file=sys.stderr)
        return 1

    # Min-Max normalization of features into [0, 1].
    col_min = features.min()
    col_max = features.max()
    span = (col_max - col_min).replace(0, 1)  # avoid divide-by-zero on constant cols
    features = (features - col_min) / span

    # Reassemble: 6 features + label (label last).
    processed = features.copy()
    processed[LABEL_COLUMN] = labels.values

    # Train/test split, stratified on the label if feasible.
    stratify = labels if labels.nunique() > 1 else None
    if stratify is None:
        print(
            "WARNING: only one class present in the label; "
            "falling back to a non-stratified split."
        )
    train_df, test_df = train_test_split(
        processed,
        test_size=0.20,
        random_state=42,
        stratify=stratify,
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_path = PROCESSED_DIR / "train.csv"
    test_path = PROCESSED_DIR / "test.csv"

    train_df.to_csv(train_path, header=False, index=False)
    test_df.to_csv(test_path, header=False, index=False)

    # Reporting.
    print(f"Train size: {len(train_df)} rows")
    print(f"Test size:  {len(test_df)} rows")
    print(f"Feature columns used: {FEATURE_COLUMNS}")
    print(f"Label column used: {LABEL_COLUMN}")
    print(f"Output train file: {train_path}")
    print(f"Output test file:  {test_path}")

    print("\nLabel distribution (train):")
    print(train_df[LABEL_COLUMN].value_counts().sort_index().to_string())
    print("\nLabel distribution (test):")
    print(test_df[LABEL_COLUMN].value_counts().sort_index().to_string())

    print("\nDone. Stage 1 preprocessing complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
