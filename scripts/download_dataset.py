"""
Stage 1 - Dataset download script for parallel-knn-mpi.

Downloads the "100000 Diabetes Clinical Dataset" from Kaggle using kagglehub
and copies every CSV file it contains into <project_root>/data/raw/.

Usage (from the project root):
    python scripts/download_dataset.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

DATASET_ID = "priyamchoksi/100000-diabetes-clinical-dataset"

# Project root is the parent of the "scripts" directory that holds this file.
# Resolving relative to __file__ keeps the script independent of the current
# working directory (it works when run from the project root or elsewhere).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def main() -> int:
    try:
        import kagglehub
    except ImportError:
        print(
            "ERROR: 'kagglehub' is not installed.\n"
            "Install the Python dependencies with:\n"
            "    pip install kagglehub pandas numpy scikit-learn",
            file=sys.stderr,
        )
        return 1

    # Make sure data/raw/ exists.
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading dataset '{DATASET_ID}' via kagglehub ...")
    try:
        download_path = Path(kagglehub.dataset_download(DATASET_ID))
    except Exception as exc:  # noqa: BLE001 - surface any download failure clearly
        print(f"ERROR: dataset download failed: {exc}", file=sys.stderr)
        return 1

    print(f"Original Kaggle download path: {download_path}")

    csv_files = sorted(download_path.rglob("*.csv"))
    if not csv_files:
        print(
            f"ERROR: no CSV files found in the downloaded dataset at {download_path}",
            file=sys.stderr,
        )
        return 1

    print(f"Found {len(csv_files)} CSV file(s) to copy:")
    copied = []
    for src in csv_files:
        dest = RAW_DIR / src.name
        shutil.copy2(src, dest)
        copied.append(dest)
        print(f"  - {src.name}  ->  {dest}")

    print("\nDone.")
    print(f"Raw dataset location: {RAW_DIR}")
    print("Copied files:")
    for dest in copied:
        print(f"  - {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
