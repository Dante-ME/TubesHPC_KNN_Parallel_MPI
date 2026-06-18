"""
create_benchmark_datasets.py

Membuat beberapa skenario dataset benchmark dengan mengambil subset
(menggunakan urutan awal data) dari data/processed/train.csv dan
data/processed/test.csv.

Cara menjalankan:
    python scripts/create_benchmark_datasets.py
"""

import os
import sys

import pandas as pd

# Direktori processed (relatif terhadap root project)
PROCESSED_DIR = os.path.join("data", "processed")
TRAIN_PATH = os.path.join(PROCESSED_DIR, "train.csv")
TEST_PATH = os.path.join(PROCESSED_DIR, "test.csv")

# Skenario benchmark: (train_size, test_size)
SCENARIOS = [
    (8000, 2000),
    (20000, 5000),
    (40000, 10000),
    (60000, 15000),
    (80000, 20000),
]


def main():
    # 6. Cek keberadaan train.csv dan test.csv
    missing = [p for p in (TRAIN_PATH, TEST_PATH) if not os.path.isfile(p)]
    if missing:
        print("ERROR: File berikut tidak ditemukan:")
        for p in missing:
            print(f"  - {p}")
        print("Pastikan Anda sudah menjalankan scripts/preprocess.py terlebih dahulu.")
        sys.exit(1)

    # 1. Baca data dengan header=None
    train_df = pd.read_csv(TRAIN_PATH, header=None)
    test_df = pd.read_csv(TEST_PATH, header=None)

    n_train = len(train_df)
    n_test = len(test_df)
    print(f"Loaded {TRAIN_PATH} with {n_train} rows")
    print(f"Loaded {TEST_PATH} with {n_test} rows")
    print()

    # 7. Cek apakah jumlah baris cukup untuk SEMUA skenario sebelum mulai
    errors = []
    for train_size, test_size in SCENARIOS:
        if train_size > n_train:
            errors.append(
                f"  - train butuh {train_size} baris, tetapi train.csv hanya punya {n_train} baris"
            )
        if test_size > n_test:
            errors.append(
                f"  - test butuh {test_size} baris, tetapi test.csv hanya punya {n_test} baris"
            )
    if errors:
        print("ERROR: Jumlah baris tidak cukup untuk beberapa skenario:")
        for e in errors:
            print(e)
        sys.exit(1)

    created = []
    for train_size, test_size in SCENARIOS:
        # 2. Subset menggunakan urutan awal data (.head)
        train_subset = train_df.head(train_size)
        test_subset = test_df.head(test_size)

        # 3. & 4. Simpan ke data/processed/ dengan penamaan sesuai ukuran
        train_out = os.path.join(PROCESSED_DIR, f"train_{train_size}.csv")
        test_out = os.path.join(PROCESSED_DIR, f"test_{test_size}.csv")

        # 5. Output tanpa header dan tanpa index
        train_subset.to_csv(train_out, header=False, index=False)
        test_subset.to_csv(test_out, header=False, index=False)

        # 8. Print info setiap file
        print(f"Created {train_out} with {train_size} rows")
        print(f"Created {test_out} with {test_size} rows")

        created.append((train_size, test_size, train_out, test_out))

    # 9. Ringkasan
    print()
    print("=" * 50)
    print("Summary skenario benchmark yang berhasil dibuat:")
    print("=" * 50)
    for train_size, test_size, train_out, test_out in created:
        print(f"  (train={train_size}, test={test_size})")
        print(f"      {train_out}")
        print(f"      {test_out}")
    print(f"\nTotal: {len(created)} skenario berhasil dibuat.")


if __name__ == "__main__":
    main()
