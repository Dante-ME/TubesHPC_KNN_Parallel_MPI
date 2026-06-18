# parallel-knn-mpi

**Performance Analysis of Distributed KNN Classification for Diabetes
Classification Using OpenMPI**

This project compares a sequential K-Nearest-Neighbors (KNN) classifier against
a distributed/parallel KNN implementation using OpenMPI, applied to a 100,000-row
diabetes clinical dataset. The work is split into stages, covering dataset
download/preprocessing, a sequential KNN baseline, and the distributed OpenMPI
implementation.

## Folder structure

```txt
parallel-knn-mpi/
├── data/
│   ├── raw/            # raw CSV downloaded from Kaggle
│   └── processed/      # train.csv / test.csv + benchmark subsets
├── scripts/
│   ├── download_dataset.py
│   ├── preprocess.py
│   └── create_benchmark_datasets.py   # dataset size benchmark subsets
├── src/
│   ├── knn_seq.cpp     # sequential KNN baseline
│   └── knn_mpi.cpp     # distributed OpenMPI KNN
├── build/
├── results/
└── Makefile
```

## Dependencies

### Python (Stage 1)

```bash
pip install kagglehub pandas numpy scikit-learn
```

`kagglehub` needs Kaggle credentials configured (it will prompt / use your
`~/.kaggle/kaggle.json` or browser auth on first download).

### System (later stages, C++ / MPI)

```bash
sudo apt install g++ openmpi-bin libopenmpi-dev
```

> On Windows, running these C++/OpenMPI stages under **WSL (Ubuntu)** is
> recommended.

## Stage 1 usage

Run all commands from the project root.

### 1. Download the dataset

```bash
python scripts/download_dataset.py
```

This downloads `priyamchoksi/100000-diabetes-clinical-dataset` via `kagglehub`
and copies every CSV into `data/raw/`.

### 2. Preprocess the dataset

```bash
python scripts/preprocess.py
```

This reads the first CSV in `data/raw/`, then:

- selects the columns `age`, `hypertension`, `heart_disease`, `bmi`,
  `HbA1c_level`, `blood_glucose_level`, `diabetes`;
- renames `HbA1c_level → hba1c` and `blood_glucose_level → blood_glucose`;
- drops rows with missing values;
- Min-Max normalizes the six numeric features into `[0, 1]`
  (the `diabetes` label is kept as an integer, not normalized);
- performs an 80:20 stratified train/test split with `random_state=42`.

### Expected output files

```txt
data/raw/<dataset_file>.csv
data/processed/train.csv
data/processed/test.csv
```

`train.csv` and `test.csv` are written **without headers and without an index**.
Each row has 7 columns — six normalized features followed by the integer label:

```csv
feature1,feature2,feature3,feature4,feature5,feature6,label
0.45,0,0,0.31,0.42,0.55,0
```

### 3. Create benchmark datasets (dataset size scaling)

```bash
python scripts/create_benchmark_datasets.py
```

This takes the already-preprocessed `data/processed/train.csv` and
`data/processed/test.csv` and writes size-limited subsets (using the original
row order via `.head(N)`, **no re-sampling / random re-split**). The output keeps
the same CSV format (no header, no index). Generated files:

```txt
data/processed/train_8000.csv   data/processed/test_2000.csv
data/processed/train_20000.csv  data/processed/test_5000.csv
data/processed/train_40000.csv  data/processed/test_10000.csv
data/processed/train_60000.csv  data/processed/test_15000.csv
data/processed/train_80000.csv  data/processed/test_20000.csv
```

These files are used for the **dataset size benchmark** experiments, with the
scenarios:

```txt
(train, test) = (8000, 2000), (20000, 5000), (40000, 10000),
                (60000, 15000), (80000, 20000)
```

The script errors out clearly if `train.csv` / `test.csv` are missing or do not
contain enough rows for a scenario.

## Stage 2 usage (Sequential KNN baseline)

Compile the sequential classifier and run it against the preprocessed data:

```bash
make seq
./build/knn_seq data/processed/train.csv data/processed/test.csv 5
```

Arguments: `<train.csv> <test.csv> <k>`. Try different K values, e.g.:

```bash
./build/knn_seq data/processed/train.csv data/processed/test.csv 3
./build/knn_seq data/processed/train.csv data/processed/test.csv 7
```

The program uses Euclidean distance and majority voting, reports accuracy and
the classification-phase execution time. This sequential implementation is the
**baseline** against which the later OpenMPI version will be compared (accuracy
should match; only runtime should differ).

> If `make` is unavailable (e.g. plain Windows), compile directly:
> ```bash
> mkdir -p build
> g++ -O2 -std=c++17 -Wall -Wextra src/knn_seq.cpp -o build/knn_seq.exe
> ```

### MSYS2 / Git Bash note (Windows)

If `g++` returns exit code `1` with **no error output and no executable**, your
shell PATH is mixing MSYS2 environments (e.g. `/mingw64/bin` and `/usr/bin`
appear before `/c/msys64/ucrt64/bin`), so the UCRT64 `cc1plus` backend loads the
wrong runtime DLLs and dies silently. Either compile from the **"MSYS2 UCRT64"**
shell, or prepend the UCRT64 toolchain to PATH for the command:

```bash
PATH="/c/msys64/ucrt64/bin:$PATH" g++ -O2 -std=c++17 -Wall -Wextra src/knn_seq.cpp -o build/knn_seq.exe
```

## Stage 3 usage (Distributed OpenMPI KNN)

Compile the MPI classifier and run it with multiple processes:

```bash
make mpi
mpiexec -n 4 ./build/knn_mpi.exe data/processed/train.csv data/processed/test.csv 5
```

Arguments are the same as the sequential version: `<train.csv> <test.csv> <k>`.
The training set is distributed across MPI ranks; each rank computes partial
nearest-neighbor distances and the results are reduced to produce the final
prediction. Accuracy should match the sequential baseline — only the
classification runtime changes as you scale `-n`.

> Requires `mpicxx` / `mpiexec` (OpenMPI). On Windows these stages are
> recommended under **WSL (Ubuntu)**.

## Makefile shortcuts

The `Makefile` provides convenience targets. Override `K` (neighbors) and `NP`
(number of MPI processes) on the command line:

```bash
make seq            # build sequential
make mpi            # build MPI
make all            # build both

make run-seq-full              # sequential on full train.csv/test.csv
make run-mpi-full NP=4 K=7     # MPI on full data, 4 processes, K=7
make run-seq-small             # sequential on *_small datasets
make run-mpi-small NP=2        # MPI on *_small datasets
make clean
```

## Roadmap

- **Stage 1 (done):** dataset download + preprocessing.
- **Stage 2 (done):** sequential KNN baseline (`src/knn_seq.cpp`).
- **Stage 3 (done):** distributed OpenMPI KNN (`src/knn_mpi.cpp`).
- **Next:** dataset size / process-count scaling experiments using the benchmark
  subsets, with results stored in `results/`.
