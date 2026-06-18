// Stage 3 - Distributed (MPI) KNN for parallel-knn-mpi.
//
// Same algorithm as src/knn_seq.cpp (Euclidean distance, K nearest neighbors,
// majority voting with the tie-breaker: most votes -> smallest summed distance
// -> smaller label), but the test set is partitioned across MPI ranks.
//
// Data flow:
//   1. Rank 0 loads train.csv and test.csv.
//   2. Train data is broadcast to every rank (full copy on each rank).
//   3. Test data is scattered: each rank gets a contiguous block of test rows.
//   4. Each rank classifies only its local test rows.
//   5. Local correct-prediction counts are reduced on rank 0 for the accuracy.
//
// Features/labels are flattened into vector<double> / vector<int> so we can use
// plain MPI_Bcast / MPI_Scatterv instead of MPI derived datatypes.
//
// Usage:
//     mpiexec -n <P> ./build/knn_mpi.exe <train.csv> <test.csv> <k>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int NUM_FEATURES = 6;  // age, hypertension, heart_disease, bmi, hba1c, blood_glucose

// Loads a headerless CSV into flat feature/label arrays.
// features has size rows * NUM_FEATURES (row-major); labels has size rows.
// Throws std::runtime_error on any I/O or formatting problem (rank 0 only).
void load_csv_flat(const std::string& filename, std::vector<double>& features,
                   std::vector<int>& labels) {
    std::ifstream in(filename);
    if (!in.is_open()) {
        throw std::runtime_error("cannot open file: " + filename);
    }

    features.clear();
    labels.clear();

    std::string line;
    std::size_t line_no = 0;
    bool first_line = true;
    while (std::getline(in, line)) {
        ++line_no;
        // Strip a leading UTF-8 BOM if present on the first line.
        if (first_line) {
            first_line = false;
            if (line.size() >= 3 && static_cast<unsigned char>(line[0]) == 0xEF &&
                static_cast<unsigned char>(line[1]) == 0xBB &&
                static_cast<unsigned char>(line[2]) == 0xBF) {
                line.erase(0, 3);
            }
        }
        // Skip blank lines (e.g. a trailing newline at end of file).
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }

        std::vector<double> values;
        std::string field;
        std::stringstream ss(line);
        while (std::getline(ss, field, ',')) {
            std::size_t start = field.find_first_not_of(" \t\r\n");
            std::size_t end = field.find_last_not_of(" \t\r\n");
            if (start == std::string::npos) {
                throw std::runtime_error("empty field in " + filename + " at line " +
                                         std::to_string(line_no));
            }
            field = field.substr(start, end - start + 1);
            try {
                std::size_t consumed = 0;
                double v = std::stod(field, &consumed);
                if (consumed != field.size()) {
                    throw std::invalid_argument("trailing characters");
                }
                values.push_back(v);
            } catch (const std::exception&) {
                throw std::runtime_error("non-numeric value '" + field + "' in " +
                                         filename + " at line " + std::to_string(line_no));
            }
        }

        if (values.size() != static_cast<std::size_t>(NUM_FEATURES + 1)) {
            throw std::runtime_error(
                "invalid number of columns (" + std::to_string(values.size()) +
                ", expected " + std::to_string(NUM_FEATURES + 1) + ") in " + filename +
                " at line " + std::to_string(line_no));
        }

        for (int i = 0; i < NUM_FEATURES; ++i) {
            features.push_back(values[i]);
        }
        labels.push_back(static_cast<int>(values.back()));
    }

    if (labels.empty()) {
        throw std::runtime_error("file is empty (no data rows): " + filename);
    }
}

double euclidean_distance(const double* a, const double* b) {
    double sum = 0.0;
    for (int i = 0; i < NUM_FEATURES; ++i) {
        const double diff = a[i] - b[i];
        sum += diff * diff;
    }
    return std::sqrt(sum);
}

// Classify a single test sample (pointer to its NUM_FEATURES values) against the
// flattened training set. Identical voting/tie-break logic to knn_seq.cpp.
int predict_knn(const std::vector<double>& train_feat, const std::vector<int>& train_lbl,
                const double* test_feat, int k) {
    const std::size_t n_train = train_lbl.size();

    std::vector<std::pair<double, int>> dist_label;
    dist_label.reserve(n_train);
    for (std::size_t t = 0; t < n_train; ++t) {
        dist_label.emplace_back(
            euclidean_distance(&train_feat[t * NUM_FEATURES], test_feat), train_lbl[t]);
    }

    // Bring the k smallest distances to the front.
    std::partial_sort(dist_label.begin(), dist_label.begin() + k, dist_label.end());

    // Tally votes and summed distance per label.
    std::map<int, int> votes;
    std::map<int, double> dist_sum;
    for (int i = 0; i < k; ++i) {
        votes[dist_label[i].second]++;
        dist_sum[dist_label[i].second] += dist_label[i].first;
    }

    // Winner: most votes -> smallest summed distance -> smaller label.
    // std::map iterates by ascending label, so ties default to the smaller label.
    int best_label = 0;
    int best_votes = -1;
    double best_dist = 0.0;
    bool first = true;
    for (const auto& [label, count] : votes) {
        const double d = dist_sum[label];
        const bool better = first || count > best_votes ||
                            (count == best_votes && d < best_dist);
        if (better) {
            best_label = label;
            best_votes = count;
            best_dist = d;
            first = false;
        }
    }
    return best_label;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    // --- Argument parsing (rank 0 validates, then broadcasts the outcome) ----
    std::string train_file;
    std::string test_file;
    int k = 0;
    int arg_error = 0;  // 0 = ok, non-zero = abort

    if (rank == 0) {
        if (argc != 4) {
            std::cerr << "Usage: " << argv[0] << " <train.csv> <test.csv> <k>\n"
                      << "Example: mpiexec -n 2 " << argv[0]
                      << " data/processed/train.csv data/processed/test.csv 5\n";
            arg_error = 1;
        } else {
            train_file = argv[1];
            test_file = argv[2];
            try {
                std::size_t consumed = 0;
                k = std::stoi(argv[3], &consumed);
                if (consumed != std::string(argv[3]).size()) {
                    throw std::invalid_argument("trailing characters");
                }
            } catch (const std::exception&) {
                std::cerr << "Error: invalid K value '" << argv[3]
                          << "' (must be an integer)\n";
                arg_error = 1;
            }
            if (!arg_error && k <= 0) {
                std::cerr << "Error: K must be greater than 0 (got " << k << ")\n";
                arg_error = 1;
            }
        }
    }

    // Make every rank agree on whether to abort before doing any MPI work.
    MPI_Bcast(&arg_error, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (arg_error) {
        MPI_Finalize();
        return 1;
    }
    MPI_Bcast(&k, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // --- Rank 0 loads the data ----------------------------------------------
    std::vector<double> train_feat;     // n_train * NUM_FEATURES
    std::vector<int> train_lbl;         // n_train
    std::vector<double> all_test_feat;  // n_test * NUM_FEATURES (rank 0 only)
    std::vector<int> all_test_lbl;      // n_test (rank 0 only)
    int n_train = 0;
    int n_test = 0;
    int load_error = 0;

    if (rank == 0) {
        try {
            load_csv_flat(train_file, train_feat, train_lbl);
            load_csv_flat(test_file, all_test_feat, all_test_lbl);
            n_train = static_cast<int>(train_lbl.size());
            n_test = static_cast<int>(all_test_lbl.size());
            if (k > n_train) {
                std::cerr << "Error: K (" << k << ") is larger than the training set size ("
                          << n_train << ")\n";
                load_error = 1;
            }
        } catch (const std::exception& e) {
            std::cerr << "Error: " << e.what() << "\n";
            load_error = 1;
        }
    }

    // Abort cleanly on all ranks if loading/validation failed on rank 0.
    MPI_Bcast(&load_error, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (load_error) {
        MPI_Finalize();
        return 1;
    }

    // --- Broadcast training data to every rank -------------------------------
    // Every rank needs the full training set, so we broadcast its size and then
    // the flattened feature/label arrays.
    MPI_Bcast(&n_train, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n_test, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0) {
        train_feat.resize(static_cast<std::size_t>(n_train) * NUM_FEATURES);
        train_lbl.resize(n_train);
    }
    MPI_Bcast(train_feat.data(), n_train * NUM_FEATURES, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(train_lbl.data(), n_train, MPI_INT, 0, MPI_COMM_WORLD);

    // --- Partition test data across ranks (handles uneven division) ----------
    // Block distribution: the first (n_test % nprocs) ranks get one extra row.
    std::vector<int> counts(nprocs);  // test rows per rank
    std::vector<int> displs(nprocs);  // starting row per rank
    const int base = n_test / nprocs;
    const int rem = n_test % nprocs;
    int offset = 0;
    for (int r = 0; r < nprocs; ++r) {
        counts[r] = base + (r < rem ? 1 : 0);
        displs[r] = offset;
        offset += counts[r];
    }
    const int local_n = counts[rank];

    // Scatterv needs element counts/displacements scaled by NUM_FEATURES for the
    // flattened feature array, and unscaled for the label array.
    std::vector<int> feat_counts(nprocs);
    std::vector<int> feat_displs(nprocs);
    for (int r = 0; r < nprocs; ++r) {
        feat_counts[r] = counts[r] * NUM_FEATURES;
        feat_displs[r] = displs[r] * NUM_FEATURES;
    }

    std::vector<double> local_feat(static_cast<std::size_t>(local_n) * NUM_FEATURES);
    std::vector<int> local_lbl(local_n);

    MPI_Scatterv(rank == 0 ? all_test_feat.data() : nullptr, feat_counts.data(),
                 feat_displs.data(), MPI_DOUBLE, local_feat.data(),
                 local_n * NUM_FEATURES, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? all_test_lbl.data() : nullptr, counts.data(), displs.data(),
                 MPI_INT, local_lbl.data(), local_n, MPI_INT, 0, MPI_COMM_WORLD);

    // --- Local classification (timed phase only) -----------------------------
    // Synchronize so the timer reflects the parallel classification phase only,
    // excluding file loading and data distribution.
    MPI_Barrier(MPI_COMM_WORLD);
    const double t_start = MPI_Wtime();

    int local_correct = 0;
    for (int i = 0; i < local_n; ++i) {
        const int pred = predict_knn(train_feat, train_lbl, &local_feat[i * NUM_FEATURES], k);
        if (pred == local_lbl[i]) {
            ++local_correct;
        }
    }

    const double t_end = MPI_Wtime();
    const double local_elapsed = t_end - t_start;

    // --- Reduce results onto rank 0 ------------------------------------------
    // Sum correct predictions across ranks; take the max elapsed time as the
    // wall-clock cost of the slowest (critical-path) rank.
    int total_correct = 0;
    double max_elapsed = 0.0;
    MPI_Reduce(&local_correct, &total_correct, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        const double accuracy =
            n_test > 0 ? 100.0 * static_cast<double>(total_correct) / n_test : 0.0;

        std::cout << "Mode: MPI KNN\n"
                  << "Train file: " << train_file << "\n"
                  << "Test file: " << test_file << "\n"
                  << "K: " << k << "\n"
                  << "Number of features: " << NUM_FEATURES << "\n"
                  << "Train size: " << n_train << "\n"
                  << "Test size: " << n_test << "\n"
                  << "Number of processes: " << nprocs << "\n"
                  << "Correct predictions: " << total_correct << "\n";

        std::cout.setf(std::ios::fixed);
        std::cout.precision(4);
        std::cout << "Accuracy: " << accuracy << " %\n";
        std::cout.precision(6);
        std::cout << "Execution time: " << max_elapsed << " seconds\n";
    }

    MPI_Finalize();
    return 0;
}
