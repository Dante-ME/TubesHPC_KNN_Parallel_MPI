// Stage 2 - Sequential KNN baseline for parallel-knn-mpi.
//
// Reads a headerless CSV (6 normalized features + 1 integer label per row),
// classifies every test sample against the training set using Euclidean
// distance + majority voting, and reports accuracy and classification time.
//
// Usage:
//     ./build/knn_seq <train.csv> <test.csv> <k>
// Example:
//     ./build/knn_seq data/processed/train.csv data/processed/test.csv 5

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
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

struct Sample {
    std::vector<double> features;
    int label;
};

// Parse one CSV line into a Sample. Throws std::runtime_error on malformed rows.
Sample parse_line(const std::string& line, std::size_t line_no,
                  const std::string& filename) {
    std::vector<double> values;
    std::string field;
    std::stringstream ss(line);

    while (std::getline(ss, field, ',')) {
        // Trim surrounding whitespace / stray carriage returns (Windows CRLF).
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

    Sample s;
    s.features.assign(values.begin(), values.end() - 1);
    s.label = static_cast<int>(values.back());
    return s;
}

}  // namespace

// ---- Required functions -----------------------------------------------------

std::vector<Sample> load_csv(const std::string& filename) {
    std::ifstream in(filename);
    if (!in.is_open()) {
        throw std::runtime_error("cannot open file: " + filename);
    }

    std::vector<Sample> data;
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
        data.push_back(parse_line(line, line_no, filename));
    }

    if (data.empty()) {
        throw std::runtime_error("file is empty (no data rows): " + filename);
    }
    return data;
}

double euclidean_distance(const std::vector<double>& a, const std::vector<double>& b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double diff = a[i] - b[i];
        sum += diff * diff;
    }
    return std::sqrt(sum);
}

int predict_knn(const std::vector<Sample>& train_data, const Sample& test_sample, int k) {
    // Compute (distance, label) to every training sample.
    std::vector<std::pair<double, int>> dist_label;
    dist_label.reserve(train_data.size());
    for (const Sample& train : train_data) {
        dist_label.emplace_back(euclidean_distance(train.features, test_sample.features),
                                train.label);
    }

    // Partial sort: bring the k smallest distances to the front.
    std::partial_sort(dist_label.begin(), dist_label.begin() + k, dist_label.end());

    // Tally votes and accumulate total distance per label (for tie-breaking).
    std::map<int, int> votes;
    std::map<int, double> dist_sum;
    for (int i = 0; i < k; ++i) {
        votes[dist_label[i].second]++;
        dist_sum[dist_label[i].second] += dist_label[i].first;
    }

    // Pick the winner: most votes, then smallest total distance, then smaller label.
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

double compute_accuracy(const std::vector<int>& predictions,
                        const std::vector<Sample>& test_data) {
    if (test_data.empty()) {
        return 0.0;
    }
    std::size_t correct = 0;
    for (std::size_t i = 0; i < test_data.size(); ++i) {
        if (predictions[i] == test_data[i].label) {
            ++correct;
        }
    }
    return 100.0 * static_cast<double>(correct) / static_cast<double>(test_data.size());
}

// ---- main -------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <train.csv> <test.csv> <k>\n"
                  << "Example: " << argv[0]
                  << " data/processed/train.csv data/processed/test.csv 5\n";
        return 1;
    }

    const std::string train_file = argv[1];
    const std::string test_file = argv[2];

    int k = 0;
    try {
        std::size_t consumed = 0;
        k = std::stoi(argv[3], &consumed);
        if (consumed != std::string(argv[3]).size()) {
            throw std::invalid_argument("trailing characters");
        }
    } catch (const std::exception&) {
        std::cerr << "Error: invalid K value '" << argv[3] << "' (must be an integer)\n";
        return 1;
    }

    if (k <= 0) {
        std::cerr << "Error: K must be greater than 0 (got " << k << ")\n";
        return 1;
    }

    std::vector<Sample> train_data;
    std::vector<Sample> test_data;
    try {
        train_data = load_csv(train_file);
        test_data = load_csv(test_file);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    if (k > static_cast<int>(train_data.size())) {
        std::cerr << "Error: K (" << k << ") is larger than the training set size ("
                  << train_data.size() << ")\n";
        return 1;
    }

    // Classify every test sample (timed phase only -- excludes file loading).
    std::vector<int> predictions(test_data.size());
    auto start = std::chrono::high_resolution_clock::now();
    for (std::size_t i = 0; i < test_data.size(); ++i) {
        predictions[i] = predict_knn(train_data, test_data[i], k);
    }
    auto end = std::chrono::high_resolution_clock::now();
    const double elapsed = std::chrono::duration<double>(end - start).count();

    const double accuracy = compute_accuracy(predictions, test_data);
    std::size_t correct = 0;
    for (std::size_t i = 0; i < test_data.size(); ++i) {
        if (predictions[i] == test_data[i].label) {
            ++correct;
        }
    }

    std::cout << "Mode: Sequential KNN\n"
              << "Train file: " << train_file << "\n"
              << "Test file: " << test_file << "\n"
              << "K: " << k << "\n"
              << "Number of features: " << NUM_FEATURES << "\n"
              << "Train size: " << train_data.size() << "\n"
              << "Test size: " << test_data.size() << "\n"
              << "Correct predictions: " << correct << "\n";

    std::cout.setf(std::ios::fixed);
    std::cout.precision(4);
    std::cout << "Accuracy: " << accuracy << " %\n";
    std::cout.precision(6);
    std::cout << "Execution time: " << elapsed << " seconds\n";
    return 0;
}
