CXX = g++
MPICXX = mpicxx
CXXFLAGS = -O2 -std=c++17 -Wall -Wextra

BUILD_DIR = build
SRC_DIR = src
DATA_DIR = data/processed

SEQ_TARGET = $(BUILD_DIR)/knn_seq.exe
MPI_TARGET = $(BUILD_DIR)/knn_mpi.exe

# Default K and number of MPI processes (override on the command line, e.g.
#   make run-mpi-small NP=4 K=7
K  = 5
NP = 2

all: seq mpi

# Stage 2: sequential KNN baseline.
seq:
	mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(SRC_DIR)/knn_seq.cpp -o $(SEQ_TARGET)

# Stage 3: distributed MPI KNN.
mpi:
	mkdir -p $(BUILD_DIR)
	$(MPICXX) $(CXXFLAGS) $(SRC_DIR)/knn_mpi.cpp -o $(MPI_TARGET)

# --- Convenience run targets --------------------------------------------------
run-seq-small: seq
	./$(SEQ_TARGET) $(DATA_DIR)/train_small.csv $(DATA_DIR)/test_small.csv $(K)

run-mpi-small: mpi
	mpiexec -n $(NP) ./$(MPI_TARGET) $(DATA_DIR)/train_small.csv $(DATA_DIR)/test_small.csv $(K)

run-seq-full: seq
	./$(SEQ_TARGET) $(DATA_DIR)/train.csv $(DATA_DIR)/test.csv $(K)

run-mpi-full: mpi
	mpiexec -n $(NP) ./$(MPI_TARGET) $(DATA_DIR)/train.csv $(DATA_DIR)/test.csv $(K)

clean:
	rm -rf $(BUILD_DIR)/*

.PHONY: all seq mpi clean run-seq-small run-mpi-small run-seq-full run-mpi-full
