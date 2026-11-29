#pragma once

#include <cstddef>
#include <vector>

namespace cudoku {

constexpr int kCells = 81;

struct Puzzle {
    char cells[kCells]; // '1' through '9', '.', or '0'
};

struct Result {
    char cells[kCells]; // A solved grid, or zeroes if unsatisfiable

    bool solved() const { return cells[0] != 0; }
};

// Finds the first solution for each input, preserving input order.
// Throws std::runtime_error on a CUDA error. kernel_ms excludes transfers.
std::vector<Result> solve(const std::vector<Puzzle>& puzzles, float& kernel_ms);

struct BenchmarkStats {
    std::size_t rounds = 0;
    double gpu_ms = 0;  // Sum of CUDA event intervals for batches of launches.
    double wall_ms = 0; // Host elapsed time for the same loop, including batch handoffs.
};

// Repeatedly solve resident input for at least the requested wall-clock duration.
// Returns results from a separate validation pass outside the timing window.
std::vector<Result> benchmark(const std::vector<Puzzle>& puzzles, double seconds,
                              BenchmarkStats& stats);

} // namespace cudoku
