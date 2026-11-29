#include "solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

std::vector<cudoku::Puzzle> read_puzzles(std::istream& input) {
    std::vector<cudoku::Puzzle> puzzles;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') continue;
        const auto last = line.find_last_not_of(" \t\r");
        const std::string_view grid(line.data() + first, last - first + 1);
        if (grid.size() != cudoku::kCells ||
            grid.find_first_not_of(".0123456789") != std::string_view::npos)
            throw std::runtime_error("invalid puzzle on line " + std::to_string(line_number));
        cudoku::Puzzle puzzle;
        std::copy(grid.begin(), grid.end(), puzzle.cells);
        puzzles.push_back(puzzle);
    }
    if (!input.eof()) throw std::runtime_error("failed to read input");
    if (puzzles.empty()) throw std::runtime_error("no puzzles in input");
    return puzzles;
}

bool valid_solution(const cudoku::Puzzle& puzzle, const cudoku::Result& result) {
    unsigned rows[9]{}, columns[9]{}, boxes[9]{};
    for (int i = 0; i < cudoku::kCells; ++i) {
        const char digit = result.cells[i], clue = puzzle.cells[i];
        if (digit < '1' || digit > '9' || (clue >= '1' && clue != digit)) return false;
        const unsigned bit = 1u << (digit - '1');
        const int row = i / 9, col = i % 9, box = row / 3 * 3 + col / 3;
        if ((rows[row] | columns[col] | boxes[box]) & bit) return false;
        rows[row] |= bit;
        columns[col] |= bit;
        boxes[box] |= bit;
    }
    return true;
}

int run(int argc, char** argv) {
    const char* path = nullptr;
    bool require_solved = false, no_output = false;
    double benchmark_seconds = 0;
    constexpr auto usage =
        "Usage: cudoku [--require-solved] [--no-output] [--benchmark-seconds SECONDS] <file|->\n";
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help") {
            std::cout << usage;
            return 0;
        } else if (arg == "--require-solved") {
            require_solved = true;
        } else if (arg == "--no-output") {
            no_output = true;
        } else if (arg == "--benchmark-seconds" && i + 1 < argc) {
            const char* value = argv[++i];
            char* end = nullptr;
            benchmark_seconds = std::strtod(value, &end);
            if (end == value || *end || !std::isfinite(benchmark_seconds) || benchmark_seconds <= 0)
                throw std::runtime_error("--benchmark-seconds requires a finite positive number");
        } else if (!path && (arg == "-" || (!arg.empty() && arg[0] != '-'))) {
            path = argv[i];
        } else {
            std::cerr << usage;
            return 2;
        }
    }
    if (!path) {
        std::cerr << usage;
        return 2;
    }

    std::ifstream file;
    const bool stdin_input = std::string_view(path) == "-";
    if (!stdin_input) {
        file.open(path);
        if (!file) throw std::runtime_error(std::string("cannot open ") + path);
    }
    const auto puzzles = read_puzzles(stdin_input ? std::cin : file);
    float kernel_ms = 0;
    cudoku::BenchmarkStats stats;
    const auto results = benchmark_seconds > 0
        ? cudoku::benchmark(puzzles, benchmark_seconds, stats)
        : cudoku::solve(puzzles, kernel_ms);
    std::size_t solved = 0;
    for (std::size_t i = 0; i < results.size(); ++i) {
        if (results[i].solved()) {
            if (!valid_solution(puzzles[i], results[i]))
                throw std::runtime_error("invalid GPU solution for puzzle " + std::to_string(i + 1));
            ++solved;
            if (!no_output) std::cout.write(results[i].cells, cudoku::kCells) << '\n';
        } else if (!no_output) {
            std::cout << "UNSAT\n";
        }
    }
    std::cerr << "Solved and verified " << solved << '/' << results.size() << " puzzles";
    if (stats.rounds != 0) {
        const double processed = static_cast<double>(results.size()) * stats.rounds;
        std::cerr << " in the validation pass\nBenchmark: " << stats.rounds << " rounds, "
                  << std::fixed << std::setprecision(0) << processed << " puzzles processed\n"
                  << std::setprecision(3) << "  GPU batch time: " << stats.gpu_ms / 1000 << " s";
        if (stats.gpu_ms > 0)
            std::cerr << " (" << std::setprecision(0) << 1000.0 * processed / stats.gpu_ms
                      << " puzzles/s)";
        std::cerr << std::setprecision(3) << "\n  Wall time: " << stats.wall_ms / 1000 << " s ("
                  << std::setprecision(0) << 1000.0 * processed / stats.wall_ms << " puzzles/s)\n";
    } else {
        std::cerr << "; GPU kernel: " << std::fixed << std::setprecision(3) << kernel_ms << " ms";
        if (kernel_ms > 0)
            std::cerr << " (" << std::setprecision(0) << 1000.0 * solved / kernel_ms << " solves/s)";
        std::cerr << '\n';
    }
    return require_solved && solved != results.size() ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "cudoku: " << error.what() << '\n';
        return 1;
    }
}
