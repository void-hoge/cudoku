#include "solver.hpp"

#include <algorithm>
#include <iostream>

namespace {

cudoku::Puzzle puzzle(const char (&input)[cudoku::kCells + 1]) {
    cudoku::Puzzle result;
    std::copy_n(input, cudoku::kCells, result.cells);
    return result;
}

} // namespace

int main() {
    const auto easy = puzzle("53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79");
    const auto solution = puzzle("534678912672195348198342567859761423426853791713924856961537284287419635345286179");
    auto duplicate = easy;
    duplicate.cells[2] = '3';
    auto wrong = easy;
    wrong.cells[2] = '1'; // no duplicate givens, but inconsistent with the unique solution
    const auto sparse = puzzle(".................1.....2.3......3.2...1.4......5....6..3......4.7..8...962...7...");
    const auto sparse_solution = puzzle("953168742862734951417952836746893125281645397395271468138529674574386219629417583");

    const std::vector<cudoku::Puzzle> input{duplicate, sparse, wrong, solution, easy, sparse, duplicate};
    const cudoku::Puzzle* expected[]{nullptr, &sparse_solution, nullptr, &solution, &solution,
                                      &sparse_solution, nullptr};
    // The mixed batch checks input order and unsatisfiable results.
    float ms;
    const auto results = cudoku::solve(input, ms);
    if (results.size() != input.size()) return 1;
    for (std::size_t i = 0; i < results.size(); ++i) {
        if (expected[i] ? !std::equal(results[i].cells, results[i].cells + cudoku::kCells,
                                      expected[i]->cells) : results[i].solved()) {
            std::cerr << "Unexpected result at index " << i << '\n';
            return 1;
        }
    }
}
