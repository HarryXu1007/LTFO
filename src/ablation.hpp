#pragma once
#include "algorithms.hpp"

// Ablation baseline: rank by path occurrence count, without ownership credits.
// Use the same index, eligible nodes, final node-ID tie break, and coverage
// diagnostic as the existing LTFO implementation.
SelectionResult raw_score_top_b(const Graph& graph, const std::vector<int>& seeds,
                                const std::vector<PathSample>& paths,
                                const std::vector<std::vector<int>>& index, int budget) {
    std::vector<char> is_seed(graph.n, false);
    for (int seed : seeds)
        is_seed[seed] = true;
    SelectionResult result;
    result.raw_score.resize(graph.n, 0);
    std::vector<int> candidates;
    candidates.reserve(graph.n - seeds.size());
    for (int v = 0; v < graph.n; ++v) {
        result.raw_score[v] = static_cast<int>(index[v].size());
        if (!is_seed[v])
            candidates.push_back(v);
    }
    if (budget < 1 || budget > static_cast<int>(candidates.size()))
        throw std::runtime_error("Invalid RawScore budget");
    auto better = [&](int a, int b) {
        if (result.raw_score[a] != result.raw_score[b])
            return result.raw_score[a] > result.raw_score[b];
        return a < b;
    };
    std::partial_sort(candidates.begin(), candidates.begin() + budget, candidates.end(), better);
    result.blockers.assign(candidates.begin(), candidates.begin() + budget);
    result.covered_training_paths =
        coverage_of(result.blockers, index, static_cast<int>(paths.size()));
    return result;
}
