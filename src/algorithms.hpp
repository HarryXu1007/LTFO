#pragma once
// Snapshot of the validated experiment algorithms; original driver removed.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Graph {
    int n = 0;
    std::size_t m = 0;
    std::vector<std::vector<std::pair<int, double>>> incoming;
    std::vector<int> outdegree;
};

struct PathSample {
    // Stored from target towards the seed; the seed itself is excluded.
    // Empty means that the sampled target was not reachable from the seeds.
    std::vector<int> nodes;
};

struct SelectionResult {
    std::vector<int> blockers;
    int covered_training_paths = 0;
    std::vector<int> raw_score;
    std::vector<int> ownership_score;
};

struct NaiveSelectionResult {
    std::vector<int> blockers;
    std::int64_t total_sampled_paths = 0;
    std::int64_t selected_path_hits = 0;
    double training_estimated_decrease = 0.0;
};

Graph read_graph(const std::string& path) {
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("Cannot open graph: " + path);
    Graph graph;
    int declared_m = 0;
    if (!(in >> graph.n >> declared_m) || graph.n <= 0 || declared_m < 0)
        throw std::runtime_error("Invalid graph header");
    graph.incoming.resize(graph.n);
    graph.outdegree.assign(graph.n, 0);
    int u = -1, v = -1;
    double weight = 0.0;
    while (in >> u >> v >> weight) {
        if (u < 0 || u >= graph.n || v < 0 || v >= graph.n || u == v || weight < 0.0)
            throw std::runtime_error("Invalid weighted edge");
        graph.incoming[v].push_back({u, weight});
        ++graph.outdegree[u];
        ++graph.m;
    }
    if (graph.m != static_cast<std::size_t>(declared_m))
        throw std::runtime_error("Declared edge count does not match file");
    for (int node = 0; node < graph.n; ++node) {
        double total = 0.0;
        for (const auto& edge : graph.incoming[node])
            total += edge.second;
        if (total > 1.0 + 1e-8)
            throw std::runtime_error("Incoming LT weights exceed one");
    }
    return graph;
}

double uniform01(std::mt19937_64& rng) {
    return std::min(static_cast<double>(rng()) / 18446744073709551616.0, std::nextafter(1.0, 0.0));
}

std::size_t sample_index(std::size_t range, std::mt19937_64& rng) {
    auto product = static_cast<unsigned __int128>(rng()) * range;
    auto low = static_cast<std::uint64_t>(product);
    if (low < range) {
        const std::uint64_t threshold = -static_cast<std::uint64_t>(range) % range;
        while (low < threshold) {
            product = static_cast<unsigned __int128>(rng()) * range;
            low = static_cast<std::uint64_t>(product);
        }
    }
    return static_cast<std::size_t>(product >> 64);
}

int sample_parent(const Graph& graph, int node, std::mt19937_64& rng) {
    const double draw = uniform01(rng);
    double cumulative = 0.0;
    for (const auto& [parent, weight] : graph.incoming[node]) {
        cumulative += weight;
        if (draw < cumulative)
            return parent;
    }
    return -1;
}

std::vector<int> nonseed_nodes(const Graph& graph, const std::vector<int>& seeds) {
    std::vector<char> is_seed(graph.n, false);
    for (int seed : seeds)
        is_seed[seed] = true;
    std::vector<int> nodes;
    nodes.reserve(graph.n - seeds.size());
    for (int v = 0; v < graph.n; ++v)
        if (!is_seed[v])
            nodes.push_back(v);
    return nodes;
}

std::vector<PathSample> generate_paths(const Graph& graph, const std::vector<int>& seeds, int count,
                                       std::mt19937_64& rng) {
    std::vector<char> is_seed(graph.n, false);
    for (int seed : seeds)
        is_seed[seed] = true;
    const auto targets = nonseed_nodes(graph, seeds);
    std::vector<PathSample> paths;
    paths.reserve(count);
    std::vector<int> visit_stamp(graph.n, 0);
    int stamp = 0;
    for (int sample = 0; sample < count; ++sample) {
        ++stamp;
        int current = targets[sample_index(targets.size(), rng)];
        PathSample path;
        bool valid = false;
        while (true) {
            if (is_seed[current]) {
                valid = true;
                break;
            }
            if (visit_stamp[current] == stamp)
                break;
            visit_stamp[current] = stamp;
            path.nodes.push_back(current);
            current = sample_parent(graph, current, rng);
            if (current < 0)
                break;
        }
        if (!valid)
            path.nodes.clear();
        paths.push_back(std::move(path));
    }
    return paths;
}

Graph induced_graph_without_blockers(const Graph& original, const std::vector<char>& blocked) {
    Graph residual;
    residual.n = original.n;
    residual.incoming.resize(original.n);
    residual.outdegree.assign(original.n, 0);
    for (int v = 0; v < original.n; ++v) {
        if (blocked[v])
            continue;
        for (const auto& [u, weight] : original.incoming[v]) {
            if (blocked[u])
                continue;
            residual.incoming[v].push_back({u, weight});
            ++residual.outdegree[u];
            ++residual.m;
        }
    }
    return residual;
}

std::vector<PathSample> generate_paths_on_residual_graph(const Graph& residual,
                                                         const std::vector<int>& seeds,
                                                         const std::vector<char>& blocked,
                                                         int count, std::mt19937_64& rng) {
    std::vector<char> is_seed(residual.n, false);
    for (int seed : seeds)
        is_seed[seed] = true;
    std::vector<int> targets;
    targets.reserve(residual.n - seeds.size());
    for (int v = 0; v < residual.n; ++v)
        if (!is_seed[v] && !blocked[v])
            targets.push_back(v);
    if (targets.empty())
        throw std::runtime_error("No residual target node");

    std::vector<PathSample> paths;
    paths.reserve(count);
    std::vector<int> visit_stamp(residual.n, 0);
    int stamp = 0;
    for (int sample = 0; sample < count; ++sample) {
        ++stamp;
        int current = targets[sample_index(targets.size(), rng)];
        PathSample path;
        bool valid = false;
        while (true) {
            if (is_seed[current]) {
                valid = true;
                break;
            }
            if (visit_stamp[current] == stamp)
                break;
            visit_stamp[current] = stamp;
            path.nodes.push_back(current);
            current = sample_parent(residual, current, rng);
            if (current < 0)
                break;
        }
        if (!valid)
            path.nodes.clear();
        paths.push_back(std::move(path));
    }
    return paths;
}

std::vector<std::vector<int>> build_index(int n, const std::vector<PathSample>& paths) {
    std::vector<std::vector<int>> index(n);
    for (int path_id = 0; path_id < static_cast<int>(paths.size()); ++path_id)
        for (int v : paths[path_id].nodes)
            index[v].push_back(path_id);
    return index;
}

NaiveSelectionResult naive_resampling_greedy(const Graph& original, const std::vector<int>& seeds,
                                             int budget, int paths_per_round,
                                             std::uint64_t random_seed) {
    std::vector<char> is_seed(original.n, false), blocked(original.n, false);
    for (int seed : seeds)
        is_seed[seed] = true;
    std::mt19937_64 rng(random_seed);
    NaiveSelectionResult result;
    result.blockers.reserve(budget);

    for (int round = 0; round < budget; ++round) {
        // This deliberately performs the expensive naive update: explicitly
        // rebuild G[V\B], resample T reverse live-edge paths, and rebuild the
        // complete node-to-path inverted index after every selected blocker.
        const Graph residual = induced_graph_without_blockers(original, blocked);
        const auto paths =
            generate_paths_on_residual_graph(residual, seeds, blocked, paths_per_round, rng);
        const auto index = build_index(original.n, paths);

        int best = -1;
        for (int v = 0; v < original.n; ++v) {
            if (is_seed[v] || blocked[v])
                continue;
            if (best < 0 || index[v].size() > index[best].size() ||
                (index[v].size() == index[best].size() && v < best))
                best = v;
        }
        if (best < 0)
            throw std::runtime_error("No naive greedy candidate");

        const std::int64_t best_hits = static_cast<std::int64_t>(index[best].size());
        const double residual_nonseeds = static_cast<double>(original.n - seeds.size() - round);
        result.training_estimated_decrease += residual_nonseeds * best_hits / paths_per_round;
        result.selected_path_hits += best_hits;
        result.total_sampled_paths += paths_per_round;
        result.blockers.push_back(best);
        blocked[best] = true;
    }
    return result;
}

int coverage_of(const std::vector<int>& blockers, const std::vector<std::vector<int>>& index,
                int path_count) {
    std::vector<char> covered(path_count, false);
    int count = 0;
    for (int blocker : blockers) {
        for (int path_id : index[blocker]) {
            if (!covered[path_id]) {
                covered[path_id] = true;
                ++count;
            }
        }
    }
    return count;
}

SelectionResult standard_greedy(const Graph& graph, const std::vector<int>& seeds,
                                const std::vector<PathSample>& paths,
                                const std::vector<std::vector<int>>& index, int budget) {
    std::vector<char> is_seed(graph.n, false), selected(graph.n, false);
    for (int seed : seeds)
        is_seed[seed] = true;
    std::vector<char> covered(paths.size(), false);
    std::vector<int> gains(graph.n, 0);
    for (int v = 0; v < graph.n; ++v)
        if (!is_seed[v])
            gains[v] = static_cast<int>(index[v].size());
    SelectionResult result;
    for (int round = 0; round < budget; ++round) {
        int best = -1;
        for (int v = 0; v < graph.n; ++v) {
            if (is_seed[v] || selected[v])
                continue;
            if (best < 0 || gains[v] > gains[best] || (gains[v] == gains[best] && v < best))
                best = v;
        }
        if (best < 0)
            throw std::runtime_error("No greedy candidate");
        selected[best] = true;
        result.blockers.push_back(best);
        for (int path_id : index[best]) {
            if (covered[path_id])
                continue;
            covered[path_id] = true;
            ++result.covered_training_paths;
            for (int v : paths[path_id].nodes)
                --gains[v];
        }
    }
    return result;
}

SelectionResult ltfo(const Graph& graph, const std::vector<int>& seeds,
                     const std::vector<PathSample>& paths,
                     const std::vector<std::vector<int>>& index, int budget) {
    std::vector<char> is_seed(graph.n, false);
    for (int seed : seeds)
        is_seed[seed] = true;
    SelectionResult result;
    result.raw_score.resize(graph.n, 0);
    result.ownership_score.resize(graph.n, 0);
    for (int v = 0; v < graph.n; ++v)
        result.raw_score[v] = static_cast<int>(index[v].size());

    // Each valid path gives exactly one unit of ownership credit. Paths are
    // target-to-seed, so >= makes a raw-score tie favor the seed-side node.
    for (const auto& path : paths) {
        if (path.nodes.empty())
            continue;
        int owner = path.nodes.front();
        for (int v : path.nodes)
            if (result.raw_score[v] >= result.raw_score[owner])
                owner = v;
        ++result.ownership_score[owner];
    }

    std::vector<int> candidates;
    candidates.reserve(graph.n - seeds.size());
    for (int v = 0; v < graph.n; ++v)
        if (!is_seed[v])
            candidates.push_back(v);
    auto better = [&](int a, int b) {
        if (result.ownership_score[a] != result.ownership_score[b])
            return result.ownership_score[a] > result.ownership_score[b];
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

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t mid = values.size() / 2;
    return values.size() % 2 ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
}

std::string join(const std::vector<int>& values) {
    std::ostringstream out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i)
            out << ' ';
        out << values[i];
    }
    return out.str();
}

} // namespace
