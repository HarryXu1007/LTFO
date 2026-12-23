#include "progress.hpp"
#pragma once
using ParentCDF = std::vector<std::vector<double>>;
ParentCDF make_parent_cdf(const Graph& g) {
    ParentCDF c(g.n);
    for (int v = 0; v < g.n; ++v) {
        double sum = 0;
        for (const auto& e : g.incoming[v]) {
            sum += e.second;
            c[v].push_back(sum);
        }
    }
    return c;
}
int parent_from_cdf(const Graph& g, const ParentCDF& c, int v, std::mt19937_64& rng) {
    double draw = uniform01(rng);
    auto it = std::upper_bound(c[v].begin(), c[v].end(), draw);
    return it == c[v].end() ? -1 : g.incoming[v][it - c[v].begin()].first;
}
// Remove only empty storage entries; every attempted path still consumes the
// identical production RNG draws. Both algorithms use this storage optimization.
std::vector<PathSample> compact_paths(const Graph& g, const std::vector<int>& s,
                                      std::uint64_t count, std::mt19937_64& rng,
                                      const std::vector<char>* blocked = nullptr) {
    Progress progress("reverse paths", count);
    auto cdf = make_parent_cdf(g);
    std::vector<char> iss(g.n, false);
    for (int v : s)
        iss[v] = true;
    std::vector<int> targets;
    for (int v = 0; v < g.n; ++v)
        if (!iss[v] && (!blocked || !(*blocked)[v]))
            targets.push_back(v);
    std::vector<PathSample> paths;
    paths.reserve(65536);
    std::vector<std::uint64_t> seen(g.n, 0);
    std::vector<int> scratch;
    scratch.reserve(32);
    for (std::uint64_t t = 1; t <= count; ++t) {
        progress.update(t);
        int v = targets[sample_index(targets.size(), rng)];
        scratch.clear();
        bool valid = false;
        while (true) {
            if (iss[v]) {
                valid = true;
                break;
            }
            if (seen[v] == t)
                break;
            seen[v] = t;
            scratch.push_back(v);
            v = parent_from_cdf(g, cdf, v, rng);
            if (v < 0)
                break;
        }
        if (valid) {
            if (paths.size() >= 2147483646ULL)
                throw std::runtime_error("Too many retained paths for 32-bit index; reduce budget");
            paths.push_back(PathSample{scratch});
        }
    }
    progress.update(count, true);
    return paths;
}
NaiveSelectionResult compact_naive(const Graph& g, const std::vector<int>& s, int budget,
                                   std::uint64_t per, std::uint64_t seed) {
    std::vector<char> iss(g.n, false), blocked(g.n, false);
    for (int v : s)
        iss[v] = true;
    std::mt19937_64 rng(seed);
    NaiveSelectionResult result;
    Progress rounds("NGrd blocker rounds", budget);
    for (int i = 0; i < budget; ++i) {
        auto residual = induced_graph_without_blockers(g, blocked);
        auto p = compact_paths(residual, s, per, rng, &blocked);
        auto ix = build_index(g.n, p);
        int best = -1;
        for (int v = 0; v < g.n; ++v) {
            if (iss[v] || blocked[v])
                continue;
            if (best < 0 || ix[v].size() > ix[best].size() ||
                (ix[v].size() == ix[best].size() && v < best))
                best = v;
        }
        result.blockers.push_back(best);
        blocked[best] = true;
        result.total_sampled_paths += per;
        rounds.update(i + 1, true);
    }
    return result;
}
// Common independent evaluation paths for every candidate; no training randomness used.
std::vector<double> evaluate_many(const Graph& g, const std::vector<int>& s,
                                  const std::vector<std::vector<int>>& sets, std::uint64_t count,
                                  std::uint64_t seed) {
    Progress progress("reverse paths", count);
    auto cdf = make_parent_cdf(g);
    std::vector<char> iss(g.n, false);
    for (int v : s)
        iss[v] = true;
    std::vector<unsigned> masks(g.n, 0);
    for (std::size_t k = 0; k < sets.size(); ++k)
        for (int v : sets[k])
            masks[v] |= 1U << k;
    std::vector<long long> hits(sets.size(), 0);
    std::vector<std::uint64_t> seen(g.n, 0);
    auto targets = nonseed_nodes(g, s);
    std::mt19937_64 rng(seed);
    for (std::uint64_t t = 1; t <= count; ++t) {
        progress.update(t);
        int v = targets[sample_index(targets.size(), rng)];
        unsigned blocked = 0;
        bool valid = false;
        while (true) {
            if (iss[v]) {
                valid = true;
                break;
            }
            if (seen[v] == t)
                break;
            seen[v] = t;
            blocked |= masks[v];
            v = parent_from_cdf(g, cdf, v, rng);
            if (v < 0)
                break;
        }
        if (valid)
            for (std::size_t k = 0; k < sets.size(); ++k)
                if (blocked & (1U << k))
                    ++hits[k];
    }
    progress.update(count, true);
    std::vector<double> d;
    for (auto h : hits)
        d.push_back(double(g.n - s.size()) * h / count);
    return d;
}
