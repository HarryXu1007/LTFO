#pragma once
// AdvancedGreedy adapted from AdvancedGreedy.cpp to LT diffusion.
// Xie et al., Influence Minimization via Blocking Strategies, Algorithm 3
// and Appendix Algorithm A2. LT specialization for the blocker-budget sweep.
#include "algorithms.hpp"
#include "sampling.hpp"
#include <limits>
#include <array>
#include <set>

namespace ag {
using namespace std;
using U64 = uint64_t;
using Nodes = vector<int>;
struct Arc {
    int to, slot;
};
struct State {
    int stamp = 0, slot = -1;
};
struct Item {
    int node, parent_pos, size;
};

void check(bool ok, const string& why) {
    if (!ok)
        throw runtime_error(why);
}
void valid(const Nodes& ids, int n, int count, const Nodes& forbidden = {}) {
    set<int> seen(forbidden.begin(), forbidden.end());
    check(int(ids.size()) == count && count > 0, "Unexpected set size");
    for (int v : ids)
        check(v >= 0 && v < n && seen.insert(v).second, "Duplicate, forbidden or invalid ID");
}
// Each outgoing arc remembers its slot in the ORIGINAL distribution of its
// target. Deleting a parent loses its probability mass. Never rescale the rest.
struct Forest {
    const Graph& g;
    const Nodes& seeds;
    vector<vector<Arc>> adj;
    ParentCDF cdf;
    Nodes uniform_degree;
    vector<State> sampled;
    vector<Item> queue;
    vector<U64> gain;
    vector<char> excluded;
    mt19937_64 rng;

    Forest(const Graph& graph, const Nodes& s, U64 seed)
        : g(graph), seeds(s), adj(g.n), cdf(g.n), uniform_degree(g.n), sampled(g.n), queue(g.n),
          gain(g.n), excluded(g.n), rng(seed) {
        for (int v : s)
            excluded[v] = true;
        for (int v = 0; v < g.n; ++v) {
            auto& a = g.incoming[v];
            if (excluded[v] || a.empty())
                continue;
            bool uniform = true;
            const double w = 1.0 / a.size();
            for (int i = 0; i < int(a.size()); ++i) {
                uniform &= (a[i].second == w);
                if (a[i].second > 0)
                    adj[a[i].first].push_back({v, i});
            }
            if (uniform)
                uniform_degree[v] = int(a.size());
            else {
                double total = 0;
                for (auto e : a) {
                    total += e.second;
                    cdf[v].push_back(total);
                }
            }
        }
    }
    int draw_slot(int v) {
        int d = uniform_degree[v];
        if (d)
            return d == 1 ? 0 : int(sample_index(d, rng));
        double u = uniform01(rng);
        const auto& a = cdf[v];
        return int(upper_bound(a.begin(), a.end(), u) - a.begin()); // size means no parent
    }
    // Peel off incoming arcs of each blocker, retaining original slot numbers.
    void remove(int v) {
        excluded[v] = true;
        for (auto [u, w] : g.incoming[v]) {
            auto& a = adj[u];
            a.erase(remove_if(a.begin(), a.end(), [v](Arc e) { return e.to == v; }), a.end());
        }
    }
    // Lazy independent parent choices suffice: unreachable vertices cannot
    // affect any gain. Slots are unique, so a nonseed enters the queue at most
    // once and unreachable cycles are ignored. Seeds are roots, never children.
    template <class Draw> void world(int tag, Draw choose) {
        int end = 0;
        for (int v : seeds)
            queue[end++] = {v, -1, 1};
        for (int j = 0; j < end; ++j) {
            for (Arc e : adj[queue[j].node]) {
                auto& x = sampled[e.to];
                if (x.stamp != tag)
                    x = {tag, choose(e.to)};
                if (x.slot == e.slot)
                    queue[end++] = {e.to, j, 1};
            }
        }
        // On an LT world the dominator subtree is the ordinary subtree.
        for (int j = end - 1; j >= int(seeds.size()); --j) {
            auto& node = queue[j];
            gain[node.node] += node.size;
            queue[node.parent_pos].size += node.size;
        }
    }
    int best() const {
        int v = -1;
        for (int u = 0; u < g.n; ++u)
            if (!excluded[u] && (v < 0 || gain[u] > gain[v]))
                v = u;
        return v; // ascending ID, also deterministic on an all-zero round
    }
};
struct Fit {
    Nodes B;
    double ms = 0.0;
};
double millis(Clock::time_point t) {
    return chrono::duration<double, milli>(Clock::now() - t).count();
}
// A checkpoint boundary falls AFTER an entire blocker round. Reconstructing
// a previous forest's static adjacency and deletions is recovery work only.
// Sampling stamps need not be stored: no world spans two rounds.
Fit train(const Graph& g, const Nodes& s, int budget, int theta, U64 seed, Fit f = {},
          bool report = false) {
    valid(s, g.n, int(s.size()));
    check(budget > 0 && budget <= g.n - int(s.size()) && theta > 0 &&
              int64_t(budget) * theta < numeric_limits<int>::max(),
          "Bad budget or world count");
    const int done = int(f.B.size());
    check(done <= budget, "Checkpoint longer than requested budget");
    if (done)
        valid(f.B, g.n, done, s);
    if (done == budget)
        return f; // interrupted during evaluation
    auto start = Clock::now();
    U64 score = 0;
    {
        Forest alg(g, s, seed);
        if (done) {
            for (int v : f.B)
                alg.remove(v);
            check(bool(cin >> alg.rng), "Invalid saved generator state");
            start = Clock::now();
        }
        int tag = 0;
        for (int t = done; t < budget; ++t) {
            fill(alg.gain.begin(), alg.gain.end(), 0);
            for (int j = 0; j < theta; ++j)
                alg.world(++tag, [&](int v) { return alg.draw_slot(v); });
            int v = alg.best();
            f.B.push_back(v);
            score = alg.gain[v];
            alg.remove(v);
            if (report && t + 1 < budget) {
                f.ms += millis(start);
                cout << "@ROUND " << v << ' ' << score << ' ' << f.ms << ' ' << alg.rng << endl;
                start = Clock::now();
            }
        }
    } // charge final cleanup
    f.ms += millis(start);
    valid(f.B, g.n, budget, s);
    if (report)
        cout << "@FINAL " << f.B.back() << ' ' << score << ' ' << f.ms << endl;
    return f;
}

void test() {
    // Exhaust all parent choices (including none), residual sets and candidates.
    Graph g;
    g.n = 7;
    g.incoming.resize(g.n);
    g.incoming[0] = {{2, .5}};
    g.incoming[1] = {{4, 1}};
    g.incoming[2] = {{0, .25}, {3, .25}, {1, .25}};
    g.incoming[3] = {{2, .5}, {0, .5}};
    g.incoming[4] = {{2, .3}, {3, .7}};
    g.incoming[5] = {{4, 1}};
    Nodes s = {0, 1};
    int tested = 0;
    for (int blocked = 0; blocked < 32; ++blocked) {
        Forest a(g, s, 7);
        for (int i = 2; i < 7; ++i)
            if ((blocked >> (i - 2)) & 1)
                a.remove(i);
        for (int x = 0; x < 4 * 3 * 3 * 2; ++x) {
            int code = x;
            Nodes pick(g.n, -1);
            for (int i = 2; i < 7; ++i) {
                int options = int(g.incoming[i].size()) + 1;
                pick[i] = code % options;
                code /= options;
            }
            auto spread = [&](int extra) {
                vector<char> reach(g.n);
                reach[0] = reach[1] = 1;
                for (int j = 0; j < g.n; ++j)
                    for (int v = 2; v < g.n; ++v)
                        if (!a.excluded[v] && v != extra && pick[v] < int(g.incoming[v].size()))
                            reach[v] = reach[g.incoming[v][pick[v]].first];
                return accumulate(reach.begin(), reach.end(), 0);
            };
            fill(a.gain.begin(), a.gain.end(), 0);
            a.world(x + 1, [&](int v) { return pick[v]; });
            for (int v = 2; v < 7; ++v) {
                check(int(a.gain[v]) == spread(-1) - spread(v), "Subtree/deletion mismatch");
                ++tested;
            }
        }
    }
    Graph tie;
    tie.n = 4;
    tie.incoming.resize(4);
    check(train(tie, {2}, 3, 5, 7).B == Nodes({0, 1, 3}), "Zero-gain tie failed");
    Forest f(g, s, 11);
    f.remove(0); // only used to check preserved incoming mass
    int counts[4] = {};
    for (int i = 0; i < 100000; ++i)
        ++counts[f.draw_slot(2)];
    for (auto x : counts)
        check(abs(x - 25000) < 900, "Nonuniform/absent parent mismatch");
    cout << "OK: " << tested << " marginal checks, zero-gain ties, weighted/no-parent draws\n";
}

} // namespace ag
