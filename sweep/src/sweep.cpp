// One seed-group-1 blocker-budget run. The sampling and selection kernels
// are shared with the fixed-budget experiments. Only AG uses forward LT worlds.
#include "AdvancedGreedyLT.hpp"

namespace {
using Nodes = std::vector<int>;
using Count = std::uint64_t;
constexpr Count pilot_samples = 20000, validation_samples = 50000;
constexpr double eta = 0.1, beta0 = 0.05, beta = 0.05;
constexpr Count divisor = 4; // FGrd uses ceil(T0 / 4) on EEC, TW and PK.

struct Budget {
    Count hits, T0, tau, Q, F;
    double L, ms;
};

Budget calibrate(const Graph& graph, const Nodes& seeds, int b, bool original_eec) {
    const double N = graph.n - seeds.size();
    // At b=100 the sweep reuses the EEC group-1 calibration from the fixed-budget runs.
    const Count pilot_rng = original_eec ? 1007ULL : 101001ULL;
    const Count validation_rng = original_eec ? 15111065706821043501ULL : 202001ULL;
    auto start = Clock::now();
    Nodes pilot;
    {
        std::mt19937_64 rng(pilot_rng);
        const auto paths = compact_paths(graph, seeds, pilot_samples, rng);
        const auto index = build_index(graph.n, paths);
        pilot = ltfo(graph, seeds, paths, index, b).blockers;
    }
    const double eid = evaluate_many(graph, seeds, {pilot}, validation_samples, validation_rng)[0];
    const Count hits = std::llround(eid * validation_samples / N);
    const double L = N / validation_samples *
                     std::max(0.0, hits - std::sqrt(2.0 * hits * std::log(1.0 / beta0)));
    ag::check(L > 0 && L <= N, "Pilot returned no positive lower bound");
    const double ms = ag::millis(start);
    double log_H = 0;
    for (int j = 1; j <= b; ++j)
        log_H += std::log(N - b + j) - std::log(double(j));
    const double factor = (2 + 2 * eta / 3) * N / (eta * eta * L);
    const auto T0 = Count(std::ceil(factor * (log_H + std::log(2 / beta))));
    const auto tau = Count(std::ceil(factor * std::log(2 * b * N / beta)));
    const auto Q = Count(std::ceil(factor * std::log(2 * N / beta)));
    return {hits, T0, tau, Q, T0 / divisor + (T0 % divisor != 0), L, ms};
}

void run(const std::string& dataset, const std::string& graph_file, const std::string& seed_file,
         int b, int repeat, const std::string& mode, const std::string& output) {
    const bool smoke = mode == "smoke";
    const Count theta = smoke ? 10 : 10000;
    const Count eval = smoke ? 10000 : 5000000;
    const Count tr = 303000 + repeat, er = 404000 + repeat;
    ag::check(mode == "paper" || smoke || mode == "calibrate", "Unknown mode");
    ag::check(b >= 20 && b <= 100 && b % 20 == 0 && repeat >= 1 && repeat <= 3, "Invalid run key");
    const auto graph = read_graph(graph_file);
    std::ifstream input(seed_file);
    Nodes seeds;
    int u;
    while (input >> u)
        seeds.push_back(u);
    ag::check(input.eof(), "Invalid seed file");
    std::sort(seeds.begin(), seeds.end());
    ag::valid(seeds, graph.n, 10);
    ag::check(graph.n >= b + 10, "Insufficient nonseeds");
    const double N = graph.n - seeds.size();
    const auto cal = calibrate(graph, seeds, b, dataset == "EEC" && b == 100);
    std::cout << std::setprecision(17) << "[pilot] hits=" << cal.hits << " L=" << cal.L
              << " T0=" << cal.T0 << " tau=" << cal.tau << " F=" << cal.F << " Q=" << cal.Q
              << std::endl;
    if (mode == "calibrate")
        return;

    const Count tau = smoke ? 100 : cal.tau;
    const std::array<Count, 4> counts{tau * b, smoke ? 2000 : cal.F, smoke ? 1000 : cal.Q,
                                      theta * b};
    const std::array<std::string, 4> names{"NGrd", "FGrd", "LTFO", "AG"};
    std::vector<Nodes> sets(4);
    std::array<double, 4> times{};
    // Match the cyclic order of the three reverse-path methods. Each starts
    // its own generator and includes construction and cleanup in its timer.
    for (int offset = 0; offset < 3; ++offset) {
        const int k = (repeat - 1 + offset) % 3;
        std::cout << "[run] " << names[k] << " attempts=" << counts[k] << std::endl;
        const auto start = Clock::now();
        if (k == 0) {
            sets[k] = compact_naive(graph, seeds, b, tau, tr).blockers;
        } else {
            std::mt19937_64 rng(tr);
            const auto paths = compact_paths(graph, seeds, counts[k], rng);
            const auto index = build_index(graph.n, paths);
            sets[k] = (k == 1 ? standard_greedy(graph, seeds, paths, index, b)
                              : ltfo(graph, seeds, paths, index, b))
                          .blockers;
        }
        times[k] = ag::millis(start);
        ag::valid(sets[k], graph.n, b, seeds);
    }
    std::cout << "[run] AG worlds=" << counts[3] << std::endl;
    auto ag_run = ag::train(graph, seeds, b, int(theta), tr);
    times[3] = ag_run.ms;
    sets[3] = std::move(ag_run.B);

    // Shared independent evaluation stream, outside each method's timer.
    const auto scores = evaluate_many(graph, seeds, sets, eval, er);
    std::ofstream csv(output);
    csv.exceptions(std::ios::badbit | std::ios::failbit);
    csv << "dataset,budget,repeat,method,mode,seed_set,seeds,training_rng,evaluation_rng,"
           "pilot_hits,L,pilot_ms,T0,training_count,count_unit,running_ms,evaluation_attempts,"
           "hits,eid,eid_ci_lower,eid_ci_upper,blockers\n";
    csv << std::setprecision(17);
    for (int k : {0, 3, 1, 2}) {
        const double x = scores[k];
        const auto hits = std::llround(x * eval / N);
        const double half = 1.959963984540054 * std::sqrt(x * (N - x) / eval);
        csv << dataset << ',' << b << ',' << repeat << ',' << names[k] << ',' << mode << ",1,"
            << join(seeds) << ',' << tr << ',' << er << ',' << cal.hits << ',' << cal.L << ','
            << cal.ms << ',' << cal.T0 << ',' << counts[k] << ','
            << (k == 3 ? "worlds" : "attempts") << ',' << times[k] << ',' << eval << ',' << hits
            << ',' << x << ',' << x - half << ',' << x + half << ',' << join(sets[k]) << '\n';
    }
    csv.close();
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--test") {
            ag::test();
            return 0;
        }
        ag::check(argc == 8, "Usage: sweep DATASET GRAPH SEEDS BUDGET REPEAT MODE OUTPUT");
        run(argv[1], argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]), argv[6], argv[7]);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
