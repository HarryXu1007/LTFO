// Fixed-budget comparisons, one graph, one seed group and one repeat.
// This driver combines the original linear and CDF timing protocols.
#include "algorithms.hpp"
#include "sampling.hpp"
#include <limits>
#include <map>

namespace {
using Count = std::uint64_t;
using Nodes = std::vector<int>;
using Options = std::map<std::string, std::string>;

double millis(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Job {
    std::string method, sampler;
    Count attempts;
    Nodes blockers{};
    double ms = 0;
};

void compare(const Options& a) {
    const auto g = read_graph(a.at("--graph"));
    std::ifstream input(a.at("--seeds"));
    Nodes s;
    int v;
    while (input >> v)
        s.push_back(v);
    std::sort(s.begin(), s.end());
    const int group = std::stoi(a.at("--group")), repeat = std::stoi(a.at("--repeat"));
    const int b = std::stoi(a.at("--budget")), d = std::stoi(a.at("--divisor"));
    const auto pilot_train = std::stoull(a.at("--pilot-train"));
    const auto pilot_eval = std::stoull(a.at("--pilot-eval"));
    const auto eval = std::stoull(a.at("--eval"));
    const double eta = std::stod(a.at("--eta"));
    const double beta0 = std::stod(a.at("--beta-pilot"));
    const double beta = std::stod(a.at("--beta-sampling"));
    const auto tr0 = std::stoull(a.at("--pilot-train-rng"));
    const auto er0 = std::stoull(a.at("--pilot-eval-rng"));
    const bool linear_pair = a.at("--linear-pair") == "1";
    if (!input.eof() || s.size() != 10 || s.front() < 0 || s.back() >= g.n ||
        std::adjacent_find(s.begin(), s.end()) != s.end() || d <= 0 || b <= 0 ||
        b > g.n - int(s.size()) || !pilot_train || !pilot_eval || !eval ||
        !(eta > 0 && eta <= 1 && beta > 0 && beta < 1 && beta0 > 0 && beta0 < 1) || group < 1 ||
        group > 5 || repeat < 1 || repeat > 3)
        throw std::runtime_error("Invalid seed IDs or experiment parameters");
    const double N = g.n - s.size();
    const Count tr = (group == 1 ? 303001ULL : 303000ULL + 100 * group) + repeat - 1;
    const Count er = (group == 1 ? 404001ULL : 404000ULL + 100 * group) + repeat - 1;

    const std::filesystem::path out(a.at("--output"));
    if (!std::filesystem::create_directories(out))
        throw std::runtime_error("Output exists. Choose a fresh output directory.");
    auto start = Clock::now();
    Nodes pilot;
    {
        std::mt19937_64 rng(tr0);
        const auto paths = compact_paths(g, s, pilot_train, rng);
        const auto index = build_index(g.n, paths);
        pilot = ltfo(g, s, paths, index, b).blockers;
    }
    double pe = evaluate_many(g, s, {pilot}, pilot_eval, er0)[0];
    const Count hits = std::llround(pe * pilot_eval / N);
    const double L =
        N / pilot_eval * std::max(0.0, hits - std::sqrt(2.0 * hits * std::log(1.0 / beta0)));
    if (!(L > 0))
        throw std::runtime_error("Pilot did not give a positive lower bound");
    double logH = 0;
    for (int j = 1; j <= b; ++j)
        logH += std::log(N - b + j) - std::log(double(j));
    const double A = (2 + 2 * eta / 3) * N / (eta * eta * L);
    auto ceil_count = [b](double x) {
        if (!std::isfinite(x) || x < 1 || x > double(std::numeric_limits<std::int64_t>::max() / b))
            throw std::runtime_error("Budget out of range");
        return Count(std::ceil(x));
    };
    const Count T0 = ceil_count(A * (logH + std::log(2 / beta)));
    const Count tau = ceil_count(A * std::log(2 * b * N / beta));
    const Count Q = ceil_count(A * std::log(2 * N / beta));
    const Count F = T0 / d + (T0 % d != 0);
    const double pilot_ms = millis(start);
    std::ofstream cal(out / "calibration.csv");
    cal << "seed_set,pilot_train_rng,pilot_validate_rng,pilot_eid,pilot_hits,L,T0,N_per_round,R0,Q,divisor,pilot_ms,seeds,pilot_blockers\n"
        << std::setprecision(17) << group << ',' << tr0 << ',' << er0 << ',' << pe << ',' << hits
        << ',' << L << ',' << T0 << ',' << tau << ',' << b * tau << ',' << Q << ',' << d << ','
        << pilot_ms << ",\"" << join(s) << "\",\"" << join(pilot) << "\"\n";
    cal.close();
    if (!cal)
        throw std::runtime_error("Cannot write calibration");
    std::cout << "L=" << L << " R0=" << b * tau << " F=" << F << " Q=" << Q << std::endl;

    // EEC and FB used two NGrd timings. The CDF run is paired with LTFO
    // and the linear run is paired with FGrd. The paths agree for equal seeds.
    std::vector<Job> jobs;
    if (linear_pair)
        jobs.push_back({"NGrd", "linear", b * tau});
    else
        jobs.push_back({"NGrd", "cdf", b * tau});
    jobs.push_back({"FGrd", linear_pair ? "linear" : "cdf", F});
    if (linear_pair)
        jobs.push_back({"NGrd", "cdf", b * tau});
    jobs.push_back({"LTFO", "cdf", Q});
    auto run = [&](Job& j) {
        std::cout << "Selecting " << j.method << " (" << j.sampler << ")" << std::endl;
        const auto t = Clock::now();
        if (j.method == "NGrd") {
            if (j.sampler == "linear")
                j.blockers = naive_resampling_greedy(g, s, b, int(tau), tr).blockers;
            else
                j.blockers = compact_naive(g, s, b, tau, tr).blockers;
        } else {
            std::mt19937_64 rng(tr);
            const auto paths = j.sampler == "linear" ? generate_paths(g, s, int(j.attempts), rng)
                                                     : compact_paths(g, s, j.attempts, rng);
            const auto index = build_index(g.n, paths);
            j.blockers = j.method == "LTFO" ? ltfo(g, s, paths, index, b).blockers
                                            : standard_greedy(g, s, paths, index, b).blockers;
        }
        j.ms = millis(t);
    };
    if (linear_pair && std::max(F, tau) > Count(std::numeric_limits<int>::max() - 1))
        throw std::runtime_error("Linear sampler capacity exceeded");
    if ((group + repeat) % 2 == 0) {
        for (auto& job : jobs)
            run(job);
    } else {
        for (auto i = jobs.rbegin(); i != jobs.rend(); ++i)
            run(*i);
    }
    if (linear_pair && jobs[0].blockers != jobs[2].blockers)
        throw std::runtime_error("NGrd sampling implementations disagree");
    std::vector<Nodes> sets;
    for (const auto& job : jobs)
        sets.push_back(job.blockers);
    const auto scores = evaluate_many(g, s, sets, eval, er);
    std::ofstream results(out / "results.csv"), blockers(out / "blockers.csv");
    results
        << "seed_set,repeat,training_rng,evaluation_rng,method,sampler,training_paths,eid,eid_ci_lower,eid_ci_upper,training_ms\n";
    blockers << "seed_set,repeat,method,sampler,blockers\n";
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        const auto& j = jobs[i];
        const double value = scores[i];
        const double half = 1.959963984540054 * std::sqrt(value * (N - value) / eval);
        results << std::fixed << std::setprecision(10) << group << ',' << repeat << ',' << tr << ','
                << er << ',' << j.method << ',' << j.sampler << ',' << j.attempts << ',' << value
                << ',' << value - half << ',' << value + half << ',' << j.ms << '\n';
        blockers << group << ',' << repeat << ',' << j.method << ',' << j.sampler << ",\""
                 << join(j.blockers) << "\"\n";
        std::cout << j.method << " EID=" << value << " ms=" << j.ms << std::endl;
    }
    results.close();
    blockers.close();
    if (!results || !blockers)
        throw std::runtime_error("Output write failed");
    std::ofstream done(out / "COMPLETE");
    done << "ok\n";
    done.close();
    if (!done)
        throw std::runtime_error("Cannot write completion marker");
}
} // namespace

int main(int argc, char** argv) {
    try {
        Options args;
        for (int i = 1; i < argc; i += 2) {
            if (i + 1 >= argc || !args.emplace(argv[i], argv[i + 1]).second)
                throw std::runtime_error("Expected unique option-value pairs");
        }
        compare(args);
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << '\n';
        return 1;
    }
}
