#include "ablation.hpp"
#include "sampling.hpp"
#include <array>
#include <limits>
#include <map>

namespace {
double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::uint64_t parse_count(const std::string& text) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Expected a positive integer: " + text);
    auto value = std::stoull(text);
    if (!value || value > std::uint64_t(std::numeric_limits<std::int64_t>::max()))
        throw std::runtime_error("Integer out of range");
    return value;
}

struct SelectedScore {
    std::string method;
    int rank, node, raw_count, owned_count;
};
} // namespace

int main(int argc, char** argv) {
    try {
        const std::vector<std::string> known{
            "--graph",      "--seeds",         "--output",        "--budget", "--group",
            "--repeat",     "--pilot-train",   "--pilot-eval",    "--eval",   "--eta",
            "--beta-pilot", "--beta-sampling", "--training-paths"};
        std::map<std::string, std::string> args;
        for (int i = 1; i < argc; i += 2) {
            if (i + 1 >= argc || args.count(argv[i]) ||
                std::find(known.begin(), known.end(), argv[i]) == known.end())
                throw std::runtime_error("Unknown/duplicate option or missing value");
            args[argv[i]] = argv[i + 1];
        }
        auto get = [&](const std::string& key, const std::string& fallback = "") {
            return args.count(key) ? args.at(key) : fallback;
        };
        auto count = [&](const std::string& key, const std::string& fallback) {
            return parse_count(get(key, fallback));
        };
        auto small = [&](const std::string& key, const std::string& fallback) {
            auto value = count(key, fallback);
            if (value > 2147483646ULL)
                throw std::runtime_error("Integer too large: " + key);
            return static_cast<int>(value);
        };
        const int budget = small("--budget", "100");
        const int group = small("--group", "1"), repeat = small("--repeat", "1");
        if (group > 999 || repeat > 100)
            throw std::runtime_error("Group/repeat out of range");
        const auto pilot_train = count("--pilot-train", "20000");
        const auto pilot_eval = count("--pilot-eval", "50000");
        const auto eval = count("--eval", "5000000");
        const double eta = std::stod(get("--eta", "0.1"));
        const double beta0 = std::stod(get("--beta-pilot", "0.05"));
        const double beta = std::stod(get("--beta-sampling", "0.05"));
        if (!(eta > 0 && eta < 1 && beta0 > 0 && beta0 < 1 && beta > 0 && beta < 1))
            throw std::runtime_error("Invalid concentration parameters");

        const std::filesystem::path output = get("--output");
        if (output.empty() || std::filesystem::exists(output))
            throw std::runtime_error("Output missing or already exists");
        std::cout << "[stage] reading graph and saved seeds" << std::endl;
        const auto graph = read_graph(get("--graph"));
        std::ifstream seed_file(get("--seeds"));
        if (!seed_file)
            throw std::runtime_error("Cannot open saved seeds");
        std::vector<int> seeds;
        int node;
        while (seed_file >> node)
            seeds.push_back(node);
        if (!seed_file.eof())
            throw std::runtime_error("Malformed seed file");
        std::sort(seeds.begin(), seeds.end());
        if (seeds.empty() || seeds.front() < 0 || seeds.back() >= graph.n ||
            std::adjacent_find(seeds.begin(), seeds.end()) != seeds.end() ||
            budget > graph.n - static_cast<int>(seeds.size()))
            throw std::runtime_error("Invalid seeds or blocker budget");
        const double N = graph.n - seeds.size();
        if (!std::filesystem::create_directories(output))
            throw std::runtime_error("Output claimed by another task");
        std::ofstream config(output / "CONFIG.txt"), calibration(output / "calibration.csv");
        if (!config || !calibration)
            throw std::runtime_error("Cannot create output files");
        config << std::setprecision(17) << "compiler=" << __VERSION__ << "\nn=" << graph.n
               << "\nm=" << graph.m << "\nseeds=" << join(seeds) << '\n';
        for (const auto& entry : args)
            config << entry.first << '=' << entry.second << '\n';
        config
            << "One exact shared path pool/index for both selectors. No NGrd/FGrd training.\n"
            << "RawScore: raw count descending, node ID ascending.\n"
            << "LTFO: unchanged ownership rule; ownership ties use raw count then node ID.\n"
            << "Both selection timers include the same coverage_of diagnostic.\n"
            << "training_ms=full sampling_ms+index_ms+selection_ms+selector_cleanup_ms+cleanup_ms\n"
            << "Shared pool/index cost is charged IN FULL to EACH method, not divided.\n"
            << "Training excludes graph read, pilot, evaluation, score diagnostics and output.\n"
            << "Process elapsed time differs from the sum of charged method training times.\n";
        config.flush();

        std::cout << "[stage] shared pilot calibration" << std::endl;
        auto start = Clock::now();
        std::vector<int> pilot_blockers;
        {
            std::mt19937_64 rng(101000ULL + group);
            auto paths = compact_paths(graph, seeds, pilot_train, rng);
            auto index = build_index(graph.n, paths);
            pilot_blockers = ltfo(graph, seeds, paths, index, budget).blockers;
        }
        const double pilot_eid =
            evaluate_many(graph, seeds, {pilot_blockers}, pilot_eval, 202000ULL + group)[0];
        const auto hits = std::llround(pilot_eid * pilot_eval / N);
        const double L =
            N / pilot_eval * std::max(0.0, hits - std::sqrt(2.0 * hits * std::log(1.0 / beta0)));
        if (L <= 0)
            throw std::runtime_error("Zero pilot lower bound; increase pilot under a NEW run name");
        const double bound = (2 + 2 * eta / 3) * N / (eta * eta * L) * std::log(2 * N / beta);
        if (!std::isfinite(bound) || bound < 1 ||
            bound > double(std::numeric_limits<std::int64_t>::max() / 2))
            throw std::runtime_error("Theoretical sampling count overflow");
        const auto theoretical_Q = static_cast<std::uint64_t>(std::ceil(bound));
        const auto Q =
            args.count("--training-paths") ? count("--training-paths", "1") : theoretical_Q;
        const double pilot_ms = elapsed_ms(start);
        const std::uint64_t tr = (group == 1 ? 303001ULL : 303000ULL + 100ULL * group) + repeat - 1;
        const std::uint64_t er = (group == 1 ? 404001ULL : 404000ULL + 100ULL * group) + repeat - 1;
        calibration
            << std::setprecision(17)
            << "seed_set,pilot_train_rng,pilot_validate_rng,pilot_eid,pilot_hits,L,theoretical_Q,training_paths,pilot_ms,seeds,pilot_blockers\n"
            << group << ',' << 101000ULL + group << ',' << 202000ULL + group << ',' << pilot_eid
            << ',' << hits << ',' << L << ',' << theoretical_Q << ',' << Q << ',' << pilot_ms
            << ",\"" << join(seeds) << "\",\"" << join(pilot_blockers) << "\"\n";
        calibration.flush();
        config << "actual_training_paths=" << Q << "\ntheoretical_Q=" << theoretical_Q
               << "\nbudget_mode="
               << (args.count("--training-paths") ? "explicit_override" : "theoretical_Q") << '\n';
        config.flush();
        std::cout << "[stage] group=" << group << " repeat=" << repeat << " L=" << L << " Q=" << Q
                  << " shared training pool" << std::endl;

        start = Clock::now();
        std::mt19937_64 rng(tr);
        auto paths = compact_paths(graph, seeds, Q, rng);
        const double sampling_ms = elapsed_ms(start);
        std::uint64_t occurrences = 0;
        for (const auto& path : paths)
            occurrences += path.nodes.size();
        const auto valid = paths.size();
        start = Clock::now();
        auto index = build_index(graph.n, paths);
        const double index_ms = elapsed_ms(start);
        std::array<SelectionResult, 2> selected;
        std::array<double, 2> selection_ms{}, selector_cleanup_ms{};
        const std::array<std::string, 2> names{{"RawScore", "LTFO"}};
        auto select = [&](int k) {
            std::cout << "[stage] selector=" << names[k] << " group=" << group
                      << " repeat=" << repeat << std::endl;
            auto timer = Clock::now();
            selected[k] = k == 0 ? raw_score_top_b(graph, seeds, paths, index, budget)
                                 : ltfo(graph, seeds, paths, index, budget);
            selection_ms[k] = elapsed_ms(timer);
        };
        const bool raw_first = (group + repeat) % 2 == 0;
        if (raw_first) {
            select(0);
            select(1);
        } else {
            select(1);
            select(0);
        }

        std::vector<std::vector<int>> blockers{selected[0].blockers, selected[1].blockers};
        std::array<int, 2> covered{
            {selected[0].covered_training_paths, selected[1].covered_training_paths}};
        std::array<std::uint64_t, 2> summed_counts{};
        std::vector<SelectedScore> scores;
        int overlap = 0;
        std::vector<char> raw_selected(graph.n, false);
        for (int v : blockers[0])
            raw_selected[v] = true;
        for (int v : blockers[1])
            if (raw_selected[v])
                ++overlap;
        for (int k = 0; k < 2; ++k) {
            for (int rank = 0; rank < budget; ++rank) {
                int v = blockers[k][rank];
                summed_counts[k] += selected[k].raw_score[v];
                scores.push_back({names[k], rank + 1, v, selected[k].raw_score[v],
                                  selected[1].ownership_score[v]});
            }
        }
        for (int k = 0; k < 2; ++k) {
            start = Clock::now();
            selected[k] = SelectionResult{};
            selector_cleanup_ms[k] = elapsed_ms(start);
        }
        start = Clock::now();
        std::vector<PathSample>().swap(paths);
        std::vector<std::vector<int>>().swap(index);
        const double cleanup_ms = elapsed_ms(start);
        std::array<double, 2> training_ms{};
        for (int k = 0; k < 2; ++k)
            training_ms[k] =
                sampling_ms + index_ms + selection_ms[k] + selector_cleanup_ms[k] + cleanup_ms;

        std::ofstream bs(output / "blockers.csv"), score_file(output / "selected_scores.csv");
        if (!bs || !score_file)
            throw std::runtime_error("Cannot write selected blockers");
        bs << "seed_set,repeat,method,blockers\n";
        for (int k = 0; k < 2; ++k)
            bs << group << ',' << repeat << ',' << names[k] << ",\"" << join(blockers[k]) << "\"\n";
        score_file << "method,rank,node,raw_path_count,ltfo_owned_path_count\n";
        for (const auto& s : scores)
            score_file << s.method << ',' << s.rank << ',' << s.node << ',' << s.raw_count << ','
                       << s.owned_count << '\n';
        bs.flush();
        score_file.flush();
        if (!bs || !score_file)
            throw std::runtime_error("Blocker output failed");

        std::cout << "[stage] common independent EID evaluation" << std::endl;
        const auto eid = evaluate_many(graph, seeds, blockers, eval, er);
        std::ofstream result(output / "results.csv"), diagnostics(output / "diagnostics.csv");
        if (!result || !diagnostics)
            throw std::runtime_error("Cannot write results");
        result
            << std::fixed << std::setprecision(10)
            << "seed_set,repeat,training_rng,evaluation_rng,method,training_paths,valid_training_paths,path_node_occurrences,covered_training_paths,eid,eid_ci_lower,eid_ci_upper,sampling_ms,index_ms,selection_ms,selector_cleanup_ms,cleanup_ms,training_ms\n";
        for (int k = 0; k < 2; ++k) {
            const double h = 1.959963984540054 * std::sqrt(eid[k] * (N - eid[k]) / eval);
            result << group << ',' << repeat << ',' << tr << ',' << er << ',' << names[k] << ','
                   << Q << ',' << valid << ',' << occurrences << ',' << covered[k] << ',' << eid[k]
                   << ',' << eid[k] - h << ',' << eid[k] + h << ',' << sampling_ms << ','
                   << index_ms << ',' << selection_ms[k] << ',' << selector_cleanup_ms[k] << ','
                   << cleanup_ms << ',' << training_ms[k] << '\n';
        }
        const double kappa =
            eid[0] > 0 ? (eid[0] - eid[1]) / eid[0] : std::numeric_limits<double>::quiet_NaN();
        diagnostics
            << std::setprecision(17)
            << "seed_set,repeat,blocker_overlap_count,blocker_overlap_fraction,raw_covered_paths,ltfo_covered_paths,raw_duplicate_credits,ltfo_duplicate_credits,ltfo_advantage_eid,kappa_vs_raw,selector_order\n"
            << group << ',' << repeat << ',' << overlap << ',' << double(overlap) / budget << ','
            << covered[0] << ',' << covered[1] << ',' << summed_counts[0] - covered[0] << ','
            << summed_counts[1] - covered[1] << ',' << eid[1] - eid[0] << ',' << kappa << ','
            << (raw_first ? "RawScore_first" : "LTFO_first") << '\n';
        result.close();
        diagnostics.close();
        config.close();
        calibration.close();
        if (!result || !diagnostics || !config || !calibration)
            throw std::runtime_error("Output write failed");
        std::ofstream complete(output / "COMPLETE");
        complete << "ok\n";
        complete.close();
        if (!complete)
            throw std::runtime_error("Cannot write COMPLETE");
        std::cout << "[done] RawScore EID=" << eid[0] << " LTFO EID=" << eid[1]
                  << " kappa_vs_raw=" << kappa << " overlap=" << overlap << '/' << budget
                  << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
