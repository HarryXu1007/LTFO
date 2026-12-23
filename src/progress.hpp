#pragma once
#include <sstream>
// Check time only every 100k samples; print at most once per 10 seconds.
struct Progress {
    std::string label;
    std::uint64_t total;
    Clock::time_point begin = Clock::now(), last = begin;
    Progress(std::string name, std::uint64_t n) : label(std::move(name)), total(n) {}
    void update(std::uint64_t done, bool force = false) {
        if (!force && done % 100000 != 0)
            return;
        auto now = Clock::now();
        if (!force && std::chrono::duration<double>(now - last).count() < 10)
            return;
        last = now;
        double sec = std::chrono::duration<double>(now - begin).count();
        std::ostringstream msg;
        msg << std::fixed << std::setprecision(1) << "[progress] " << label << " " << done << "/"
            << total << " (" << (100.0 * done / total) << "%) elapsed=" << sec << "s";
        if (done)
            msg << " estimated_remaining=" << sec * (total - done) / done
                << "s estimated_total=" << sec * total / done << "s";
        std::cout << msg.str() << std::endl;
    }
};
