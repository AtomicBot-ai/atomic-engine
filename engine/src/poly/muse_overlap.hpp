#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strata::poly::muse {

// One instance per window and projection type (including both types in
// a mixed gate/up pair). Only samples from real decode work are used.
class Overlap {
public:
    static constexpr int minimum = 12, maximum = 50;
    static constexpr int batch = 5;
    explicit Overlap(int type) : seed(type == 23 ? 18 : type <= 14 ? 22 : 25), pct(seed), best(seed) {}

    static int rows(int channels, int capacity, int percent) {
        const int prefix = int(int64_t(channels) * percent / 100);
        return std::min(prefix, capacity) / 16 * 16;
    }

    int percent() const { return pct; }
    int initial() const { return seed; }
    int samples() const { return measured; }
    bool sampling() const { return cooldown == 0; }

    bool begin() {
        if (cooldown == 0) return true;
        if (--cooldown == 0) {
            trials = 0;
            best_ms = 0;
        }
        return false;
    }

    void observe(double cpu_ms, double gpu_ms) {
        if (!sampling() || !(cpu_ms > 0 && gpu_ms > 0) ||
            !std::isfinite(cpu_ms) || !std::isfinite(gpu_ms)) return;
        // Solve for equal completion times from the two observed throughputs.
        // Include copies and launches. Test the estimate before accepting it.
        const double cpu = cpu_ms * pct, gpu = gpu_ms * (100 - pct);
        target[used] = 100 * cpu / (cpu + gpu);
        cost[used] = std::max(cpu_ms, gpu_ms);
        ++measured;
        if (++used < batch) return;
        used = 0;
        ++trials;
        std::sort(cost, cost + batch);
        std::sort(target, target + batch);
        const double ms = cost[batch / 2];
        int next = std::clamp(int(target[batch / 2] + 0.5), minimum, maximum);
        if (!best_ms || ms < best_ms * 0.99) {
            best_ms = ms;
            best = pct;
            next = std::clamp(next, pct - 12, pct + 12);
        } else {
            // Fixed overhead and memory contention can make the linear
            // estimate overshoot. Try the midpoint once, then roll back.
            next = trials == 2 ? (best + pct) / 2 : best;
        }
        if (trials >= 4 || std::abs(next - pct) < 2 || (next == best && best != pct)) {
            pct = best;
            cooldown = 256;
        } else {
            pct = next;
        }
    }

private:
    int seed, pct, best;
    int measured = 0, trials = 0, used = 0, cooldown = 0;
    double best_ms = 0, cost[batch]{}, target[batch]{};
};

} // namespace strata::poly::muse
