#pragma once

#include <cmath>

namespace strata::poly {

// One Gufo call proposes the whole block. Compare elapsed time per
// committed token at each actual width, including verification and keep.
// Counts here exclude the anchor. The caller supplies the rollback limit.
class DFlashWindow {
    struct Sample {
        double ms = 0, tokens = 0, weight = 0;
        int rounds = 0, last = 0;
        double cost() const { return ms / tokens; }
    } sample_[4]{};
    int step_ = 0;

public:
    int choose(int limit) const {
        const auto& wide = sample_[limit];
        if (limit == 1 || wide.rounds < 2 || step_ - wide.last >= 12) return limit;

        // Boundary-limited rounds often supply narrower timings for free.
        // Only pay for a missing sample if the wide block regularly wastes rows.
        int best = limit;
        for (int n = limit - 1; n >= 1; --n) {
            const auto& s = sample_[n];
            if (s.rounds < 2) {
                if (wide.rounds >= 5 && wide.tokens / (1 + limit) < 0.65 * wide.weight)
                    return n;
                continue;
            }
            // Prefer a wider block on near ties. Shortening can also reduce
            // the next legal window at a four-row QSA boundary.
            if (s.cost() < 0.92 * sample_[best].cost()) best = n;
        }
        return best;
    }

    void observe(int offered, int accepted, double ms, bool recorded) {
        if (recorded || !(ms > 0) || !std::isfinite(ms)) return;
        auto& s = sample_[offered];
        s.ms = decay * s.ms + ms;
        s.tokens = decay * s.tokens + 1 + accepted;
        s.weight = decay * s.weight + 1;
        ++s.rounds;
        s.last = ++step_;
    }

private:
    static constexpr double decay = 0.875;
};

} // namespace strata::poly
