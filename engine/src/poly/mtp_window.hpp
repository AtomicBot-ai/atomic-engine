#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strata::poly {

// One row holds the anchor. Every remaining row must be safe to roll back.
inline int copy_capacity(int window, int safe_rows, std::int64_t remaining) {
    return int(std::max<std::int64_t>(0, std::min<std::int64_t>(remaining, std::min(window, safe_rows) - 1)));
}

// Compare actual verification widths. A deeper proposal earns a token only
// when every preceding proposal matches, even if its own confidence is high.
class MtpWindow {
    struct Sample {
        double rows = 0, ms = 0, rounds = 0;
        std::uint64_t count = 0, last = 0;
    } samples_[5]{};
    struct Acceptance {
        double trials = 0, hits = 0, predicted = 0;
        double mean() const { return (hits + 2) / (trials + 3); }
        double calibrated(double p) const {
            return std::clamp(p * (hits + 4) / (predicted + 4), 0.0, 1.0);
        }
    } acceptance_[3]{};
    std::uint64_t step_ = 0;

    double cost(int w) const {
        const auto& s = samples_[w];
        return s.rounds > 0 ? s.ms / s.rounds : 0;
    }

public:
    double rate(int w) const {
        const auto& s = samples_[w];
        return s.ms > 0 ? 1000 * s.rows / s.ms : 0;
    }

    // Zero lets confidence decide. Occasionally measure an exact legal
    // width so even a chain previously judged too costly can recover.
    int probe(int limit) const {
        if (limit < 2) return 1;
        int oldest = 2;
        for (int w = 1; w <= limit; ++w) {
            const auto& a = samples_[w];
            const auto& b = samples_[oldest];
            if ((a.count < 2 && b.count >= 2) ||
                ((a.count < 2) == (b.count < 2) && a.last < b.last)) oldest = w;
        }
        const auto& s = samples_[oldest];
        return s.count < 2 || step_ - s.last >= 96 ? oldest : 0;
    }

    bool start(bool ready) const {
        return ready || rate(1) <= 1.03 * rate(2);
    }

    // Decide before paying for the next draft. Its confidence is unknown,
    // so use its acceptance conditional on reaching that depth.
    bool extend(int width, const float* p) const {
        double prefix = 1, rows = 1;
        for (int i = 0; i < width - 1; ++i) {
            prefix *= acceptance_[i].calibrated(p[i]);
            rows += prefix;
        }
        const double gain = prefix * acceptance_[width - 1].mean();
        const double current = cost(width);
        const double extra = std::max(0.0, cost(width + 1) - current);
        return gain * current > rows * extra;
    }

    void observe(int width, int committed, const float* p, double ms, bool recorded) {
        if (recorded || !(ms > 0) || !std::isfinite(ms)) return;
        for (auto& s : samples_) {
            s.rows *= 0.97;
            s.ms *= 0.97;
            s.rounds *= 0.97;
        }
        auto& s = samples_[width];
        s.rows += committed;
        s.ms += ms;
        s.rounds += 1;
        ++s.count;
        s.last = ++step_;
        // The first mismatch is a rejection. Later proposals were never
        // independently checked and provide no conditional hit evidence.
        for (int i = 0; i < width - 1 && i < committed; ++i) {
            auto& a = acceptance_[i];
            a.trials = 0.96 * a.trials + 1;
            a.hits = 0.96 * a.hits + (i + 1 < committed);
            a.predicted = 0.96 * a.predicted + p[i];
        }
    }
};

}  // namespace strata::poly
