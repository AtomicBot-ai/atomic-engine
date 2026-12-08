#pragma once
#include "dflash_tree.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strata::poly {

// Includes the anchor. Only device QSA can roll back more than four rows.
// Keep explicit widths intact so unsupported requests still fail validation.
inline int dflash_window_limit(int requested, bool native, bool device_qsa, int capacity) {
    return requested ? requested : std::min(native && device_qsa ? 8 : 4, capacity);
}

// Counts exclude the anchor. Estimate draft and target costs independently:
// truncating an already generated block only saves verification work.
class DFlashBudget {
    struct Mean {
        double sum = 0, weight = 0;
        void add(double x) {
            sum = .94 * sum + x;
            weight = .94 * weight + 1;
        }
        double value(double prior, double strength) const { return (sum + strength * prior) / (weight + strength); }
    };
    Mean draft_[8], verify_[8], survival_[7], confidence_[8], graft_;
    struct Pending {
        int32_t ids[7]{};
        float prob[7]{};
        int n = 0, at = 0;
    } pending_[7]{};
    unsigned round_ = 0;
    Mean tree_price_, side_expected_, side_actual_, capture_ms_;
    bool tried_[8]{};
    unsigned tree_trials_ = 0, tree_candidates_ = 0;
    double pending_side_ = 0;

    static int bin(float p) { return std::isfinite(p) ? int(std::clamp(p, 0.f, .999f) * 8) : 0; }
    static double cost(const Mean* samples, int n, double base, double slope) {
        // Scale the nearest measured width until the requested width has data.
        int near = 0;
        for (int i = 1; i <= 7; ++i)
            if (samples[i].weight && (!near || std::abs(n - i) < std::abs(n - near))) near = i;
        if (!near) return base + slope * n;
        return samples[near].sum / samples[near].weight * (base + slope * n) / (base + slope * near);
    }
    double ms(int g, int v) const { return cost(draft_, g, .65, .05) + cost(verify_, v, 4.3, 1.15); }

  public:
    int generate(int limit, bool trim_aware = false) const {
        if (round_ < 6 || round_ % 12 == 0) return limit;
        double tokens = 1, reach = 1, best = 0;
        int choice = 1;
        // Predictable streams rarely trim. Keep the ordinary full-width
        // cost estimate there instead of discounting already useful rows.
        trim_aware = trim_aware && survival_[1].value(.64, 4) < .75;
        double verify = cost(verify_, 1, 4.3, 1.15);
        for (int i = 0; i < limit; ++i) {
            reach = std::min(reach, survival_[i].value(std::pow(.8, i + 1), 4));
            tokens += reach;
            // The confidence pass can drop an uncertain suffix after the
            // parallel draft. Discount only incremental verification work.
            // sqrt interpolates between always verifying and perfect pruning.
            if (i && trim_aware) {
                const double extra = cost(verify_, i + 1, 4.3, 1.15) - cost(verify_, i, 4.3, 1.15);
                verify += std::sqrt(reach) * std::max(0., extra);
            }
            const double price = trim_aware ? cost(draft_, i + 1, .65, .05) + verify : ms(i + 1, i + 1);
            const double rate = tokens / price;
            // Keep an extra candidate on near ties. It can still be trimmed.
            if (rate >= .97 * best) choice = i + 1;
            best = std::max(best, rate);
        }
        return choice;
    }
    void remember(const int32_t* ids, const float* p, int n) {
        auto& row = pending_[round_++ % 7];
        row.n = n;
        row.at = 0;
        std::copy_n(ids, n, row.ids);
        std::copy_n(p, n, row.prob);
    }
    // Credit even unverified tails against subsequent emitted IDs. A mismatch
    // ends the prefix, so it supplies no conditional evidence for later rows.
    void emitted(int32_t id) {
        for (auto& row : pending_)
            if (row.at < row.n) {
                int k = row.at++;
                bool hit = row.ids[k] == id;
                confidence_[bin(row.prob[k])].add(hit);
                survival_[k].add(hit);
                if (!hit)
                    while (row.at < row.n)
                        survival_[row.at++].add(0);
            }
    }
    void observe(int g, int v, double draft, double verify, bool recorded) {
        if (!(draft > 0 && verify > 0) || !std::isfinite(draft + verify)) return;
        if (recorded) {
            capture_ms_.add(std::max(0., verify - cost(verify_, v, 4.3, 1.15)));
            return;
        }
        draft_[g].add(draft);
        verify_[v].add(verify);
    }
    // Compare every rooted prefix with the linear plan at the same draft
    // cost. Calibrate optional branches separately from the greedy chain.
    // The estimate counts only nodes on the path that can actually survive.
    int tree_width(const DFlashTree& tree, const float* confidence, const int32_t* greedy,
                   int generated, int linear) {
        ++tree_candidates_;
        const double scale = std::clamp(side_actual_.value(.35, 4) / side_expected_.value(.35, 4), .15, 2.);
        const double price = std::clamp(tree_price_.value(1.04, 3), .7, 2.);
        double chain[8]{1}, linear_tokens = 1;
        for (int i = 1; i <= generated; ++i) {
            const float p = confidence[i - 1];
            chain[i] = chain[i - 1] * confidence_[bin(p)].value(p, 6);
            if (i <= linear) linear_tokens += chain[i];
        }
        const double draft = cost(draft_, generated, .65, .05);
        double best = linear_tokens / ms(generated, linear);
        // Occasionally reprice a close decision as the workload changes.
        if (!tree_trials_ || tree_candidates_ % 12 == 0) best *= .92;
        bool primary[8]{true};
        double common = 1, side = 0;
        int choice = 0;
        for (int i = 1; i < tree.n; ++i) {
            const int depth = tree.depth[i];
            primary[i] = primary[tree.parent[i]] && tree.token[i] == greedy[depth - 1];
            if (primary[i]) common += chain[depth];
            else side += tree.reach[i];
            if (!side) continue;
            const double tokens = std::min(double(i + 1), common + scale * side);
            // The first use of a width records another target graph. Charge
            // part of the observed setup cost until this width has run.
            const double setup = tried_[i] ? 0. : capture_ms_.value(3., 2) / 6.;
            const double rate = tokens / (draft + price * cost(verify_, i, 4.3, 1.15) + setup);
            if (rate > best) {
                best = rate;
                choice = i + 1;
                pending_side_ = side;
            }
        }
        return choice;
    }
    void observed_tree(int generated, int offered, int side_tokens, double draft, double verify, bool recorded) {
        ++tree_trials_;
        tried_[offered] = true;
        side_expected_.add(pending_side_);
        side_actual_.add(side_tokens);
        if (recorded || !(draft > 0 && verify > 0) || !std::isfinite(draft + verify)) return;
        draft_[generated].add(draft);
        tree_price_.add(verify / cost(verify_, offered, 4.3, 1.15));
    }
    unsigned tree_candidates() const { return tree_candidates_; }
    void copied(int offered, int accepted) {
        for (int i = 0; i < offered && i <= accepted; ++i)
            graft_.add(i < accepted);
    }
    struct Plan {
        int neural = 1, extra = 0;
        double rate = 0;
    };
    // A lookup extension competes with the intact neural chain. Charge all
    // generated rows even when the lookup replaces an uncertain suffix.
    Plan plan(const float* p, int generated, int prefix, int extra) const {
        Plan best;
        double reach = 1, tokens = 1;
        for (int i = 0; i < prefix + extra; ++i) {
            const double prob = i < prefix ? confidence_[bin(p[i])].value(p[i], 6) : graft_.value(.8, 6);
            reach *= prob;
            tokens += reach;
            const double rate = tokens / ms(generated, i + 1);
            if (rate > best.rate) best = {std::min(prefix, i + 1), std::max(0, i + 1 - prefix), rate};
        }
        return best;
    }
};
} // namespace strata::poly
