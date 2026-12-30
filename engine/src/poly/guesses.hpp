// src/poly/guesses.hpp - a round's guesses from the draft block: whether it is asked, and how many join the window.
//
// A round feeds the token the model wrote and, when they pay, guesses at what follows it (Engine::window).  The
// block guesses, each guess from the one before.  A guess joins the window while the window is then expected to
// write more tokens a millisecond.  The chance that the guesses up to it are all right is the product of the
// block's own, and what a token more costs is what the rounds so far have measured: what a round takes, by the
// tokens of its window, and what asking the block takes.
//
// A length the rule gives up is not run, and a block that is not asked takes no time, so a time that once stopped
// the guesses was never measured again: one slow stretch ended the guessing for the rest of an answer.  The
// stretch can be a busy machine, or the first answer after a start, when the model's pages still come from the
// disk.  So a time older than kFresh rounds is not believed.  Until its length is run again a token more counts
// as the policy counts one it has not seen, and asking as free, and the time measured then stands as it is.  A
// round among fresh ones counts for twice the time before it at most, so one stall moves a time by a tenth.
//
// Nothing here knows the model or the engine.
#pragma once

#include "strata/spec/draft_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata::poly {

/// Drafter family whose cumulative acceptance bin table is queried (Basalt c30aefe1).
/// MTP and DFlash2 keep separate calibration tables so MTP's conservative RAM-spill tuning never slows DFlash2
/// and DFlash2's higher-acceptance bins never over-draft MTP chains.
enum class DraftCumTable : int {
    Mtp,
    Dflash2,
};

/// Acceptance rate assigned to a draft by its probability bin (Basalt c30aefe1).
inline float draft_cum_acc(DraftCumTable t, float p) noexcept {
    if (t == DraftCumTable::Dflash2)
        return p < 0.30f ? 0.12f : p < 0.50f ? 0.32f : p < 0.70f ? 0.50f : p < 0.80f ? 0.64f
             : p < 0.90f ? 0.75f : p < 0.95f ? 0.85f : p < 0.99f ? 0.93f : 0.99f;
    return p < 0.30f ? 0.12f : p < 0.50f ? 0.26f : p < 0.70f ? 0.43f : p < 0.80f ? 0.51f
         : p < 0.90f ? 0.59f : p < 0.95f ? 0.66f : p < 0.99f ? 0.79f : 0.96f;
}

/// Whether draft `j` stays in the window under the cumulative acceptance rule:
/// prod_{i <= j} draft_cum_acc(t, probs[i]) >= th.
inline bool draft_keep(DraftCumTable t, const float* probs, int j, float th) noexcept {
    float c = 1.0f;
    for (int i = 0; i <= j; ++i) c *= draft_cum_acc(t, probs[i]);
    return c >= th;
}

/// Per-request adaptive cumulative confidence threshold (Basalt c30aefe1).
/// Starts at `base = 0.35 * cpu_scale * user_scale` and relaxes linearly toward `lo = 0.25 * cpu_scale * user_scale`
/// when observed acceptance beats the bin table's prediction (ratio in [0.9, 1.1]).
struct DraftCumAdapt {
    static constexpr float kBase0 = 0.35f;
    static constexpr float kLo0 = 0.25f;

    DraftCumTable table = DraftCumTable::Mtp;
    float cpu_scale = 1.0f;    ///< [1.0, 1.5]: higher when routed experts spill to CPU RAM
    float user_scale = 1.0f;   ///< optional STRATA_POLY_MTP_CUM_SCALE multiplier
    float base = kBase0;
    float lo = kLo0;
    double obs = 0.0, exp = 0.0;
    float cur = kBase0;

    explicit DraftCumAdapt(DraftCumTable t = DraftCumTable::Mtp) noexcept : table(t) { recompute_bounds(); }

    void set_scales(float cpu_s, float user_s = 1.0f) noexcept {
        cpu_scale = std::clamp(cpu_s, 1.0f, 1.5f);
        user_scale = (std::isfinite(user_s) && user_s > 0.0f) ? user_s : 1.0f;
        recompute_bounds();
        reset();
    }

    void reset() noexcept {
        obs = 0.0;
        exp = 0.0;
        cur = base;
    }

    float th() const noexcept { return cur; }
    bool keep(const float* probs, int j) const noexcept { return draft_keep(table, probs, j, cur); }

    void observe(const float* probs, int n, int acc) noexcept {
        if (n <= 0) return;
        double c = 1.0, e = 0.0;
        for (int j = 0; j < n; ++j) {
            c *= (double) draft_cum_acc(table, probs[j]);
            e += c;
        }
        observe_expected(e, acc);
    }

    void observe_expected(double e, int acc) noexcept {
        constexpr double kDecay = 0.97, kRlo = 0.9, kRhi = 1.1;
        obs = obs * kDecay + (double) acc;
        exp = exp * kDecay + e;
        if (exp < 0.5) return;
        const double t = std::clamp((obs / exp - kRlo) / (kRhi - kRlo), 0.0, 1.0);
        cur = base + (float) t * (std::min(lo, base) - base);
    }

private:
    void recompute_bounds() noexcept {
        base = kBase0 * cpu_scale * user_scale;
        lo = kLo0 * cpu_scale * user_scale;
        cur = base;
    }
};

// Whether asking the block pays at all.  A guess costs a run of the block before it is known to be worth a
// window, and a window costs more the less its layers' matrices like several tokens at once, so with some
// models, or with most experts on the CPU, an answer is written faster without the block.  The tokens a
// millisecond of the rounds that asked it and of the rounds that did not are compared, and the side that is
// behind still gets a round now and then, so that it stays measured; its few rounds each count for more, so
// that both sides remember about as long a stretch of the answer.  How often depends on what the round
// costs.  The block behind is asked every 8th round: that costs little, and a stretch of text it guesses
// badly ends.  A round without the block costs the most where the block is far ahead: every 96th when it is
// more than a tenth ahead, else every 24th.  The block's first rounds are not counted: its windows are short
// until the policy has seen some.
struct Gate {
    static constexpr int kLearnRounds = 24;
    double tokens[2] = {}, ms[2] = {};   // [asked]: sums that forget
    int seen[2] = {};
    long long rounds = 0;
    bool pays = true;

    bool ask() {
        ++rounds;
        if (seen[1] < kLearnRounds) return true;
        if (seen[0] < 2) return false;
        const double with = tokens[1] * ms[0], without = tokens[0] * ms[1];   // the two rates, over one divisor
        pays = pays ? with >= 0.90 * without : with >= without;
        return rounds % (!pays ? 4 : with > 1.05 * without ? 96 : 32) == 0 ? !pays : pays;
    }
    void saw(bool asked, int n, double round_ms) {
        if (++seen[asked] <= 8 && asked) return;
        const double keep = asked == pays ? 0.97 : 0.7;
        tokens[asked] = tokens[asked] * keep + n;
        ms[asked] = ms[asked] * keep + round_ms;
    }
};

class Guesses {
public:
    static constexpr int kFresh = 32;             ///< the rounds for which a time is believed
    /// A token more, of a token alone, where it is not measured: the step of the policy's shape (draft_policy.cpp).
    static constexpr double kUnmeasured = 0.35;

    Gate gate;

    enum class MtpPrice { Default, Fixed, Measured };
    static MtpPrice mtp_price(const char* mode, bool automatic) {
        if (!mode) return automatic ? MtpPrice::Measured : MtpPrice::Default;
        if (std::strcmp(mode, "1") == 0) return MtpPrice::Fixed;
        return std::strcmp(mode, "auto") == 0 ? MtpPrice::Measured : MtpPrice::Default;
    }

    /// A round begins.  `blocks`: the block may be asked in it.  `at_once`: the first draft call makes the whole
    /// block's guesses and the later ones only read them.  Returns whether it is asked at all.
    bool begin(bool blocks, const spec::DraftPolicy& policy, bool at_once = false, bool measure_mtp = false) {
        ++round_;
        blocks_ = blocks;
        at_once_ = at_once;
        fixed_ = policy.fixed();
        measure_mtp_ = measure_mtp && !fixed_ && !at_once_;
        asked_ = 0;
        round_ask_ms_ = 0.0;
        prev_ask_ms_ = ask_ms_;
        prev_asked_at_ = asked_at_;
        sure_ = tokens_ = 1.0;
        mtp_cum_ = 1.0f;
        last_n_ = 0;
        one_ = (!fixed_ && at_[1]) ? ms_[1] : policy.cost_ms(1);   // a token alone is the measure, old or not
        return blocks && (fixed_ || gate.ask());
    }

    /// Whether the block is asked for a guess more, the window having n of them.
    bool wants(int n) {
        const int to = n + 2;   // the window's tokens with this guess
        more_ = (!fixed_ && knows(to)) ? std::clamp((ms_[to] - round_ms(to - 1)) / one_, 0.2, 0.8) : kUnmeasured;
        // asking takes time too: not when a guess the block were sure of would not pay for it (with at_once, only
        // the first call runs the block; later guesses are already computed)
        const double ask = (!fixed_ && measured_ && fresh(asked_at_) && (!at_once_ || n == 0)) ? ask_ms_ : 0.0;
        return sure_ * round_ms(to - 1) > tokens_ * (more_ * one_ + ask);
    }

    /// The block's guess after n others, right with probability p; asking took `ms`.  Returns whether it joins
    /// the window.
    bool takes(int n, double p, double ms) {
        round_ask_ms_ += ms;
        if (!fixed_) {
            if (ms > 0.0 && (!at_once_ || n == 0)) {
                ask_ms_ = fresh(asked_at_) ? ask_ms_ + 0.1 * (std::min(ms, 2.0 * ask_ms_) - ask_ms_) : ms;
                asked_at_ = round_;
            } else if (ms == 0.0 && asked_at_) {
                asked_at_ = round_;
            }
        }
        ++asked_;
        sure_ *= p;
        if (sure_ * round_ms(n + 1) <= tokens_ * more_ * one_) return false;
        tokens_ += sure_;
        return true;
    }

    // Auto calibrates relative costs for one layout and context range. Keep
    // them separate from the absolute millisecond budget of manual split windows.
    struct BlockPricing {
        double spill = 0., slope = 0., confidence = 0.;
        std::array<double, 8> prices{};
    };

    // A request owns this state. Draft confidence is conditional on the
    // preceding guesses matching. Never train on rows after a mismatch.
    struct TextCalibration {
        struct Error {
            double sum=0., count=0.;
            void fade(double keep) { sum*=keep; count*=keep; }
            void add(double residual) { sum+=residual; count+=1.; }
            double mean() const { return sum/(count+4.); }
        };
        // The second half of an eight-row block uses a different prior.
        // Train it separately so a miss deep in the block cannot suppress
        // a reliable short prefix on the next round.
        struct Depth {
            Error recent;
            std::array<Error,3> bins{};
        };
        std::array<Depth,2> depth{};
        unsigned checked=0, matched=0, extra=0, extra_hits=0, wider=0, shorter=0;
        static int bin(double p) { return p<.5 ? 0 : p<.85 ? 1 : 2; }
        static double base(float p, int i) {
            if (!std::isfinite(p)) return 0.;
            double q=std::clamp(double(p),0.,1.);
            if (i>=3) q=std::min(q,double(draft_cum_acc(DraftCumTable::Dflash2,p)));
            return q;
        }
        double probability(float p, int i) const {
            const double q=base(p,i);
            const auto& d=depth[i>=3];
            const double correction=std::clamp(.5*(d.recent.mean()+d.bins[bin(q)].mean()),-.22,.22);
            // Correct ambiguous proposals most. Preserve very confident
            // and very unlikely tokens even across an abrupt topic change.
            return std::clamp(q+4.*q*(1.-q)*correction,0.,.995);
        }
        void observe(const float* p, int available, int sent, int right, bool next_matches) {
            if (!p || right < 0 || sent < right || sent > available || available <= 0) return;
            // After a complete match the target already picked the next
            // token. This labels one more proposal at no verification cost,
            // including when the selected window contained just the anchor.
            const bool bonus=right==sent && sent<available;
            const int tested=std::min(sent,right+1)+int(bonus);
            extra+=bonus;
            extra_hits+=bonus && next_matches;
            for (auto& d : depth)
                for (auto& b : d.bins) b.fade(.875);
            for (int i=0;i<tested;++i) {
                const bool hit=i<right || (bonus && i==sent && next_matches);
                const double q=base(p[i],i);
                const double error=double(hit)-q;
                auto& d=depth[i>=3];
                d.recent.fade(.875);
                d.recent.add(error);
                d.bins[bin(q)].add(error);
                ++checked;
                matched+=hit;
            }
        }
    };

    /// AngelSpec D-cut: given an at-once block drafter's n draft probabilities p[0..n-1] (computed in `ask_ms` ms, or
    /// 0 when fused into the prior verify pass), choose the verification depth k in [0, n] maximizing expected
    /// tokens / ms using online per-position confidence calibration and measured verify latencies.
    // A nonzero base_rows restricts D-cut to the short window (anchor included). A negative
    // extend_p disables growth. Longer candidates come from the same draft already computed.
    int choose_block(const float* p, int n, double ask_ms, int base_rows = 0, double extend_p = -1.0,
                     const BlockPricing* pricing = nullptr, TextCalibration* text = nullptr, bool full_block = false) {
        n = std::clamp(n, 0, kMaxD);
        round_ask_ms_ += ask_ms;
        if (!fixed_) {
            if (ask_ms > 0.0) {
                ask_ms_ = fresh(asked_at_) ? ask_ms_ + 0.1 * (std::min(ask_ms, 2.0 * ask_ms_) - ask_ms_) : ask_ms;
                asked_at_ = round_;
            } else if (asked_at_) {
                asked_at_ = round_;   // keep measured draft cost fresh across consecutive fused single-sync rounds
            }
        }
        asked_ = n;
        for (int i = 0; i < n; ++i) last_p_[i] = p[i];
        last_n_ = n;
        if (n <= 0) return 0;
        static const bool force_max = [] {
            const char* v = std::getenv("STRATA_POLY_DCUT_FORCE_MAX");
            return v && v[0] == '1';
        }();
        const int base = base_rows > 0 ? std::min(n, base_rows - 1) : n;
        if (force_max || full_block) return base;

        // A wide cold-cache sample can block the same width for most of a short answer.
        // In split mode, relearn idle multi-row prices after eight rounds. Preserve the
        // single-row reference and the probability calibration across cache warm-up.
        if (base_rows > 0 && extend_p >= 0.0 && !fixed_) {
            for (int t = 2; t <= spec::DraftPolicy::kMaxT; ++t)
                if (round_ - at_[t] > 8) at_[t] = 0;
        }

        // Estimate marginal verify cost per extra token from fresh measured latencies
        const double step = fixed_ ? (0.25 * one_) : estimate_step_ms(base + 1);
        const double ask_base = (!fixed_ && fresh(asked_at_)) ? ask_ms_ : 0.0;
        // Partial GPU residency: page faults and CPU expert misses can make a
        // wide verify appear cheaper than every shorter prefix. Fit a shared
        // marginal cost instead. Only relative cost matters to the argmax.
        const double spill = pricing ? pricing->spill : 0.;
        double slope = pricing && !fixed_ ? block_slope(n, spill) : 0.;
        if (pricing && slope > 0. && pricing->confidence > 0.)
            slope += pricing->confidence * (pricing->slope - slope);
        auto cost_for = [&](int t) -> double {
            if (slope > 0.) return 1. + slope * (t - 1);
            if (t <= 1) return ask_base + one_;
            if (!fixed_ && knows(t)) return ask_base + ms_[t];
            if (fixed_) return ask_base + one_ + step * double(t - 1);
            // Interpolate if bracketed by two fresh measurements, else extrapolate with measured marginal slope
            int lo = -1, hi = -1;
            for (int j = t - 1; j >= 1; --j)
                if (j == 1 || knows(j)) {
                    lo = j;
                    break;
                }
            for (int j = t + 1; j <= spec::DraftPolicy::kMaxT; ++j)
                if (knows(j)) {
                    hi = j;
                    break;
                }
            if (lo >= 1 && hi > lo) {
                const double vlo = lo == 1 ? one_ : ms_[lo];
                const double vhi = ms_[hi];
                return ask_base + vlo + (vhi - vlo) * double(t - lo) / double(hi - lo);
            }
            if (lo >= 1) {
                const double vlo = lo == 1 ? one_ : ms_[lo];
                return ask_base + vlo + step * double(t - lo);
            }
            return ask_base + one_ + step * double(t - 1);
        };

        // A single-token pass can cost more than the fitted intercept.
        // Price it from the same history as the longer windows.
        const double anchor = text && pricing && slope > 0. && pricing->prices[0] > 0.
                            ? 1. + pricing->confidence * (pricing->prices[0] - 1.) : 1.;
        const double anchor_rate = 1.0 / std::max(1e-6, cost_for(1)) / anchor;
        // Score the raw and corrected prefixes independently. Either one
        // can cross the split-window threshold before the other.
        const auto choose_depth = [&](bool raw) {
            int best_k = 0;
            double best_rate = anchor_rate;
            double joint = 1.0;
            double exp_tok = 1.0;
            double best_tokens = exp_tok;
            for (int k = 1; k <= n; ++k) {
                const bool extra = k > base;
                if (extra && (!best_k || extend_p < 0.)) break;
                double pk;
                if (text) {
                    pk = raw ? std::min(.995, TextCalibration::base(p[k-1], k-1))
                             : text->probability(p[k-1], k-1);
                } else {
                    double prob = p[k-1];
                    if (slope > 0. && k >= (spill > 0. ? 2 : 4))
                        prob = std::min(prob, double(draft_cum_acc(DraftCumTable::Dflash2, p[k-1])));
                    pk = std::clamp(prob * cal(k - 1), 0.0, 0.995);
                }
                joint *= pk;
                if (extra && !(joint >= extend_p)) break;
                exp_tok += joint;
                if (extra && !pricing) {
                    // In manual mode keep the existing 100 token/s budget. Require
                    // measured endpoints to jump over an unprofitable width.
                    if (!fixed_ && knows(best_k + 1) && knows(k + 1)) {
                        if (ms_[k + 1] - ms_[best_k + 1] >= 10.0 * (exp_tok - best_tokens)) continue;
                    } else if (k > best_k + 1) {
                        continue;
                    }
                    best_k = k;
                    best_tokens = exp_tok;
                    continue;
                }
                // In Auto compare the entire extension using the same fitted
                // cost curve as the shorter prefixes, including per-width prices.
                // Prefer a small set of reusable CUDA graph widths on close
                // decisions, while retaining every width for a clear win.
                const bool uncommon = slope > 0. && n == 7 && k != 1 && k != 3 && k != n;
                // The profile excludes graph capture. Keep the uncommon-shape
                // surcharge until this process has a fresh timing too.
                double factor = uncommon ? 1.05 : 1.;
                if (pricing && slope > 0. && pricing->confidence > 0. && k < int(pricing->prices.size()) &&
                    pricing->prices[k] > 0.) {
                    // Expire a penalty that has prevented a fresh timing of
                    // this width. It still has to win on fitted cost and confidence.
                    const bool stale = pricing->prices[k] > 1. && round_ > kFresh && !knows(k + 1);
                    if (!stale) {
                        const double relative = 1. + pricing->confidence * (pricing->prices[k] - 1.);
                        factor = text && !knows(k + 1) ? factor * relative : relative;
                    }
                }
                const double rate = exp_tok / std::max(1e-6, cost_for(1 + k)) / factor;
                if (rate > best_rate) {
                    best_rate = rate;
                    best_k = k;
                    best_tokens = exp_tok;
                }
            }
            return best_k;
        };
        const int chosen = choose_depth(false);
        if (text) {
            const int raw = choose_depth(true);
            text->wider += chosen > raw;
            text->shorter += chosen < raw;
        }
        return chosen;
    }

    /// Update online per-position acceptance calibration after verifying `sent` draft tokens and accepting `right`.
    void observe_block(int sent, int right) {
        const int tested = std::min({sent, last_n_, right + 1});
        for (int i = 0; i < tested; ++i) {
            const double q = std::clamp(double(last_p_[i]), 0.01, 0.999);
            const double y = i < right ? 1.0 : 0.0;
            pred_sum_[i] = pred_sum_[i] * 0.95 + q;
            acc_sum_[i] = acc_sum_[i] * 0.95 + y;
        }
    }

    bool has_ask_ms() const { return fresh(asked_at_) && ask_ms_ > 0.0; }

    /// Estimated verify window cost (ms) for `t` tokens using live measured latencies + `ask_base` draft cost.
    double estimate_window_ms(int t, double ask_base = -1.0) const {
        const double ab = ask_base >= 0.0 ? ask_base : ((!fixed_ && fresh(asked_at_)) ? ask_ms_ : 0.0);
        if (t <= 1) return ab + one_;
        if (!fixed_ && knows(t)) return ab + ms_[t];
        const double step = fixed_ ? (0.25 * one_) : estimate_step_ms(t);
        if (fixed_) return ab + one_ + step * double(t - 1);
        int lo = -1, hi = -1;
        for (int j = t - 1; j >= 1; --j)
            if (j == 1 || knows(j)) { lo = j; break; }
        for (int j = t + 1; j <= spec::DraftPolicy::kMaxT; ++j)
            if (knows(j)) { hi = j; break; }
        if (lo >= 1 && hi > lo) {
            const double vlo = lo == 1 ? one_ : ms_[lo];
            return ab + vlo + (ms_[hi] - vlo) * double(t - lo) / double(hi - lo);
        }
        if (lo >= 1) return ab + (lo == 1 ? one_ : ms_[lo]) + step * double(t - lo);
        return ab + one_ + step * double(t - 1);
    }

    /// Online calibrated per-position multiplier for depth `d` (0-based draft depth).
    double depth_cal(int d) const { return cal(std::clamp(d, 0, kMaxD - 1)); }

    /// MTP window > 4 cumulative confidence rule (separate DraftCumTable::Mtp bins + per-request adaptive threshold).
    void reset_mtp_request() { mtp_adapt_.reset(); }
    void set_mtp_cpu_scale(float cpu_scale) {
        float user_scale = 1.0f;
        if (const char* e = std::getenv("STRATA_POLY_MTP_CUM_SCALE"); e && *e) {
            const float v = std::strtof(e, nullptr);
            if (std::isfinite(v) && v > 0.0f) user_scale = v;
        }
        mtp_adapt_.set_scales(cpu_scale, user_scale);
    }
    float mtp_threshold() const { return mtp_adapt_.th(); }

    // Request-local prices for the second and third serial drafts in a four-row window.
    // A confidence cut still costs a draft call, but no target row. A target mismatch
    // before this position says nothing about the conditional accuracy of this draft.
    struct MtpTail {
        static constexpr unsigned kProbeEvery = 8;
        struct Depth {
            double calls = 0., sent = 0., reached = 0., hits = 0.;
            unsigned vetoes = 0;
            unsigned skipped() const { return vetoes - vetoes / kProbeEvery; }
        };
        std::array<Depth, 3> depth{};

        void observe(int calls, int sent, int right) {
            for (int i = 1; i < calls && i < int(depth.size()); ++i) {
                auto& d = depth[i];
                constexpr double keep = 0.875;
                d.calls = keep * d.calls + 1.;
                d.sent = keep * d.sent + (i < sent);
                d.reached = keep * d.reached + (i < sent && i <= right);
                d.hits = keep * d.hits + (i < right);
            }
        }
    };

    /// Whether asking the MTP block for draft `n` pays under BOTH the separate MTP cumulative confidence policy
    /// (`DraftCumTable::Mtp`, Basalt c30aefe1) AND measured per-round cost-aware rate maximization (`Guesses`).
    bool mtp_wants(int n, MtpTail* tail = nullptr) {
        if (n <= 0) return true;
        if (mtp_cum_ * draft_cum_acc(DraftCumTable::Mtp, 1.0f) < mtp_adapt_.th()) return false;
        if (fixed_ || !measured_) return true;
        const int to = n + 2;
        if (measure_mtp_) {
            const double best = mtp_cum_ * draft_cum_acc(DraftCumTable::Mtp, 1.f);
            return pays_for_row(to, best, fresh(asked_at_) ? ask_ms_ : 0.);
        }
        more_ = knows(to) ? std::clamp((ms_[to] - round_ms(to - 1)) / one_, 0.12, 0.85)
                          : std::clamp(estimate_step_ms(to) / std::max(1e-6, one_), 0.12, 0.85);
        const double ask = fresh(asked_at_) ? ask_ms_ : 0.0;
        const double best = draft_cum_acc(DraftCumTable::Mtp, 1.f);
        const double next_e = mtp_cum_ * best;
        const double elapsed = round_ms(to - 1) + round_ask_ms_;
        const bool pays = next_e * elapsed > tokens_ * (more_ * one_ + ask);
        if (!pays || !tail || n >= int(tail->depth.size())) return pays;
        auto& d = tail->depth[n];
        // Start with four observations at the old optimistic bound. Charge each
        // submitted row for all attempts, including those cut by mtp_takes().
        constexpr double prior = 4.;
        const double hit = std::min(best, (d.hits + prior * best) / (d.reached + prior));
        const double per_sent = ask * (d.calls + prior) / (d.sent + prior);
        // Probe one in eight vetoes so a change of topic can recover the full width.
        if (mtp_cum_ * hit * elapsed > tokens_ * (more_ * one_ + per_sent)) return true;
        return ++d.vetoes % MtpTail::kProbeEvery == 0;
    }

    /// Record MTP draft `n` (probability `p`, latency `ms`) and return whether it joins the verify window.
    /// Drops drafts that fail either the adaptive `DraftCumTable::Mtp` threshold or marginal verify cost-rate
    /// (matching Basalt `qfn_session.cpp:366` / `decode.cpp:247` window trimming so unprofitable tail drafts never
    /// trigger wasted CPU RAM expert reads or extra D2H logits copies).
    bool mtp_takes(int n, double p, double ms) {
        round_ask_ms_ += ms;
        if (!fixed_) {
            if (ms > 0.0) {
                ask_ms_ = fresh(asked_at_) ? ask_ms_ + 0.1 * (std::min(ms, 2.0 * ask_ms_) - ask_ms_) : ms;
                asked_at_ = round_;
            } else if (ms == 0.0 && asked_at_) {
                asked_at_ = round_;
            }
        }
        ++asked_;
        if (n >= 0 && n < kMaxD) {
            last_p_[n] = (float) p;
            last_n_ = std::max(last_n_, n + 1);
        }
        mtp_cum_ *= draft_cum_acc(DraftCumTable::Mtp, (float) p);
        if (mtp_cum_ < mtp_adapt_.th()) return false;
        if (measure_mtp_) {
            // The draft has already run. Charge only the extra verification row.
            if (!pays_for_row(n + 2, mtp_cum_, 0.)) return false;
        } else if (!fixed_ && measured_) {
            const int to = n + 2;
            const double m = knows(to) ? std::clamp((ms_[to] - round_ms(to - 1)) / one_, 0.12, 0.85)
                                       : std::clamp(estimate_step_ms(to) / std::max(1e-6, one_), 0.12, 0.85);
            if ((double) mtp_cum_ * (round_ms(n + 1) + round_ask_ms_) <= tokens_ * m * one_) return false;
        }
        tokens_ += (double) mtp_cum_;
        return true;
    }

    /// Update per-request MTP cumulative threshold from verified window (`sent` drafts offered, `right` accepted).
    void observe_mtp(int sent, int right) {
        const int n = std::min(sent, last_n_);
        if (n > 0) mtp_adapt_.observe(last_p_, n, right);
    }

    /// STRATA_POLY_MTP_CUM override: -1 unset (auto: on when mtp_window > 4), 0 forced off, 1 forced on.
    static int mtp_cum_env() {
        const char* v = std::getenv("STRATA_POLY_MTP_CUM");
        if (!v || !*v) return -1;
        return v[0] == '0' ? 0 : 1;
    }

    static bool dcut_enabled() {
        static const bool on = [] {
            const char* v = std::getenv("STRATA_DCUT");
            return !v || v[0] != '0';
        }();
        return on;
    }

    /// The round is over: a window of t tokens wrote `wrote` of them in `ms`.  Returns the time as it counts,
    /// which is the policy's too: none for a round that recorded launches, which took many rounds' time.
    /// `fused`: true when the window also ran the next round's draft block inside the same GPU sync.
    double end(int t, int wrote, double ms, bool recorded, bool fused = false) {
        if (recorded) {
            ask_ms_ = prev_ask_ms_;
            asked_at_ = prev_asked_at_;
            return 0.0;
        }
        if (fixed_) return ms;
        t = std::clamp(t, 1, spec::DraftPolicy::kMaxT);
        // ms_[t] tracks verify time without draft time so fused single-sync drafts do not inflate marginal verify cost
        const double fused_draft_ms = (fused && fresh(asked_at_)) ? ask_ms_ : 0.0;
        const double vms = std::max(0.0, ms - round_ask_ms_ - fused_draft_ms);
        if (measure_mtp_) {
            if (!std::isfinite(vms) || vms <= 0.) return 0.;
            repeated_[t] = knows(t);
        }
        const double sample = knows(t) ? std::min(vms, 2.0 * ms_[t]) : vms;
        ms_[t] = knows(t) ? ms_[t] + 0.1 * (sample - ms_[t]) : sample;
        at_[t] = round_;
        measured_ = true;
        const double ask_cap = asked_ > 0 && fresh(asked_at_)
                                   ? std::min(round_ask_ms_, 2.0 * ask_ms_ * (at_once_ ? 1 : asked_))
                                   : round_ask_ms_;
        const double seen_ms = sample + ask_cap + fused_draft_ms;
        // A final unassisted token is already a no-draft measurement. Reuse
        // it instead of forcing an extra probe in the next reply. Lookup
        // windows and rounds with a discarded draft are not such samples.
        if (blocks_ || (measure_mtp_ && t == 1 && wrote == 1 && !asked_))
            gate.saw(asked_ > 0, wrote, seen_ms);
        return seen_ms;
    }

private:
    static constexpr int kMaxD = spec::DraftPolicy::kMaxT;
    // Let confidence decide until both neighbouring widths have repeat timings.
    // A discarded width becomes eligible for probing again once its sample expires.
    bool pays_for_row(int to, double probability, double ask) const {
        if (!knows(to) || !knows(to - 1) || !repeated_[to] || !repeated_[to - 1]) return true;
        const double elapsed = ms_[to - 1] + round_ask_ms_;
        const double extra = std::max(0., ms_[to] - ms_[to - 1]) + ask;
        return probability * elapsed > tokens_ * extra;
    }
    bool fresh(long long at) const { return at && round_ - at <= kFresh; }
    bool knows(int t) const { return t >= 1 && t <= spec::DraftPolicy::kMaxT && fresh(at_[t]); }
    double cal(int i) const { return std::clamp((acc_sum_[i] + 8.0) / (pred_sum_[i] + 8.0), 0.75, 1.15); }
    // Estimate total round time a + b * drafts from fresh verify times
    // including the same draft overhead at each width. Anchor the fit with
    // two pseudo-observations one row either side of the mean. This gives
    // the cold-start slope until at least two widths have been observed.
    double block_slope(int n, double spill) const {
        // With most experts in host RAM, a new row may need additional
        // CPU expert work. Blend the GPU prior with the 0.25 unmeasured
        // step, then allow real timings to move beyond the GPU ceiling.
        const double prior = 0.15 + 0.10 * std::clamp(spill, 0., 1.);
        const double ceiling = spill > 0. ? 0.55 : 0.25;
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        int count = 0;
        const double draft = fresh(asked_at_) ? ask_ms_ : 0.;
        for (int i = 0; i <= n; ++i) {
            if (!knows(i+1) || ms_[i+1] <= 0.) continue;
            const double y = ms_[i+1] + draft;
            sx += i;
            sy += y;
            sxx += i*i;
            sxy += i*y;
            ++count;
        }
        if (count < 2) return prior;
        const double x = sx/count, y = sy/count;
        const double b0 = y * prior / (1. + x * prior);
        const double b = (sxy - sx*y + 2.*b0) / (sxx - sx*x + 2.);
        const double a = y - b*x;
        // A single slow width must neither price out all drafts nor
        // encourage verifying the whole block regardless of confidence.
        return a > 0. ? std::clamp(b/a, 0.10, ceiling) : ceiling;
    }
    double estimate_step_ms(int max_t) const {
        int hi = -1;
        for (int t = std::min(max_t, spec::DraftPolicy::kMaxT); t >= 2; --t)
            if (knows(t)) {
                hi = t;
                break;
            }
        if (hi >= 2 && one_ > 0.0) {
            const double slope = (ms_[hi] - one_) / double(hi - 1);
            static const double min_slope = [] {
                const char* v = std::getenv("STRATA_POLY_DCUT_MIN_SLOPE");
                if (v && *v) {
                    const double x = std::atof(v);
                    if (x > 0.0 && x < 0.9) return x;
                }
                return 0.16;
            }();
            return std::clamp(slope, min_slope * one_, 0.95 * one_);
        }
        return 0.25 * one_;
    }
    // what a round with a window of t tokens takes: as measured, or a token more than the next shorter one
    double round_ms(int t) const {
        return t <= 1 ? one_ : (!fixed_ && knows(t)) ? ms_[t] : round_ms(t - 1) + kUnmeasured * one_;
    }

    long long round_ = 0;                            // the first is 1
    double ms_[spec::DraftPolicy::kMaxT + 1] = {};   // a round's verify time by its window's tokens
    long long at_[spec::DraftPolicy::kMaxT + 1] = {};   // the round that time is of; 0: none yet
    double ask_ms_ = 0.0, prev_ask_ms_ = 0.0;        // what one guess (or block) takes
    long long asked_at_ = 0, prev_asked_at_ = 0;
    bool measured_ = false;                          // some round's time is known: asking can be weighed against it
    // online per-position calibration for AngelSpec D-cut
    double pred_sum_[kMaxD] = {};
    double acc_sum_[kMaxD] = {};
    float last_p_[kMaxD] = {};
    int last_n_ = 0;
    // separate MTP cumulative confidence policy (DraftCumTable::Mtp; c30aefe1)
    DraftCumAdapt mtp_adapt_{DraftCumTable::Mtp};
    float mtp_cum_ = 1.0f;
    // of the round
    bool blocks_ = false;
    bool at_once_ = false;
    bool fixed_ = false;
    bool measure_mtp_ = false;
    bool repeated_[kMaxD + 1] = {};
    int asked_ = 0;
    double round_ask_ms_ = 0.0;
    double one_ = 1.0, more_ = kUnmeasured, sure_ = 1.0, tokens_ = 1.0;
};

}  // namespace strata::poly
