#pragma once
#include <algorithm>
#include <array>
#include <cstring>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <vector>

namespace strata::poly {

// Sample the actual time to deliver committed tokens, including rejected drafts.
// Never run a second, hidden completion. Only a new request can promote a drafter.
class SpecAuto {
public:
    enum Mode { Native, Mtp, Dflash, Count };
    static const char* name(Mode m) {
        return m == Dflash ? "dflash2" : m == Mtp ? "mtp" : "native";
    }
    // Already resident weights and KV have already reduced available memory.
    // Charge only the observed additional headroom used during decode.
    struct Memory {
        int64_t ram = 0, gpu = 0;
        bool fits(Memory need) const { return ram >= need.ram && gpu >= need.gpu; }
        Memory above(Memory base) const {
            return {std::max<int64_t>(0, ram - base.ram), std::max<int64_t>(0, gpu - base.gpu)};
        }
        void include(Memory other) {
            ram = std::max(ram, other.ram);
            gpu = std::max(gpu, other.gpu);
        }
    };
    // Reserve workspace before loading weights. These are allocation limits,
    // not the number of drafts to check. The latter is chosen each round.
    struct Startup { int batch, reserve, limit; };
    static Startup startup(int64_t free_mib, int64_t model_mib, int requested_reserve = -1, bool external = false) {
        // Keep a prompt batch (about 1.4 MiB/row) near 5% of available VRAM.
        int batch = 64;
        // Round to the nearer power of two. Flooring every estimate
        // halves the batch near a boundary after CUDA initializes.
        while (batch < 512 && free_mib >= (batch + batch/2)*28) batch *= 2;
        const int reserve = requested_reserve >= 0 ? requested_reserve : 1536-batch;
        // A block proposal is computed in one pass. On a partially resident
        // model, budget six rows including the anchor but price the extra rows separately.
        // Unknown model sizes and tight arenas retain the four-row ceiling.
        const int64_t arena = free_mib - reserve;
        int limit = 4;
        if (arena >= 4096 && model_mib > 0) {
            if (arena >= model_mib/2) limit = 8;
            else if (external) limit = 6;
        }
        return {batch, reserve, limit};
    }
    // Keep the reserve and draft window from startup(). On the 4070 Laptop,
    // a 1024-row GSQ read fit without borrowing from the expert cache.
    static int default_prompt_batch(Startup defaults, const char* gpu, bool external,
                                    int context, int64_t free_mib) {
        constexpr int rows = 1024;
        // Allow 1.4 MiB per row and leave half the non-reserve memory available.
        if (defaults.batch == 256 && external && std::strstr(gpu, "RTX 4070 Laptop GPU") &&
            context >= rows && (free_mib - defaults.reserve) * 10 >= rows * 28)
            return rows;
        return defaults.batch;
    }
    static bool split_window(int rows, double cached_fraction) {
        return rows > 4 && cached_fraction < 0.75;
    }
    // A cold burst may occupy up to one 100 tok/s interval on the measured
    // link. The ranker already halves it after warm-up. Quantize the budget
    // so small bandwidth variations do not create a new profile every load.
    static int swap_capacity(int maximum, double h2d_gbs, size_t slot_bytes) {
        if (!slot_bytes || !(h2d_gbs > 0.)) return maximum;
        const double bytes = h2d_gbs * 1e9 * 0.010;
        while (maximum > 8 && maximum * double(slot_bytes) > bytes) maximum /= 2;
        return maximum;
    }
    // With many host experts, dense KV can displace useful weights even
    // when the entire prompt fits. Try each layout once on real inputs in
    // this bin. Prefer dense for short requests and near-full residency.
    static bool compare_basin(int rows, double cached_fraction, int64_t prompt,
                              bool pressure, bool forced, uint64_t basin_samples) {
        return !pressure && !forced && !basin_samples && prompt > 4096 &&
               split_window(rows, cached_fraction);
    }
    // One curve per mode, KV layout and context bin. Samples are real
    // completed rounds. Do not mix capture, cancellation or partial output
    // with steady state. Never generate extra text to populate a curve.
    struct Curve {
        struct Row { double ms = 0, tokens = 0; unsigned samples = 0; };
        std::array<Row, 8> rows{};
        double spill = -1.;
        unsigned slow = 0;
        void bind(double fraction) {
            if (spill >= 0 && std::abs(fraction-spill) > 0.15) *this = {};
            if (spill < 0.) spill = fraction;
        }
        void add(int width, int committed, double ms) {
            if (width < 1 || width > 8 || committed < 1 || committed > width ||
                !(ms > 0.) || !std::isfinite(ms) || ms > 60000.) return;
            auto& row = rows[width-1];
            if (row.samples >= 4) {
                // Three consistent deviations justify forgetting an old
                // cost regime. A single scheduler stall does not.
                if (ms > row.ms*1.6 || ms < row.ms/1.6) ++slow;
                else slow = 0;
                if (slow >= 3) { rows = {}; slow = 0; }
            }
            const double alpha = 1./std::min(8u, row.samples+1);
            if (row.samples) ms = std::clamp(ms, row.ms*0.5, row.ms*2.);
            row.ms += alpha*(ms-row.ms);
            row.tokens += alpha*(committed-row.tokens);
            row.samples = std::min(64u, row.samples+1);
        }
        // A slope needs repeat observations at two different widths.
        // One popular width cannot make the cross-request fit reliable.
        double confidence(int limit) const {
            unsigned first = 0, second = 0;
            for (int i=0; i<std::min(8,limit); ++i) {
                unsigned n = rows[i].samples;
                if (n > first) { second = first; first = n; }
                else second = std::max(second, n);
            }
            return second < 4 ? 0. : double(second) / (second + 8.);
        }
        // Robust prior on marginal cost, in units of one complete round.
        // Regularize sparse observations and cap each width's influence.
        double slope(double prior, int limit) const {
            double w=0., x=0., y=0., xx=0., xy=0.;
            for (int i=0; i<std::min(8,limit); ++i) {
                const auto& r = rows[i];
                const double n = std::min(6u,r.samples);
                w += n; x += n*i; y += n*r.ms; xx += n*i*i; xy += n*i*r.ms;
            }
            if (!w || !y) return prior;
            const double b0 = y*prior/(w+x*prior);
            const double b = (xy-x*y/w+6.*b0)/(xx-x*x/w+6.);
            const double a = (y-b*x)/w;
            return a > 0. ? std::clamp(b/a, 0.06, 0.6) : 0.6;
        }
        // Relative cost for each previously measured DFlash2 width.
        // Zero means insufficient evidence. Use the same slope to normalize
        // all widths so a change of GPU clock does not change the ranking.
        std::array<double,8> prices(double slope, int limit) const {
            std::array<double,8> result{};
            limit = std::clamp(limit, 0, 8);
            if (!confidence(limit)) return result;
            double sum=0., weight=0.;
            for (int i=1; i<limit; ++i) {
                const auto& r=rows[i];
                if (r.samples<4) continue;
                double n=std::min(8u,r.samples);
                sum += n*r.ms/(1.+i*slope);
                weight += n;
            }
            if (!weight || !(sum>0.)) return result;
            const double unit=sum/weight;
            // The profile represents hardware timings. Acceptance belongs
            // to the current answer and is estimated in choose_block().
            // Price the single-token pass against the same scale without
            // letting the probe and rejected drafts change the slope.
            for (int i=0; i<limit; ++i) {
                const auto& r=rows[i];
                if (r.samples<4) continue;
                const double residual=r.ms/(unit*(1.+i*slope));
                const double trust=double(r.samples)/(r.samples+4.);
                result[i]=1.+trust*std::clamp(residual-1.,-.15,.20);
            }
            return result;
        }
        // Limit serial MTP only after real slower wide rounds. Keep
        // occasional full-width opportunities as machine load changes.
        int serial_limit(int limit, int64_t produced, bool check_wider = false) const {
            if ((produced/8)%8 == 0) return limit;
            int best = 1;
            double rate = 0.;
            for (int i=0; i<std::min(limit,8); ++i) {
                const auto& r = rows[i];
                if (r.samples < 4) continue;
                if (r.tokens/r.ms > rate) { best=i+1; rate=r.tokens/r.ms; }
            }
            if (!rate) return limit;
            int cut = limit;
            for (int i=std::max(2,best); i<std::min(limit,8); ++i) {
                const auto& r=rows[i];
                if (r.samples < 4 || r.tokens/r.ms >= rate*0.90) continue;
                // A dip at one width says little about the untried widths
                // above it. Before excluding several widths from training,
                // require a second slow width. The last width stands alone.
                if (cut < limit) return cut;
                if (!check_wider || i+1 == limit) return i;
                cut = i;
            }
            return limit;
        }
    };
    // Predict verification work separately from the price of execution.
    // Only a coarse repetition band survives this request. Sorting the
    // triples with their positions also counts repeats inside the tail.
    static constexpr int bands = 4;
    static int text_band(const std::vector<int32_t>& ids) {
        constexpr int tail = 512;
        if (ids.size() < tail + 2) return -1;
        const int n = int(std::min<size_t>(4096, ids.size()));
        const auto* p = ids.data() + ids.size() - n;
        std::vector<std::array<int32_t,4>> triples;
        triples.reserve(n-2);
        for (int i=2; i<n; ++i) triples.push_back({p[i-2],p[i-1],p[i],i});
        std::sort(triples.begin(),triples.end());
        int repeats = 0;
        for (size_t i=1; i<triples.size(); ++i) {
            const auto& t = triples[i];
            if (t[3] >= n-tail && std::equal(t.begin(),t.begin()+3,triples[i-1].begin())) ++repeats;
        }
        return std::min(bands-1, repeats*bands/tail);
    }

    // Passes of each width per output interval. A missed draft costs a
    // pass too. No guessed-token count is used as a time measurement.
    struct Work {
        std::array<double,8> passes{};
        double error = 0.;       // Smoothed absolute relative latency error.
        uint64_t selected = 0;   // Order of successful timed layout choices.
        bool known() const {
            for (double n : passes) if (n > 0.) return true;
            return false;
        }
        // Use the fitted line only where this layout has little
        // evidence for a width. Prices are in ms per committed token.
        double cost(const Curve& curve) const {
            const double slope = curve.slope(0.15,8);
            double ms = 0., units = 0.;
            for (int i=0; i<8; ++i) {
                const auto& r = curve.rows[i];
                const unsigned n = std::min(8u,r.samples);
                ms += n*r.ms;
                units += n*(1.+i*slope);
            }
            if (!units) return 0.;
            double total = 0.;
            for (int i=0; i<8; ++i) {
                const auto& r = curve.rows[i];
                const double trust = std::min(4u,r.samples)/4.;
                total += passes[i]*(trust*r.ms + (1.-trust)*(1.+i*slope)*ms/units);
            }
            return total;
        }
    };
    struct Sample {
        double tps = 0;
        uint64_t last = 0;
        Memory peak;
        double prompt_ms_per_token = 0;
        Curve curve;
        std::array<Work,bands> work{};
    };
    // Keep progress per width separate from timing. Two texts can take
    // equally long to check but commit very different numbers of tokens.
    struct MtpProgress {
        std::array<double,8> tokens{};
        std::array<unsigned,8> samples{};
    };
    struct Bucket {
        uint64_t clock = 0;
        int64_t denied = 0;
        std::array<Sample, Count> scores{};
        std::array<MtpProgress,bands> mtp{};
    };
    struct Choice {
        int bucket;
        Mode mode;
        const char* reason;
    };
    struct Forecast {
        std::array<double,Count> tps;
        bool favorable;
        int band;
        Forecast() : tps{}, favorable(false), band(-1) {}
        double rate(const Bucket& b, Mode m) const {
            return tps[m] > 0. ? tps[m] : b.scores[m].tps;
        }
    };

    // Both the continuation and the number of passes can change with KV.
    // A matching band in another layout is a cold-start hint only. Never
    // mix its counts into a measured band or the layout's own baseline.
    static std::array<Forecast,3> forecast(const SpecAuto (&profiles)[3], int bin, int band) {
        std::array<Forecast,3> result{};
        if (band < 0 || band >= bands) return result;
        for (auto& f : result) f.band = band;
        for (int kv=0; kv<3; ++kv) for (Mode m : {Mtp,Dflash}) {
            const auto& s = profiles[kv].buckets_[bin].scores[m];
            if (!s.last) continue;
            Work pool;
            int count = 0;
            for (const auto& w : s.work) if (w.known()) {
                ++count;
                for (int i=0; i<8; ++i) pool.passes[i] += w.passes[i];
            }
            const auto* match = &s.work[band];
            if (!match->known()) {
                for (const auto& p : profiles) {
                    const auto& hint = p.buckets_[bin].scores[m].work[band];
                    if (hint.known()) { match = &hint; break; }
                }
            }
            const double mean = count ? pool.cost(s.curve)/count : 0.;
            const double ms = match->known() ? match->cost(s.curve) : mean;
            if (ms > 0.) result[kv].tps[m] = 1000./ms;
            if (m == Dflash && ms > 0. && ms < mean*0.97) result[kv].favorable = true;
        }
        return result;
    }

    struct MtpWindow {
        Curve serial;
        bool grouped = false, legacy = false;
        unsigned prior = 0, capped = 0, widened = 0;

        int limit(const Curve& cost, int ceiling, int64_t produced) {
            int rows = serial.serial_limit(ceiling, produced, grouped && !legacy);
            // A pre-band profile may keep a wide window open on the
            // first request. Never import its unlabelled acceptance.
            if (legacy && rows < ceiling) {
                const int old = cost.serial_limit(ceiling, produced);
                if (old > rows) { rows = old; ++widened; }
            }
            if (rows < ceiling) ++capped;
            return rows;
        }
    };

    MtpWindow mtp_window(Choice c, int band, const Curve& cost) const {
        MtpWindow result;
        if (c.mode != Mtp || band < 0 || band >= bands) return result;
        result.grouped = true;
        const auto& b = buckets_[c.bucket];
        const auto& s = b.scores[Mtp];
        if (s.curve.spill != cost.spill) return result;
        const auto& history = b.mtp[band];
        for (int i=0; i<8; ++i) {
            if (!history.samples[i] || !cost.rows[i].samples) continue;
            result.serial.rows[i] = {cost.rows[i].ms, history.tokens[i], history.samples[i]};
            result.prior += history.samples[i];
        }
        result.legacy = !result.prior && cost.confidence(8) > 0. &&
            std::none_of(s.work.begin(),s.work.end(),[](const Work& w) { return w.known(); });
        return result;
    }

    template<size_t N>
    bool record_work(Choice c, int band, const std::array<int,N>& windows, int64_t tokens, int64_t accepted,
                     const Curve* serial = nullptr) {
        static_assert(N >= 9);
        if (c.mode == Native || band < 0 || band >= bands || tokens < min_tokens || accepted < 0) return false;
        int64_t count = 0, capacity = 0;
        for (int i=1; i<=8; ++i) {
            count += windows[i];
            capacity += int64_t(i)*windows[i];
        }
        if (count != tokens-1-accepted || capacity < tokens-1) return false;
        auto& work = buckets_[c.bucket].scores[c.mode].work[band];
        const double alpha = work.known() ? 0.4 : 1.;
        for (int i=0; i<8; ++i)
            work.passes[i] += alpha*(double(windows[i+1])/(tokens-1)-work.passes[i]);
        if (c.mode == Mtp && serial) {
            auto& history = buckets_[c.bucket].mtp[band];
            for (int i=0; i<8; ++i) {
                history.tokens[i] = serial->rows[i].tokens;
                history.samples[i] = serial->rows[i].samples;
            }
        }
        return true;
    }
    static constexpr int skip = 12;
    static constexpr int min_tokens = skip + 20;
    // Auto 3 predicts time from the first emitted token to the last.
    // Keep the older steady-state sampler for fixed configurations.
    static int first_timed_token(bool auto3) { return auto3 ? 1 : skip; }
    static double decode_rate(int64_t tokens, double ms, bool auto3) {
        return ms > 0. ? 1000. * (tokens - first_timed_token(auto3)) / ms : 0.;
    }

    static int bin(int64_t prompt, bool greedy) {
        int index = 0;
        while (index < 7 && prompt > (2048LL << index)) ++index;
        if (!greedy) index += 8;
        return index;
    }

    Memory need(int index, Mode m, Memory floor) const {
        const auto& s = buckets_[index].scores;
        const Memory extra = s[m].peak.above(s[Native].peak);
        return {floor.ram + extra.ram, floor.gpu + extra.gpu};
    }

    Choice choose(int64_t prompt, bool greedy, bool mtp, bool df2, const Forecast& f = {}) const {
        const int index = bin(prompt, greedy);
        const auto& b = buckets_[index];
        Mode best = Native, oldest = Native;
        for (Mode m : {Native, Mtp, Dflash}) {
            if ((m == Mtp && !mtp) || (m == Dflash && !df2)) continue;
            const auto& s = b.scores[m];
            if (!s.last) return {index, m, "calibrate"};
            if (s.last < b.scores[oldest].last) oldest = m;
            if (f.rate(b,m) > f.rate(b,best)) best = m;
        }
        // Avoid paying speculative overhead for marginal wins. Periodically
        // re-sample alternatives even if an early sample was slow.
        if (b.clock - b.scores[oldest].last >= 12) return {index, oldest, "refresh"};
        if (f.rate(b,best) <= 1.03 * f.rate(b,Native)) best = Native;
        return {index, best, "measured"};
    }

    bool observe(Choice c, int64_t tokens, double ms, bool complete, int64_t offers, bool auto3 = false) {
        if (!complete || tokens < min_tokens || !(ms > 0) || (c.mode != Native && offers <= 0)) return false;
        const double rate = decode_rate(tokens, ms, auto3);
        if (!std::isfinite(rate) || rate <= 0 || rate > 1e7) return false;
        auto& b = buckets_[c.bucket];
        auto& s = b.scores[c.mode];
        s.tps = s.last ? 0.6 * s.tps + 0.4 * rate : rate;
        s.last = ++b.clock;
        return true;
    }
    void record_cost(Choice c, Memory peak, int64_t prompt, double prompt_ms) {
        auto& sample = buckets_[c.bucket].scores[c.mode];
        sample.peak.include(peak);
        if (prompt > 0 && prompt_ms > 0 && std::isfinite(prompt_ms)) {
            double& cost = sample.prompt_ms_per_token;
            cost = cost ? 0.6 * cost + 0.4 * prompt_ms / prompt : prompt_ms / prompt;
        }
    }
    struct Estimate {
        double input = 0., decode = 0., error = 0.;
        uint64_t selected = 0;
        double total(int64_t prompt, int64_t output) const {
            if (!input || !decode) return std::numeric_limits<double>::infinity();
            return prompt*input + std::max<int64_t>(0, output-1)*decode;
        }
    };
    Estimate estimate(Choice c, const Forecast& f) const {
        const auto& b = buckets_[c.bucket];
        const double tps = f.rate(b,c.mode);
        const auto& s = b.scores[c.mode];
        Estimate e{s.prompt_ms_per_token, tps > 0. ? 1000./tps : 0.};
        if (f.band >= 0 && f.band < bands) {
            e.error = s.work[f.band].error;
            for (const auto& mode : b.scores)
                e.selected = std::max(e.selected, mode.work[f.band].selected);
        }
        return e;
    }
    double latency(Choice c, int64_t prompt, int64_t output, const Forecast& f = {}) const {
        return estimate(c,f).total(prompt,output);
    }
    // Use the pre-request forecast with the number of tokens actually
    // emitted. An early EOS is not a prediction error.
    void record_layout(Choice c, int band, const Estimate& before, uint64_t selection,
                       int64_t prompt, int64_t output, double actual_ms) {
        if (band < 0 || band >= bands || !selection || prompt <= 0 || output < min_tokens ||
            !(actual_ms > 0.) || !std::isfinite(actual_ms)) return;
        auto& w = buckets_[c.bucket].scores[c.mode].work[band];
        const double predicted = before.total(prompt,output);
        if (!w.known() || !std::isfinite(predicted)) return;
        const double miss = std::abs(predicted-actual_ms)/std::max(predicted,actual_ms);
        w.error = w.selected ? 0.6*w.error + 0.4*miss : miss;
        w.selected = selection;
    }
    enum Layout { Dense, Basin, Hybrid };
    static const char* kv_name(int layout) {
        return layout == Hybrid ? "hybrid" : layout == Basin ? "basin" : "fp16";
    }

    // Both drafters have timings, but only one has seen this kind of
    // text. A pooled estimate can hide a win on a different band. Bound
    // the predicted penalty in both decode and whole-request time.
    bool probe_band(Choice tested, Mode other, int64_t prompt, int64_t output,
                    bool reused, const Forecast& f) const {
        if (f.band < 0 || f.band >= bands) return false;
        const auto& b = buckets_[tested.bucket];
        if (!b.scores[tested.mode].work[f.band].known() || b.scores[other].work[f.band].known())
            return false;
        const double current = f.tps[tested.mode], trial = f.tps[other];
        if (!(current > 0. && trial > 0.) || current > 1.25*trial) return false;
        const double base = latency(tested,prompt,output,f);
        const double cost = latency({tested.bucket,other,"band"},prompt,output,f);
        if (reused || !std::isfinite(base) || !std::isfinite(cost)) return current <= 1.08*trial;
        return cost <= 1.08*base;
    }

    // Short, real requests calibrate all available drafters. For expensive
    // prompts start with the best nearby measurement rather than requiring
    // three full prefills just to enable speculation.
    Choice transfer(int64_t prompt, bool greedy, bool mtp, bool df2, const SpecAuto& ref,
                    int64_t output = 0, bool reused = false, const Forecast& f = {}) const {
        const int i = bin(prompt, greedy);
        if (prompt <= 4096) {
            auto c = choose(prompt, greedy, mtp, df2, f);
            if (!output || reused || std::strcmp(c.reason, "measured") != 0) return c;
            return fastest(c, prompt, output, mtp, df2, f);
        }
        const auto& b = buckets_[i];
        const auto enabled = [&](Mode m) { return m == Native || (m == Mtp ? mtp : df2); };
        const Mode initial = df2 ? Dflash : mtp ? Mtp : Native;
        // If only DFlash2 has run, spend the first probe on a less
        // favorable request when possible. Never skip the whole interval.
        constexpr uint64_t interval = 4;
        const bool first = output && df2 && b.clock >= interval && b.clock < 2*interval &&
                           !b.scores[Mtp].last && !b.scores[Native].last;
        const bool due = first ? (!f.favorable || b.clock+1 == 2*interval) : b.clock && b.clock % interval == 0;
        bool refresh = due && (!output || output >= min_tokens);
        // The second probe may be spent early on another band. Count
        // paired bands in this layout's persisted history, so a restart
        // cannot buy a second probe. Native gets the next regular slot.
        if (mtp && df2 && output >= min_tokens && f.band >= 0 && f.band < bands &&
            b.scores[Mtp].last && b.scores[Dflash].last) {
            const auto& df = b.scores[Dflash];
            const auto& mt = b.scores[Mtp];
            const bool native = b.scores[Native].last != 0;
            int pairs = 0;
            for (int k=0; k<bands; ++k)
                pairs += df.work[k].known() && mt.work[k].known();
            if (!native && pairs >= 2 && b.clock == 2*interval) refresh = false;
            const bool second = !native && pairs == 1 && b.clock > interval && b.clock <= 2*interval;
            if (second || (native && refresh)) {
                const Mode seen = df.work[f.band].known() ? Dflash : Mtp;
                const Mode other = seen == Dflash ? Mtp : Dflash;
                if (probe_band({i,seen,"measured"},other,prompt,output,reused,f) &&
                    (!native || f.tps[other] >= b.scores[Native].tps))
                    return {i,other,"band"};
            }
        }
        if (refresh) {
            Mode oldest = initial;
            for (Mode m : {Mtp, Native, Dflash})
                if (enabled(m) && b.scores[m].last < b.scores[oldest].last) oldest = m;
            // Give each available mode its first real sample. A zero output
            // denotes the legacy policy, which keeps the original cadence.
            if (!output || !b.scores[oldest].last) return {i, oldest, "refresh"};
        }
        for (int j = i; j >= (greedy ? 0 : 8); --j) {
            for (const SpecAuto* data : {this, &ref}) {
                const auto& src = data->buckets_[j];
                const auto& s = src.scores;
                const bool local = j == i && data == this;
                auto speed = [&](Mode m) { return local ? f.rate(src,m) : s[m].tps; };
                Mode best = Native;
                for (Mode m : {Mtp, Dflash})
                    if (enabled(m) && speed(m) > speed(best)) best = m;
                if (speed(best) <= 0) continue;
                if (speed(best) <= speed(Native)*1.03) best = Native;
                if (best == Native && !s[initial].last && initial != Native) continue;
                Choice c{i, best, local ? "measured" : "transfer"};
                if (!output || !local) return c;
                if (!reused) c = fastest(c, prompt, output, mtp, df2, f);
                return refresh ? revisit(c, prompt, output, mtp, df2, reused, f) : c;
            }
        }
        return {i, initial, "cold"};
    }

    // Aim for 1% amortized exploration time across the two challengers.
    // Bound the delay so a single bad measurement cannot starve a mode.
    Choice revisit(Choice best, int64_t prompt, int64_t output, bool mtp, bool df2, bool reused, const Forecast& f) const {
        constexpr double budget = 0.01 / (Count - 1);
        const auto& b = buckets_[best.bucket];
        const double baseline = latency(best, prompt, output, f);
        uint64_t oldest = 0;
        Choice probe = best;
        for (Mode m : {Mtp, Native, Dflash}) {
            if (m == best.mode || (m == Mtp && !mtp) || (m == Dflash && !df2)) continue;
            const Choice other{best.bucket, m, "refresh"};
            const auto& sample = b.scores[m];
            if (!sample.last) return other;
            // A reused prefix has no comparable full prefill timing.
            const double cost = latency(other, prompt, output, f);
            const double ratio = !reused && std::isfinite(baseline) && std::isfinite(cost)
                ? cost / baseline : f.rate(b,best.mode) / f.rate(b,m);
            const double gap = std::clamp((ratio - 1.) / budget, 4., 32.);
            const uint64_t age = b.clock - sample.last;
            if (age >= gap && age > oldest) {
                oldest = age;
                probe = other;
            }
        }
        return probe;
    }

    // Prices from other lengths are not comparable for prefill. Only
    // compare complete measurements from the current input bin.
    Choice fastest(Choice c, int64_t prompt, int64_t output, bool mtp, bool df2, const Forecast& f = {}) const {
        double best = latency(c,prompt,output,f);
        if (!std::isfinite(best)) return c;
        for (Mode m : {Native,Mtp,Dflash}) {
            if ((m==Mtp && !mtp) || (m==Dflash && !df2)) continue;
            const Choice other{c.bucket,m,"latency"};
            const double time = latency(other,prompt,output,f);
            if (time < best * 0.99) { best = time; c = other; }
        }
        return c;
    }
    static int limit(int max_width, Memory free, Memory floor) {
        if (!free.fits(floor)) return 1;
        if (free.gpu < floor.gpu + 128 || free.ram < floor.ram + 256) return std::min(2, max_width);
        if (free.gpu < floor.gpu + 384 || free.ram < floor.ram + 768) return std::min(4, max_width);
        return max_width;
    }
    void commit_curve(Choice c, const Curve& curve) {
        auto& sample = buckets_[c.bucket].scores[c.mode];
        if (sample.curve.spill != curve.spill) {
            sample.work = {};
            if (c.mode == Mtp) buckets_[c.bucket].mtp = {};
        }
        sample.curve = curve;
    }

    struct DevicePlan {
        int layout;
        int64_t cut;
        const char* reason;
    };
    // A worker can start on BasinKV for every request. Use the last
    // successful timing decision across restarts, not the initial binding.
    struct LayoutTrial {
        Estimate before{};
        uint64_t selection = 0;
        double margin_ms = 0.;
        int previous = -1;
    };
    static LayoutTrial stabilize(DevicePlan& plan, const std::array<Estimate,3>& prices,
                                 int64_t prompt, int64_t output, int64_t safe, bool hybrid_blocked) {
        LayoutTrial trial;
        if (std::strcmp(plan.reason,"time") || safe < prompt+output) return trial;
        const int64_t cut = std::min(prompt-1, safe/256*256);
        const auto feasible = [&](int k) {
            return (k != Hybrid || (!hybrid_blocked && cut >= 2048)) &&
                std::isfinite(prices[k].total(prompt,output));
        };
        const int best = plan.layout;
        if (!feasible(best)) return trial;
        const double fastest = prices[best].total(prompt,output);
        int pick = best;
        uint64_t latest = 0;
        for (int k=0; k<3; ++k) {
            latest = std::max(latest,prices[k].selected);
            if (!feasible(k)) continue;
            if (prices[k].selected && (trial.previous < 0 ||
                prices[k].selected > prices[trial.previous].selected)) trial.previous = k;
        }
        // Bound noise protection so one anomalous response cannot lock
        // out a sustained improvement. Break a first tie by decode time.
        for (int k=0; k<3; ++k) {
            if (k == best || !feasible(k) || (trial.previous >= 0 && trial.previous != k)) continue;
            const double tolerance = std::clamp(std::max(prices[best].error,prices[k].error),0.01,0.05);
            const double margin = fastest*tolerance;
            if (trial.previous == k || pick == best) trial.margin_ms = margin;
            if (prices[k].total(prompt,output)-fastest > margin) continue;
            if (trial.previous == k || prices[k].decode < prices[pick].decode) {
                pick = k;
                trial.margin_ms = margin;
            }
        }
        if (pick != best)
            plan = {pick, pick == Hybrid ? cut : 0, trial.previous == pick ? "hold" : "decode"};
        trial.before = prices[pick];
        trial.selection = latest+1;
        return trial;
    }
    static DevicePlan plan(int64_t prompt, int64_t end, int64_t safe, bool force, bool pressure,
                           bool dense_blocked, bool hybrid_blocked, double dense, double basin, double hybrid) {
        // Only switch between read() calls. The last row is evaluated on
        // the destination and primes its next-token attention state.
        const int64_t cut = std::min(prompt - 1, safe / 256 * 256);
        const bool can_move = !hybrid_blocked && cut >= 2048;
        if (dense_blocked) return {Basin, 0, "backoff"};
        if (force && can_move) return {Hybrid, cut, "explicit"};
        if (safe < end) {
            if (can_move && cut >= prompt/2 && (!std::isfinite(basin) || !std::isfinite(hybrid) || hybrid < basin))
                return {Hybrid, cut, "reserve"};
            return {Basin, 0, "reserve"};
        }
        if (can_move && pressure && std::isfinite(dense) && !std::isfinite(hybrid))
            return {Hybrid, cut, "probe"};
        if (std::isfinite(dense)) {
            if (can_move && hybrid < dense && hybrid < basin) return {Hybrid, cut, "time"};
            if (basin < dense) return {Basin, 0, "time"};
        }
        return {Dense, 0, std::isfinite(dense) ? "time" : "hardware"};
    }

    void reject(int i, int64_t capacity) {
        buckets_[i].denied = std::max(buckets_[i].denied, std::max<int64_t>(1, capacity + 128));
    }
    bool blocked(int i, int64_t capacity) const {
        return buckets_[i].denied && capacity <= buckets_[i].denied;
    }
    // When the user supplies a reusable prefix, the existing KV owns it.
    // Otherwise finish measuring one layout before changing graph bindings.
    static int layout(int active, bool pinned, Choice a, Choice b, double ms0, double ms1) {
        if (pinned) return active;
        const bool probe0 = std::strcmp(a.reason, "measured") != 0;
        const bool probe1 = std::strcmp(b.reason, "measured") != 0;
        if (probe0 && probe1) return active;
        if (probe0 || probe1) return probe1 ? 1 : 0;
        if (!std::isfinite(ms0) && !std::isfinite(ms1)) return active;
        return ms1 < ms0 ? 1 : 0;
    }
    const Bucket& bucket(int i) const { return buckets_[i]; }

    // One small file per engine configuration. An invalid or partial file
    // starts a fresh calibration. Never store prompt or generated token IDs.
    bool open(const std::filesystem::path& dir, uint64_t key) {
        if (dir.empty()) return false;
        key_ = key;
        file_ = dir / ("spec-v4-" + std::to_string(key) + ".txt");
        std::ifstream in(file_);
        uint64_t saved;
        if (!(in >> saved) || saved != key) return false;
        decltype(buckets_) staged{};
        for (auto& b : staged) {
            if (!(in >> b.clock >> b.denied) || b.denied < 0 || b.denied > (1LL<<30) || b.clock > (uint64_t(1) << 60)) return false;
            for (auto& s : b.scores) {
                if (!(in >> s.tps >> s.last >> s.peak.ram >> s.peak.gpu >> s.prompt_ms_per_token) ||
                    s.peak.ram < 0 || s.peak.gpu < 0 || s.peak.ram > (1LL<<30) || s.peak.gpu > (1LL<<30) ||
                    !std::isfinite(s.prompt_ms_per_token) || s.prompt_ms_per_token < 0 || !std::isfinite(s.tps) || s.tps < 0 || s.tps > 1e7 ||
                    s.last > b.clock || (s.tps == 0) != (s.last == 0)) return false;
                auto& f = s.curve;
                if (!(in >> f.spill) || !std::isfinite(f.spill) ||
                    (f.spill != -1. && (f.spill < 0. || f.spill > 1.))) return false;
                for (int i=0; i<8; ++i) {
                    auto& r=f.rows[i];
                    if (!(in >> r.ms >> r.tokens >> r.samples) || r.samples>64 ||
                        !std::isfinite(r.ms) || !std::isfinite(r.tokens) ||
                        (r.samples ? !(r.ms>0. && r.ms<=60000. && r.tokens>=1. && r.tokens<=i+1)
                                   : r.ms!=0. || r.tokens!=0.)) return false;
                }
            }
        }
        // A v4 reader stops after the curves. A v4 file without this
        // optional tail continues to supply timings and memory estimates.
        std::string marker;
        if (in >> marker) {
            if (marker != "work-v1") return false;
            for (auto& b : staged) for (auto& s : b.scores) if (s.last) {
                for (auto& mix : s.work) {
                    double count = 0., capacity = 0.;
                    for (int i=0; i<8; ++i) {
                        double& n = mix.passes[i];
                        if (!(in >> n) || !std::isfinite(n) || n < 0. || n > 1.) return false;
                        count += n;
                        capacity += (i+1)*n;
                    }
                    if (count > 1.000001 || (count && capacity < 0.999999)) return false;
                }
            }
            // Optional, in the same order as the observed MTP work bands.
            bool more = bool(in >> marker);
            if (more && marker == "mtp-v1") {
                for (auto& b : staged) for (int k=0; k<bands; ++k) {
                    if (!b.scores[Mtp].work[k].known()) continue;
                    auto& h = b.mtp[k];
                    for (int i=0; i<8; ++i) {
                        auto& n = h.samples[i];
                        auto& t = h.tokens[i];
                        if (!(in >> n >> t) || n > 64 || !std::isfinite(t) ||
                            (n ? t < 1. || t > i+1 : t != 0.)) return false;
                    }
                }
                more = bool(in >> marker);
            }
            if (more) {
                if (marker != "kv-v1") return false;
                for (auto& b : staged) for (auto& s : b.scores)
                    for (auto& w : s.work) if (w.known()) {
                        if (!(in >> w.selected >> w.error) || w.selected > (uint64_t(1)<<62) ||
                            !std::isfinite(w.error) || w.error < 0. || w.error > 1. ||
                            (!w.selected && w.error)) return false;
                    }
                if (in >> marker) return false;
            }
        }
        buckets_ = staged;
        return true;
    }
    bool save() const {
        if (file_.empty()) return true;
        std::error_code ec;
        std::filesystem::create_directories(file_.parent_path(), ec);
        if (ec) return false;
        auto tmp = file_;
        tmp += "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".tmp";
        std::ofstream out(tmp);
        if (!out) return false;
        out << key_ << '\n' << std::setprecision(17);
        for (const auto& b : buckets_) {
            out << b.clock << ' ' << b.denied;
            for (const auto& s : b.scores) {
                out << ' ' << s.tps << ' ' << s.last << ' ' << s.peak.ram << ' ' << s.peak.gpu
                    << ' ' << s.prompt_ms_per_token << ' ' << s.curve.spill;
                for (const auto& r : s.curve.rows)
                    out << ' ' << r.ms << ' ' << r.tokens << ' ' << r.samples;
            }
            out << '\n';
        }
        bool have_work = false;
        for (const auto& b : buckets_) for (const auto& s : b.scores)
            for (const auto& mix : s.work) have_work |= mix.known();
        if (have_work) {
            out << "work-v1\n";
            for (const auto& b : buckets_) for (const auto& s : b.scores) if (s.last) {
                for (const auto& mix : s.work)
                    for (double n : mix.passes) out << n << ' ';
                out << '\n';
            }
            bool header = false;
            for (const auto& b : buckets_) for (int k=0; k<bands; ++k) {
                if (!b.scores[Mtp].work[k].known()) continue;
                if (!header) { out << "mtp-v1\n"; header = true; }
                const auto& h = b.mtp[k];
                for (int i=0; i<8; ++i) out << h.samples[i] << ' ' << h.tokens[i] << ' ';
                out << '\n';
            }
            bool have_selection = false;
            for (const auto& b : buckets_) for (const auto& s : b.scores)
                for (const auto& w : s.work) have_selection |= w.selected != 0;
            if (have_selection) {
                out << "kv-v1\n";
                for (const auto& b : buckets_) for (const auto& s : b.scores)
                    for (const auto& w : s.work) if (w.known())
                        out << w.selected << ' ' << w.error << '\n';
            }
        }
        out.close();
        if (out) std::filesystem::rename(tmp, file_, ec);
        if (out && !ec) return true;
        std::filesystem::remove(tmp, ec);
        return false;
    }

private:
    uint64_t key_ = 0;
    std::filesystem::path file_;
    std::array<Bucket, 16> buckets_{};
};
} // namespace strata::poly
