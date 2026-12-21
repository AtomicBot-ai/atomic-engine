#pragma once

#include "nemochonk.hpp"
#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace strata::poly::nano_auto {

constexpr size_t MiB = size_t(1) << 20;
constexpr size_t GiB = 1024*MiB;

// Inputs are host-side facts, independent of the GGUF filename and device name.
// available excludes the same driver reserve used by Device.
struct Inputs {
    size_t available = 0, fixed = 0, experts = 0, largest = 0;
    int cores = 0, max_context = NemoChonk::max_context;
    bool mx = true, iq2s = false, cpu_supported = false;
    bool tc = false, avx2 = false, vnni = false, pin_room = false;
};
struct Request {
    int context = 0, batch = 0, depth = 0;
    bool force_mx = false, no_draft = false, explicit_draft = false;
    bool dflash = false, local_dflash = false;
};
struct Plan {
    int context, batch, threads, depth;
    bool mx, dflash, cache;
};

// Upper bound for the common Nano intermediates (including the Q8 workspace,
// 2048 selected positions per row and both upload slots). Device still checks
// every allocation. A DFlash cache has four local windows and one global layer.
inline size_t overhead(const Inputs& hw, int ctx, int batch, int depth, bool df) {
    const size_t kv = size_t(ctx) * (ctx > 2048 ? 20 : 16) * 1024;
    const size_t recurrent = (1+depth)*32*MiB;
    const size_t uploads = 64*(hw.largest/512);
    const size_t draft = df ? 576*MiB + size_t(batch)*108*1024 +
        (size_t(ctx+16) + 4*std::min(ctx+16,4112))*8192 + size_t(ctx+16)*1536 : 0;
    return hw.fixed + 64*MiB + kv + recurrent + uploads + size_t(batch)*432*1024 + draft;
}

inline Plan choose(const Inputs& hw, const Request& r) {
    if (!hw.largest || !hw.experts) throw std::invalid_argument("Nano Auto: missing expert weights");
    if (r.context > hw.max_context) throw std::invalid_argument("Nano Auto: context exceeds model limit");
    if (r.force_mx && (!hw.mx || !hw.tc))
        throw std::invalid_argument("Nano Auto: --mx-prefill requires MXFP4 experts and SM80+");
    // All MX banks have the same size. pin_mx caps non-resident banks at 24 GiB.
    const size_t pinned = (24*GiB/hw.largest)*hw.largest;
    const size_t resident = hw.experts > pinned ? hw.experts-pinned : 0;
    const bool try_mx = hw.mx && hw.tc && (hw.pin_room || r.force_mx);
    const int first = r.context ? r.context : hw.max_context;
    for (int ctx = first; ctx >= 2; ctx = r.context || ctx <= 2048 ? 0 : std::max(2048, ctx/2)) {
        for (int depth : {r.no_draft ? 0 : (r.depth ? r.depth : 3), 0}) {
            if (!depth && r.explicit_draft) continue;
            for (bool mx : {true,false}) {
                if (mx ? !try_mx : r.force_mx) continue;
                const int cap = mx ? NemoChonk::max_batch : 256;
                if (r.batch > cap) continue;
                const int start = r.batch ? r.batch : std::min(ctx,cap);
                for (int batch = start; batch; batch = r.batch ? 0 : batch/2) {
                    const int rows = std::max(batch,depth+1);
                    const size_t base = overhead(hw,ctx,rows,depth,r.dflash);
                    if (base > hw.available || (mx && resident > hw.available-base)) continue;
                    // Do not displace experts to try an optional drafter. An explicit path
                    // opts into that trade-off even for partial GPU offload.
                    const bool local = depth && r.local_dflash &&
                        overhead(hw,ctx,rows,depth,true) + hw.experts <= hw.available;
                    const bool offload = hw.experts > hw.available-base;
                    const int threads = offload && hw.cpu_supported && hw.avx2 ?
                        std::clamp(hw.cores,0,16) : 0;
                    return {ctx,batch,threads,depth,mx,r.dflash || local,offload};
                }
            }
        }
    }
    throw std::invalid_argument("Nano Auto: no memory plan fits the requested context, batch and draft options");
}

enum class Mode { plain, lookup, dflash };

// Compare wall time per emitted token, including rejected drafts and the
// verifier. Keep trials local to a request since acceptance depends on text.
struct Rates {
    struct Sample {
        double ms = 0;
        int tokens = 0, rounds = 0;
        double cost() const { return ms/std::max(1,tokens); }
    } samples[3];
    Mode next(bool has_match, bool has_draft) const {
        const auto& base = samples[0];
        if (base.tokens < 6) return Mode::plain;
        Mode best = Mode::plain;
        double limit = base.cost()*0.97;
        for (Mode m : {Mode::lookup, Mode::dflash}) {
            if (m == Mode::lookup ? !has_match : !has_draft) continue;
            const auto& sample = samples[int(m)];
            if (sample.rounds < 4) return m;
            if (sample.cost() < limit) {
                best = m;
                limit = sample.cost();
            }
        }
        return best;
    }
    void add(Mode mode, double ms, int tokens) {
        auto& sample = samples[int(mode)];
        sample.ms += ms;
        sample.tokens += tokens;
        ++sample.rounds;
    }
};
}  // namespace strata::poly::nano_auto
