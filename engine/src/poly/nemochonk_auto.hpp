#pragma once

#include "nemochonk.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <optional>
#include <stdexcept>

namespace strata::poly::nano_auto {

// Tekken control IDs for Nano. A forced close consumes one normal output
// slot, then the model gets up to reserve tokens for the answer (including EOS).
struct AnswerBudget {
    static constexpr int open = 34, close = 35, end_inst = 4;
    int boundary = -1;
    bool thinking = false;

    // Resolve for each GEN, not from the context window or the first turn.
    // Auto keeps the last quarter for the marker and answer. A quarter
    // smaller than two slots cannot hold both. Explicit zero opts out.
    static int reserve_for(int limit, bool automatic, std::optional<int> requested) {
        return requested.value_or(automatic ? std::max(0, limit / 4 - 1) : 0);
    }

    AnswerBudget(int limit, int reserve, const int32_t* prompt, size_t size) {
        if (!reserve || limit < 3) return;
        boundary = std::max(1, limit - reserve - 1);
        // A resumed turn may already be inside reasoning. Never inherit
        // the state of an older turn across an instruction or EOS.
        while (size) {
            const int id = prompt[--size];
            if (id == end_inst || id == NemoChonk::eos || id == close) break;
            if (id == open) { thinking = true; break; }
        }
    }

    void observe(int token) {
        if (token == open) thinking = true;
        if (token == close) thinking = false;
    }

    bool force_close(int count) const { return thinking && count == boundary; }

    int proposals(int count, int n) const {
        // Verification commits up to n proposals plus one bonus token.
        return count < boundary ? std::min(n, boundary - count - 1) : n;
    }
};

constexpr size_t MiB = size_t(1) << 20;
constexpr size_t GiB = 1024*MiB;

// CUDA free memory and the process's local segment can describe different
// limits. Apply the driver reserve once, after taking the smaller limit.
inline size_t segment_room(uint64_t budget, uint64_t used) {
    return used < budget ? size_t(budget-used) : 0;
}

// The ledger has already deducted the device reserve. The driver's free
// reading has not. Neither can grant more room than the other.
inline size_t cache_room(size_t ledger, size_t free, size_t reserve) {
    return std::min(ledger, segment_room(free, reserve));
}

// Lay out the permanent CUDA tensors twice, once to size the allocation
// and once to bind it. Keep cudaMalloc's 256-byte alignment for each view.
struct FixedLayout {
    size_t used = 0;
    size_t take(size_t bytes, size_t limit) {
        const size_t pad = (256 - used % 256) % 256;
        if (used > limit || pad > limit-used || bytes > limit-used-pad)
            throw std::runtime_error("Nano fixed tensors exceed allocation");
        const size_t offset = used + pad;
        used = offset + bytes;
        return offset;
    }
};

inline size_t upload_bytes(size_t largest) {
    return 64*(largest/512);  // two 32-expert slots
}

// Inputs are host-side facts, independent of the GGUF filename and device name.
// available excludes the same driver reserve used by Device.
struct Inputs {
    size_t available = 0, fixed = 0, experts = 0, largest = 0;
    int cores = 0, max_context = 0;
    bool mx = true, iq2s = false, cpu_supported = false;
    bool tc = false, avx2 = false, vnni = false, pin_room = false;
    bool iq_streamable = false;
    bool iq_large = false;
    bool auto_iq = false;  // exact wide kernels and sufficient upload headroom
#ifdef STRATA_GPU_METAL
    int staged_layers = 0;
#endif
};
struct Request {
    int context = 0, batch = 0, depth = 0;
    bool force_mx = false, no_draft = false, explicit_draft = false;
    bool dflash = false, local_dflash = false;
    bool manual_offload = false;
    bool balance_cache = false;
};
struct Plan {
    int context, batch, threads, depth;
    bool mx, dflash, cache;
    bool auto_iq = false;
};

// Score one or more full prefixes at a time. A speculative tree needs all
// its rows together so that the ancestor remapping can run before selection.
constexpr size_t expert_row = 10*4096;
inline size_t scratch_floats(int rows, int ctx, int depth) {
    return std::max(size_t(rows)*expert_row, size_t(depth+1)*ctx);
}
inline int score_rows(int rows, int ctx, int depth, int stride) {
    return int(scratch_floats(rows,ctx,depth)/stride);
}

// Upper bound for the common Nano intermediates (including the Q8 workspace,
// 2048 selected positions per row and both upload slots). Device still checks
// every allocation. A DFlash cache has four local windows and one global layer.
inline size_t overhead(const Inputs& hw, int ctx, int batch, int depth, bool df) {
    const size_t kv = size_t(ctx) * (ctx > 2048 ? 20 : 16) * 1024;
    const size_t recurrent = (1+depth)*32*MiB;
    const size_t uploads = upload_bytes(hw.largest);
    const size_t draft = df ? 576*MiB + size_t(batch)*108*1024 +
        (size_t(ctx+16) + 4*std::min(ctx+16,4112))*8192 + size_t(ctx+16)*1536 : 0;
    const size_t extra = (scratch_floats(batch,ctx,depth)-size_t(batch)*expert_row)*sizeof(float);
    return hw.fixed + extra + 64*MiB + kv + recurrent + uploads + size_t(batch)*432*1024 + draft;
}

// Optional large-batch MMVQ for MXFP4 banks that exceed the pin budget.
// Keep all routing, recurrent and projection kernels on the ordinary path.
constexpr int stream_batch = 4096;
inline bool iq_prefill_enabled() {
    const char* value = std::getenv("POLY_NANO_IQ_PREFILL");
    return value && value[0] == '1' && !value[1];
}
inline bool stream_mx() {
#ifdef STRATA_GPU_METAL
    return false;
#else
    const char* value = std::getenv("POLY_NANO_MX_STREAM");
    return value && value[0] == '1' && !value[1];
#endif
}

// Opt in to wider IQ2 batches only for an offloaded, draft-free model.
inline bool stream_iq() {
    const char* value = std::getenv("POLY_NANO_IQ_STREAM");
    return value && value[0] == '1' && !value[1];
}

// A supplied switch (even 0) selects the original manual combination.
inline bool auto_iq_candidate(const Inputs& hw, const Request& r) {
    // A discovered sidecar can only load when all experts fit. The
    // partial-cache check below already excludes that placement.
    return hw.auto_iq && hw.pin_room && hw.iq_streamable && hw.iq2s && hw.tc &&
           !hw.mx && !r.force_mx && !r.batch && !r.depth && !r.explicit_draft &&
           !r.dflash && !r.manual_offload &&
           !std::getenv("POLY_NANO_IQ_STREAM") && !std::getenv("POLY_NANO_IQ_PREFILL") &&
           hw.available > hw.fixed && hw.experts > hw.available - hw.fixed;
}

inline Plan choose(const Inputs& hw, const Request& r) {
    if (!hw.largest || !hw.experts) throw std::invalid_argument("Nano Auto: missing expert weights");
    if (hw.max_context > NemoChonk::max_context || hw.max_context < 2 ||
        (r.context && (r.context < 2 || r.context > hw.max_context)))
        throw std::invalid_argument("Nano Auto: context exceeds model limit");
    if (r.force_mx && (!hw.mx || !hw.tc))
        throw std::invalid_argument("Nano Auto: --mx-prefill requires MXFP4 experts and SM80+");
    // All MX banks have the same size. pin_mx caps page-locked banks at 24 GiB.
    const size_t pinned = (24*GiB/hw.largest)*hw.largest;
    const size_t resident = hw.experts > pinned ? hw.experts-pinned : 0;
    const bool try_mx = hw.mx && hw.tc && (hw.pin_room || r.force_mx);
    const int first = r.context ? r.context : hw.max_context;
    const bool automatic_iq = auto_iq_candidate(hw, r);
    // With no fixed window, preserve MX prefill and full residency when
    // possible. Remember the largest partial plan if neither fits.
    std::optional<Plan> fallback;
    for (int ctx = first; ctx >= 2; ctx = r.context || ctx <= 2048 ? 0 : std::max(2048, ctx/2)) {
        for (int depth : {r.no_draft ? 0 : (r.depth ? r.depth : 3), 0}) {
            if (!depth && r.explicit_draft) continue;
            for (bool mx : {true,false}) {
                if (mx ? !try_mx : r.force_mx) continue;
                const bool stream = !mx && hw.mx && !depth && !r.dflash && stream_mx();
                // Preserve the 256-row plan on RAM-constrained hosts. The
                // overhead check below can still halve the batch for VRAM.
                const bool iq = automatic_iq || (hw.iq_streamable && hw.iq2s && hw.tc && hw.pin_room &&
                    r.no_draft && !r.dflash && !mx && hw.available > hw.fixed &&
                    hw.experts > hw.available-hw.fixed && stream_iq());
                const int cap = stream && ctx >= stream_batch ?
                    stream_batch : (mx || stream || iq) ? NemoChonk::max_batch : 256;
                if (r.batch > cap) continue;
                // Reuse resident IQ weights across more tokens only when all
                // experts still fit. Keep explicit batches and draft plans intact.
                const bool big = hw.iq_large && r.no_draft && !r.dflash && !r.batch && !mx && ctx >= 1024 &&
                    overhead(hw,ctx,1024,0,false) + hw.experts <= hw.available;
                const int start = big ? 1024 : r.batch ? r.batch : std::min(ctx,cap);
                // An odd context cap must still get the ordinary 256-row
                // fallback if the last larger IQ batch does not fit.
                for (int batch = start; batch; batch = r.batch ? 0 :
                        automatic_iq && batch > 256 ? std::max(256,batch/2) : batch/2) {
                    const int rows = std::max(batch,depth+1);
                    const size_t base = overhead(hw,ctx,rows,depth,r.dflash);
                    if (base > hw.available || (mx && resident > hw.available-base)) continue;
                    // A wider prompt must leave a working set for decode.
                    // Budget one token's routed experts across all banks.
                    // The ordinary <=256 path remains available on tight cards.
                    if (automatic_iq && r.balance_cache && batch > 256 &&
                        hw.available - base < (hw.experts / 512) * 10) continue;
                    // Do not displace experts to try an optional drafter. An explicit path
                    // opts into that trade-off even for partial GPU offload.
                    const bool local = depth && r.local_dflash &&
                        overhead(hw,ctx,rows,depth,true) + hw.experts <= hw.available;
                    const bool offload = hw.experts > hw.available-base;
                    const int threads = offload && hw.cpu_supported && hw.avx2 ?
                        std::clamp(hw.cores,0,16) : 0;
                    Plan plan{ctx,batch,threads,depth,mx,r.dflash || local,offload,automatic_iq && batch > 256};
                    const bool can_reside = hw.experts <= hw.available-hw.fixed;
                    if (r.context || ((!can_reside || !offload) && (!try_mx || mx))) return plan;
                    if (!fallback || (mx && !fallback->mx)) fallback = plan;
                }
            }
        }
    }
    if (fallback) return *fallback;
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
    Mode next(bool has_match, bool has_draft, int warmup = 6, int trials = 4) const {
        const auto& base = samples[0];
        if (base.tokens < warmup) return Mode::plain;
        Mode best = Mode::plain;
        double limit = base.cost()*0.97;
        for (Mode m : {Mode::lookup, Mode::dflash}) {
            if (m == Mode::lookup ? !has_match : !has_draft) continue;
            const auto& sample = samples[int(m)];
            if (sample.rounds < trials) return m;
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
