// DSpark 1214, one eager sequence. Keep the arithmetic independent of CUDA
// so boundary decisions can be tested without loading the model.
#pragma once
#include "dsv41_memory_plan.hpp"
#include "dsv41_prefill_batch.hpp"
#include <stdexcept>
#include <string>

namespace strata::poly::ds41_budget {
struct Weights {
    uint64_t target = 0, draft = 0, packed_host = 0;
    uint64_t experts = 0, draft_experts = 0, slot = 0, bf16_scratch = 0;
    uint64_t attention_pair = 0;
};

struct InsufficientVram : std::runtime_error { using std::runtime_error::runtime_error; };

struct Capacity {
    uint64_t ram = 0, floor = 0, vram = 0, reserve = GiB;
    int64_t expert_mib = -2;  // -2 automatic, -1 all mapped experts
    bool device_prefix = false;

    // DSpark and the elastic expert cache probe raw CUDA free bytes later.
    // Include the gap to the local budget in their whole-MiB reserve once.
    uint64_t clamp_local(uint64_t budget, uint64_t usage) {
        const uint64_t room = std::min(vram, budget - std::min(budget, usage));
        const uint64_t gap = (vram - room + MiB - 1) / MiB;
        vram -= std::min(vram, gap * MiB);
        return gap;
    }
};

struct Context {
    int tokens = 0;
    uint64_t host = 0, device = 0, transition = 0, candidates = 0;
    uint64_t draft_pages = 0, cache = 0;
    Plan memory;
};

inline int context_limit(uint64_t declared) {
    if (declared < 16) throw std::invalid_argument("DS41 needs deepseek41.context_length >= 16 in the first GGUF");
    return int(std::min<uint64_t>(declared, Ds41IndexLayout::limit));
}

// The three sources before L20 have ratio 2, L20 has ratio 1. Later
// indexers share those keys. DSpark owns three uncompressed FP16 rings.
inline Context footprint(int tokens, bool device_prefix) {
    const Ds41IndexLayout layout{tokens};
    if (!layout.supported()) throw std::invalid_argument("DS41 --max-context outside 16..1048576");
    const uint64_t n = tokens, rows = Ds41PrefillBatch::prompt_rows(tokens);
    const uint64_t compressed = 3 * (n / 2) + n;
    constexpr uint64_t kv = 512 * sizeof(uint16_t), key = 128 * sizeof(uint16_t);
    Context c;
    c.tokens = tokens;
    c.host = (device_prefix ? 0 : compressed * kv) + n * sizeof(int32_t);  // Engram history
    c.candidates = rows * (layout.list_bytes() + layout.key_bytes(128));
    // spark_workspace allocates the incoming scratch before retiring the
    // old one. Scores, block maxima, selected KV, slots, IDs and Engram
    // inputs exist in both layouts. The shortlist stays in place.
    const uint64_t workspace_row = (n + layout.maxima_stride()) * sizeof(float) +
        512 * (kv + 2 * sizeof(int32_t)) + 2 * (3 * 8 * 256) * sizeof(float);
    c.transition = (rows + 6) * workspace_row;
    c.device = compressed * (key + (device_prefix ? kv : 0)) + 3 * (n + 5) * kv +
        40 * std::min(n, 128 + rows) * kv + c.candidates + c.transition;
    return c;
}

inline Context choose_context(int requested, uint64_t declared, const Weights& w, const Capacity& cap) {
    const int limit = context_limit(declared);
    if (requested && (requested < 16 || requested > limit))
        throw std::invalid_argument("DS41 --max-context " + std::to_string(requested) +
            " exceeds the supported range 16.." + std::to_string(limit) + " (GGUF and CUDA indexer)");
    const auto mib = [](uint64_t bytes) { return std::to_string(bytes / MiB + (bytes % MiB != 0)); };
    // Keep the existing load allowance in plan(). DSpark experts are
    // mapped separately from the target's eviction list. Leave up to a
    // quarter of the remaining host cache for their file pages.
    const auto base = plan(cap.ram, cap.floor, w.packed_host);
    if (!base) throw std::runtime_error("DS41 insufficient RAM: " + mib(cap.ram) +
        " MiB available, need at least " + mib(host_floor(cap.ram, cap.floor) + 3 * GiB + w.packed_host) +
        " MiB for reserve, load, DSpark and expert cache before context");
    const uint64_t draft_pages = std::min(w.draft_experts, (base.experts - GiB) / 4);
    const uint64_t host_room = base.experts - draft_pages;
    const uint64_t all = ((w.experts + MiB - 1) / MiB) * MiB;
    if (cap.expert_mib < -2 || cap.expert_mib > int64_t(UINT64_MAX >> 20))
        throw std::invalid_argument("DS41 --ram-experts-mib outside supported range");
    const uint64_t asked = cap.expert_mib == -1 ? all :
        cap.expert_mib >= 0 ? uint64_t(cap.expert_mib) * MiB : 0;
    const uint64_t keep = std::max(GiB, cap.expert_mib == -2 && !requested ?
        std::min(all, host_room / 2) : asked);

    // Beside the matrix arena and context-dependent allocations, allow
    // 40 MiB staging, 128 MiB for shared/attention scratch, MMQ, logits,
    // small rings and allocator overhead, and the hybrid lane's 128+2 MiB.
    const uint64_t fixed = w.target + w.draft + w.bf16_scratch + (40 + 128 + 128 + 2) * MiB;
    const uint64_t reserve = std::max(GiB, cap.reserve);
    const uint64_t spare = cap.vram - std::min(cap.vram, fixed + reserve);
    // Leave room for draft projections and at least eight simultaneous
    // down groups. Auto shares spare VRAM with the elastic expert cache.
    const uint64_t minimum = 2 * std::max(24 * MiB, 8 * w.slot);
    const uint64_t cache = requested ? minimum : std::max(minimum, spare / 2);
    const auto fits = [&](const Context& c) {
        return keep <= host_room && c.host <= host_room - keep && c.device + cache <= spare;
    };
    Context chosen = footprint(requested ? requested : 16, cap.device_prefix);
    if (!fits(chosen)) {
        const auto prefix = requested ? "DS41 --max-context " + std::to_string(requested) + ": insufficient " :
                                        std::string("DS41 Auto: insufficient ");
        if (keep > host_room || chosen.host > host_room - keep)
            throw std::runtime_error(prefix + "RAM for context and expert cache: " + mib(host_room) +
                " MiB after reserves, need " + mib(chosen.host) + " MiB for context plus " + mib(keep) + " MiB for experts");
        throw InsufficientVram(prefix + "VRAM: " + mib(cap.vram) + " MiB available, need " +
            mib(fixed + reserve + cache + chosen.device) + " MiB including weights, DSpark, scratch, expert cache and reserve");
    }
    // Monotone even at the 16,384 candidate-buffer discontinuity. Keep
    // every token of an odd GGUF limit or an explicit request.
    int high = requested ? requested : limit;
    while (chosen.tokens < high) {
        const int mid = chosen.tokens + (high - chosen.tokens + 1) / 2;
        const auto trial = footprint(mid, cap.device_prefix);
        if (fits(trial)) chosen = trial;
        else high = mid - 1;
    }
    chosen.memory = plan(cap.ram, cap.floor, w.packed_host + draft_pages + chosen.host);
    chosen.memory.experts = cap.expert_mib == -2 ? std::min(chosen.memory.experts, all) : asked;
    chosen.cache = cache;
    chosen.draft_pages = draft_pages;
    return chosen;
}

// Keep placement unchanged when it fits. On VRAM pressure the two existing
// copy schedules can keep exact Q5_K pairs in pinned RAM and alternate two
// GPU slots. A host allocation failure cannot be improved by staging more.
inline Context place_context(int requested, uint64_t declared, const Weights& w,
                             const Capacity& cap, int forced = -1) {
    const auto attempt = [&](int layers) {
        Weights tmp = w;
        if (layers) {
            if (!w.attention_pair || w.attention_pair > w.target / layers)
                throw std::invalid_argument("DS41 staged attention requires 40 compatible Q5_K pairs");
            tmp.target -= (layers - 2) * w.attention_pair;
            tmp.packed_host += layers * w.attention_pair;
        }
        auto c = choose_context(requested, declared, tmp, cap);
        c.memory.staged_attention = layers;
        return c;
    };
    if (forced >= 0) return attempt(forced);
    if (!w.attention_pair) return attempt(0);
    for (int layers : {0, 12}) {
        try {
            return attempt(layers);
        } catch (const InsufficientVram&) {
            // Retry only when the GPU, rather than host RAM or the model, limits placement.
        }
    }
    return attempt(40);
}
}  // namespace strata::poly::ds41_budget
