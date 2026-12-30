#pragma once

#include "muse_cpu.hpp"
#include "muse_preset.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <algorithm>
#include "strata/quant/types.hpp"
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strata::poly::muse {

constexpr uint64_t MiB = 1ull << 20;
// Zero means no measured paired FFN profile. The 3060 has a separate
// optional DFlash2 path with the ordinary two-warp kernel.
constexpr int paired_attention_warps(std::string_view gpu) {
    if (gpu == "NVIDIA GeForce RTX 4090") return 1;
    if (gpu == "NVIDIA GeForce RTX 3090" || gpu == "NVIDIA GB10") return 2;
    if (gpu == "NVIDIA GeForce RTX 5090" || gpu == "NVIDIA GeForce RTX 5060 Ti") return 8;
    return 0;
}

struct AutoPlan {
    int resident = 52;
    uint64_t pinned = 0, tiles = 0;
    bool cache = false;
};

// The measured 4K profile already includes the sliding rings, the DFlash2
// ring and the attention score buffer. Only global KV grows with history.
// Budget the *whole* request even if CUDA maps pages lazily in cover().
inline uint64_t context_extra(const GgufFile& file, int context) {
    auto field = [&](const char* key) {
        const auto* v = file.get(std::string("muse-glimmer.attention.") + key);
        return v ? v->u : 0;
    };
    const auto* pattern = file.get("muse-glimmer.attention.sliding_window_pattern");
    if (!pattern || pattern->items.size() != 52 || field("head_count") != 32 ||
        field("head_count_kv") != 2 || field("key_length") != 128 || field("value_length") != 128 ||
        field("sliding_window") != 2048)
        throw std::invalid_argument("Muse Auto: unsupported attention geometry");
    const auto global = std::count_if(pattern->items.begin(), pattern->items.end(),
                                      [](const auto& layer) { return !layer.u; });
    // Gemma4::alloc_caches allocates a separate FP16 array per K and V.
    // Round each to a 2 MiB mapping unit, including a partial final page.
    constexpr uint64_t page = 2 * MiB;
    const uint64_t bytes = uint64_t(context) * 2 * 128 * sizeof(uint16_t);
    const uint64_t kv_extra = 2 * global * (((bytes + page - 1) / page - 1) * page);
    // assign_scratch uses up to 16M scores, or one complete row if wider.
    const uint64_t score_row = uint64_t(context) * 32 * sizeof(float);
    return kv_extra + (score_row > 64 * MiB ? score_row - 64 * MiB : 0);
}

// Probe the actual inputs of every projection. A GGUF can mix formats
// even within a layer, and down uses a different inner dimension.
template<class Takes>
inline bool supports_prefill(const GgufFile& file, Takes takes) {
    for (int layer = 0; layer < 52; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".ffn_";
        for (const auto* name : {"gate.weight", "up.weight", "down.weight"}) {
            const auto* t = file.find(prefix + name);
            const int cols = *name == 'd' ? 19968 : 6656;
            if (!t || t->shape.size() < 2 || t->shape[0] != uint64_t(cols) ||
                t->elements() != 6656ull * 19968 || !takes(t->type, cols)) return false;
        }
    }
    return true;
}

constexpr size_t wide_threshold = 8192;

// A server can alternate short and long requests in the same context.
// Keep explicit graph opt-in available outside the measured Auto ranges.
constexpr int graph_last_position(std::string_view gpu, std::string_view mode) {
    if (!paired_attention_warps(gpu)) return 0;
    if (mode == "1") return INT32_MAX;
    if (mode != "auto") return 0;
    return gpu == "NVIDIA GeForce RTX 3090" ? 1024 : 16384 - 8;
}

constexpr bool fast_projection_requested(std::string_view mode, int batch, bool host, bool mmq) {
    return (mode == "auto" || mode == "1") && batch == 512 && !host && mmq;
}

// The dense projection uses the ordinary MMQ input and GGUF weights.
// Partial batches and other tensor shapes stay on the regular MMQ kernel.
constexpr bool xxs_projection(int rows, int type, int in, int out) {
    return rows == 512 && type == int(quant::Type::IQ2_XXS) &&
           ((in == 6656 && out == 19968) || (in == 19968 && out == 6656));
}

// SWA changes the summation order. Keep the previously checked verifier
// and context, independent of which device can run the dense projections.
constexpr bool checked_swa(std::string_view gpu, int context, int batch, int warps) {
    return gpu == "NVIDIA GeForce RTX 5090" && context == 16384 && batch == 512 && warps == 8;
}

// Server weights and upload slots are fixed for the worker lifetime.
// Reserve for the longest request with room for at least one output.
inline size_t prompt_capacity(bool serving, int context, size_t input) {
    return serving ? size_t(context - 1) : input;
}

// The original budget covers 128 rows. Allow 1.5 MiB per additional row
// including sliding KV, taps and MMQ, plus the 128-row MMQ input allocation.
inline uint64_t prompt_extra(int batch, bool mmq) {
    return (mmq ? 10 * MiB : 0) + std::max(0, batch - 128) * (3 * MiB / 2);
}

inline uint64_t weight_budget(uint64_t free, uint64_t total, int reserve_mib, uint64_t extra_context) {
    const uint64_t floor = uint64_t(std::max(768, reserve_mib)) * MiB;
    const uint64_t headroom = 1536 * MiB + floor;
    if (free <= headroom || total <= headroom) return 0;
    const auto extra = total > 8192 * MiB ? total - 8192 * MiB : 0;
    const auto base = std::min(free - headroom, 4736 * MiB + extra);
    return base > extra_context ? base - extra_context : 0;
}

inline uint64_t target_bytes(const GgufFile& file) {
    auto field = [&](const char* key) {
        const auto* v = file.get(std::string("muse-glimmer.") + key);
        return v ? v->u : 0;
    };
    if (field("block_count") != 52 || field("embedding_length") != 6656 || field("feed_forward_length") != 19968)
        throw std::invalid_argument("Muse Auto requires the 52-layer 30B GGUF");
    uint64_t used = 0;
    for (const auto& t : file.tensors()) {
        if (t.name == "token_embd.weight") continue;
        const auto bytes = tensor_payload_bytes(t);
        if (!bytes || bytes > file.file_size() - used)
            throw std::invalid_argument("Muse Auto cannot size " + t.name);
        used += bytes;
    }
    return used;
}

// Resident native IQ2 weights and MMQ, no drafter. Subtract context_extra first.
// Account for all KV pages, prompt scratch and allocator overhead in addition
// to the caller's free-memory reserve. A forced prompt batch is never reduced.
struct ResidentTarget {
    int rows = 0;
    uint64_t budget = 0;
};

inline ResidentTarget resident_target(uint64_t free, uint64_t weights, int reserve_mib, int fixed_rows,
                                      bool wide = false) {
    const auto reserve = uint64_t(std::max(768, reserve_mib)) * MiB;
    if (wide && (!fixed_rows || fixed_rows == 512) && free >= 2048 * MiB && weights <= free - 2048 * MiB) {
        const auto overhead = reserve + 320 * MiB + prompt_extra(512, true) - prompt_extra(128, true);
        if (free >= overhead && weights <= free - overhead) return {512, free - overhead};
    }
    for (int rows : {128, 32}) {
        if (fixed_rows && fixed_rows != rows) continue;
        const auto overhead = reserve + (rows == 128 ? 320 : 190) * MiB;
        if (free >= overhead && weights <= free - overhead) return {rows, free - overhead};
    }
    return {};
}

// A small shortfall on a tight memory budget can be covered by streaming the last
// two FFNs. place() also charges both upload slots and checks pinned RAM.
inline ResidentTarget staged_target(uint64_t free, uint64_t weights, int reserve_mib, uint64_t ram) {
    const auto small = resident_target(free, 0, reserve_mib, 32);
    if (ram < 9216 * MiB || !small.budget || weights <= small.budget ||
        weights - small.budget > 128 * MiB) return {};
    return small;
}

// WDDM. The OS keeps part of the physical reserve
// outside the CUDA allocation budget. Require space in both budgets.
// Smaller batches remove the MMQ workspace and shrink the score buffer.
inline ResidentTarget wddm_target(uint64_t physical, uint64_t allocatable, uint64_t weights,
                                  int reserve_mib, int fixed_rows, int context) {
    const uint64_t reserve = uint64_t(std::max(768, reserve_mib)) * MiB;
    if (context < 2 || context > 4096 || physical < reserve || allocatable < 128 * MiB) return {};
    const auto usable = std::min(physical - reserve, allocatable - 128 * MiB);
    for (int rows : {32, 8}) {
        if (fixed_rows && fixed_rows != rows) continue;
        const uint64_t workspace = (rows == 8 ? 168 : context <= 1280 ? 164 : 208) * MiB;
        if (usable >= workspace && weights <= usable - workspace)
            return {rows, usable - workspace};
    }
    return {};
}

// Optional physical reading on WDDM. Zero means unavailable, so the
// compact WDDM plan and any speculative widening are both disabled.
inline ResidentTarget prefill_target(uint64_t allocatable, std::optional<uint64_t> physical, uint64_t weights,
                                     int reserve_mib, int fixed, int context, uint64_t extra, bool wide) {
    const auto free = std::min(allocatable, physical.value_or(allocatable));
    const auto plan = resident_target(free > extra ? free - extra : 0, weights, reserve_mib, fixed,
                                      wide && context >= 512);
    if (!physical || plan.rows > 32) return plan;
    return wddm_target(*physical, allocatable, weights, reserve_mib, fixed, context);
}

// DFlash weights are separate from the target. Only widen a resident
// placement if both still fit after charging the wider prompt workspace.
constexpr bool fits_with_draft(uint64_t budget, uint64_t target, uint64_t draft) {
    return budget >= target && draft <= budget - target;
}

// A suffix on the host needs two device upload slots. The IQ4_XS
// conversion also needs one packed slot. Recompute the cost at every cut.
inline AutoPlan place(const GgufFile& file, uint64_t budget, uint64_t available, bool cpu, int requested = -1) {
    uint64_t used = target_bytes(file);
    AutoPlan plan;
    uint64_t largest = 0, packed = 0;
    for (;;) {
        if (used + 2 * largest + packed <= budget && (requested < 0 || plan.resident == requested)) break;
        if (plan.resident == 0 || requested >= plan.resident)
            throw std::runtime_error("Muse Auto: insufficient free VRAM for this placement. "
                                     "Reduce --max-context or choose a smaller quant.");
        --plan.resident;
        for (const auto* matrix : {"gate", "up", "down"}) {
            const auto name = "blk." + std::to_string(plan.resident) + ".ffn_" + matrix + ".weight";
            const auto* t = file.find(name);
            if (!t || t->elements() != 6656ull * 19968)
                throw std::invalid_argument("Muse Auto: missing or invalid " + name);
            const auto bytes = tensor_payload_bytes(*t);
            used -= bytes;
            largest = std::max(largest, bytes);
            if (cpu && t->type == 23) {
                packed = t->elements() / 2048 * sizeof(Tile);
                plan.pinned += packed;
            } else {
                plan.pinned += bytes;
            }
            if (cpu && (tileable(t->type) || t->type == 21))
                plan.tiles += t->elements() / 256 * sizeof(IqTile);
        }
    }
    if (plan.pinned) {
        // Keep the host reserve even when optional caches are disabled.
        if (available < plan.pinned + 8192 * MiB)
            throw std::runtime_error("Muse Auto: not enough available RAM for pinned FFN weights and 8 GiB reserve");
        plan.cache = available >= plan.pinned + plan.tiles + 8192 * MiB;
    }
    return plan;
}

// The single-device Auto worker calls Engine::open on the same thread.
// Consume once in load_geometry, before either weight placement pass.
inline thread_local uint64_t next_spread_bytes = 0;

inline uint64_t spread_bytes(const GgufFile& file, const AutoPlan& plan, uint64_t budget) {
    if (plan.resident != 50 || !plan.pinned) return 0;
    uint64_t largest = 0;
    for (const auto* part : {"gate", "up", "down"}) {
        const auto suffix = std::string(".ffn_") + part + ".weight";
        const auto* a = file.find("blk.25" + suffix);
        const auto* b = file.find("blk.50" + suffix);
        const auto* c = file.find("blk.51" + suffix);
        // The exchange must leave both the pinned and dense byte counts unchanged.
        if (!a || !b || !c || a->shape != b->shape || a->type != b->type) return 0;
        largest = std::max<uint64_t>(largest, std::max(tensor_payload_bytes(*a), tensor_payload_bytes(*c)));
    }
    const auto bytes = target_bytes(file) - plan.pinned + 3 * largest;
    return bytes <= budget ? bytes : 0;
}

} // namespace strata::poly::muse
