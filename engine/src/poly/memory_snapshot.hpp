// Worker memory measurements. Fields describe overlapping views, never add them to process RSS.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>

namespace strata::poly {

// A fixed, previously allocated upload buffer can be restored by exact
// size. Keep spare room for allocator rounding above the device reserve.
inline constexpr uint64_t kUploadRestoreSlack = uint64_t(8) << 20;

enum class MemoryMode { off, stats, shadow, automatic };

struct MemoryConfig {
    MemoryMode mode;
    bool trace;
};

inline MemoryConfig parse_memory_config(const char* value) noexcept {
    // Balance silently by default. Explicit auto keeps the diagnostic stream
    // used by benchmarks and operators, including before/after samples.
    if (!value || !*value) return {MemoryMode::automatic, false};
    if (std::strcmp(value, "auto") == 0) return {MemoryMode::automatic, true};
    if (std::strcmp(value, "stats") == 0) return {MemoryMode::stats, true};
    if (std::strcmp(value, "shadow") == 0) return {MemoryMode::shadow, true};
    return {MemoryMode::off, false};  // off, 0 and unrecognized overrides
}

inline MemoryConfig memory_config() noexcept {
    static const auto config = parse_memory_config(std::getenv("STRATA_POLY_MEMORY"));
    return config;
}

inline MemoryMode memory_mode() noexcept { return memory_config().mode; }
inline bool memory_trace() noexcept { return memory_config().trace; }
inline bool memory_enabled() noexcept { return memory_mode() != MemoryMode::off; }
inline bool memory_auto() noexcept { return memory_mode() == MemoryMode::automatic; }

// Optional byte counts, except for the parked conversation count. A missing measurement is not zero.
struct MemorySnapshot {
    int device = -1;
    std::optional<bool> unified, elastic;
    bool incomplete = false;
    std::optional<uint64_t> gpu_free;
    std::optional<uint64_t> gpu_total;
    std::optional<uint64_t> gpu_allocated;
    std::optional<uint64_t> gpu_budget;
    std::optional<uint64_t> gpu_usage;
    std::optional<uint64_t> gpu_reserve;
    std::optional<uint64_t> gpu_pool;
    std::optional<uint64_t> gpu_experts;
    std::optional<uint64_t> gpu_kv;
    std::optional<uint64_t> gpu_prompt;
    std::optional<uint64_t> gpu_prompt_loan;
    std::optional<uint64_t> gpu_stage;
    std::optional<uint64_t> gpu_stage_reclaimable;
    std::optional<uint64_t> gpu_stage_retired;
    std::optional<uint64_t> gpu_arena;
    std::optional<uint64_t> gpu_tracked;
    std::optional<uint64_t> gpu_expert_reclaimable;

    std::optional<uint64_t> host_tracked;
    std::optional<uint64_t> host_mirror;
    std::optional<uint64_t> host_mirror_duplicate;
    std::optional<uint64_t> host_marks;
    std::optional<uint64_t> host_residual;
    std::optional<uint64_t> host_scratch_reclaimable;
    std::optional<uint64_t> host_expert_pool;
    std::optional<uint64_t> mapped_model;
    std::optional<uint64_t> cpu_tiles;
    std::optional<uint64_t> cpu_tiles_reclaimable;
    std::optional<uint64_t> host_ffn;
    std::optional<uint64_t> host_cold_lut;

    std::optional<uint64_t> chat_active;
    std::optional<uint64_t> chat_parked;
    std::optional<uint64_t> chat_pinned;
    std::optional<uint64_t> chat_prefix;
    std::optional<uint64_t> chat_limit;
    std::optional<uint64_t> chat_parked_count;

    std::optional<uint64_t> ram_available;
    std::optional<uint64_t> ram_total;
    std::optional<uint64_t> host_commit_free;
    std::optional<uint64_t> process_rss;
    std::optional<uint64_t> process_private;
    std::optional<uint64_t> host_limit;
    std::optional<uint64_t> host_charged;
    std::optional<uint64_t> ram_reserve;
    std::optional<uint64_t> commit_reserve;

    template<class Visit>
    void fields(Visit visit) const {
        visit("gpu_free", gpu_free);
        visit("gpu_total", gpu_total);
        visit("gpu_allocated", gpu_allocated);
        visit("gpu_budget", gpu_budget);
        visit("gpu_usage", gpu_usage);
        visit("gpu_reserve", gpu_reserve);
        visit("gpu_pool", gpu_pool);
        visit("gpu_experts", gpu_experts);
        visit("gpu_kv", gpu_kv);
        visit("gpu_prompt", gpu_prompt);
        visit("gpu_prompt_loan", gpu_prompt_loan);
        visit("gpu_stage", gpu_stage);
        visit("gpu_stage_reclaimable", gpu_stage_reclaimable);
        visit("gpu_stage_retired", gpu_stage_retired);
        visit("gpu_arena", gpu_arena);
        visit("gpu_tracked", gpu_tracked);
        visit("gpu_expert_reclaimable", gpu_expert_reclaimable);
        visit("host_tracked", host_tracked);
        visit("host_mirror", host_mirror);
        visit("host_mirror_duplicate", host_mirror_duplicate);
        visit("host_marks", host_marks);
        visit("host_residual", host_residual);
        visit("host_scratch_reclaimable", host_scratch_reclaimable);
        visit("host_expert_pool", host_expert_pool);
        visit("mapped_model", mapped_model);
        visit("cpu_tiles", cpu_tiles);
        visit("cpu_tiles_reclaimable", cpu_tiles_reclaimable);
        visit("host_ffn", host_ffn);
        visit("host_cold_lut", host_cold_lut);
        visit("chat_active", chat_active);
        visit("chat_parked", chat_parked);
        visit("chat_pinned", chat_pinned);
        visit("chat_prefix", chat_prefix);
        visit("chat_limit", chat_limit);
        visit("chat_parked_count", chat_parked_count);
        visit("ram_available", ram_available);
        visit("ram_total", ram_total);
        visit("host_commit_free", host_commit_free);
        visit("process_rss", process_rss);
        visit("process_private", process_private);
        visit("host_limit", host_limit);
        visit("host_charged", host_charged);
        visit("ram_reserve", ram_reserve);
        visit("commit_reserve", commit_reserve);
    }
};

} // namespace strata::poly
