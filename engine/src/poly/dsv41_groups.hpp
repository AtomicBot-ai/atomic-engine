// Counts at the CPU worker dispatch point, scoped to a single verification call.
#pragma once

#include "dsv41_hybrid.hpp"

#include <cstdlib>
#ifdef __linux__
#include <functional>
#endif
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace strata::poly {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
namespace detail {
struct Dsv41Dots {
    void (*iq1m_one)(int, float*, const void*, const void*);
    using Rows = void (*)(int, int, float*, const void*, const void* const*);
    Rows iq1m_rows, iq2xs_rows, iq2xxs_rows;
};
extern const Dsv41Dots ds41_avx2;
#ifdef STRATA_DS41_R2_CUDA
extern const Dsv41Dots ds41_scalar_order_avx2;
#endif
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
extern const Dsv41Dots ds41_vnni;
#ifdef STRATA_DS41_R2_CUDA
extern const Dsv41Dots ds41_scalar_order_vnni;
#endif
#endif
}  // namespace detail
#endif

struct Dsv41Groups {
    int calls = 0, routes = 0, groups = 0;
    int iq1_layers = 0, iq1_fast = 0, iq1_checks = 0;
    double cpu_ms = 0, iq1_ms = 0, xxs_ms = 0, xs_ms = 0;
    int xxs_matrices = 0, xs_matrices = 0;
    int xxs_fast = 0, xs_fast = 0, iq2_checks = 0;
    int gpu_layers = 0, gpu_rows = 0, gpu_mm = 0;
    bool allow_hybrid = true, allow_gu = false;
    Dsv41Hybrid* hybrid = nullptr;
    Dsv41HybridStats hybrid_stats;
    std::uint64_t attention_bytes = 0;
    static bool enabled(const char* key) {
        const char* v = std::getenv(key);
        return v && v[0] == '1' && v[1] == 0;
    }
    const bool trace = enabled("STRATA_POLY_DS41_EXPERT_TRACE");
    const bool fast = enabled("STRATA_POLY_DS41_IQ1M");
    // A diagnostic request can independently select CPU IQ2 and a warm
    // DSpark weight cache on the serving thread. Never change process env
    // or the GPU graph configuration between requests.
    static inline thread_local int probe = -1;
    const bool iq2 = probe < 0 ? enabled("STRATA_POLY_DS41_IQ2") : (probe & 1) != 0;
    const bool gpu = enabled("STRATA_POLY_DS41_GPU_BATCH");
    // A CPU probe leaves the draft and the GPU graph untouched. Bit 0 selects
    // the dedicated verification team, bit 1 selects independent down tiles.
    static inline thread_local int cpu_probe = -1;
    const bool tiles = cpu_probe < 0 ? enabled("STRATA_POLY_DS41_EXPERT_TILES") : (cpu_probe & 2) != 0;
    int worker_count = 0, tile_layers = 0, tile_jobs = 0;
    double gate_up_ms = 0, down_ms = 0;
    std::uint64_t output_mark = 14695981039346656037ull;
    static inline thread_local Dsv41Groups* current = nullptr;
    static bool batch(int n) { return current && current->gpu && n > 1 && n <= 6; }
    Dsv41Groups() { current = this; }
    ~Dsv41Groups() { current = nullptr; }
    Dsv41Groups(const Dsv41Groups&) = delete;
};

// Mapped experts, one session on the serving thread. Identity is
// the stable gate address in the read-only GGUF. No weight data is retained.
struct CpuExpert;
struct Dsv41Memory {
    struct Entry {
        unsigned last_decode = 0;
        // Only past demand. A device hit is a hint for host eviction,
        // never proof of residency when executing a later batch.
        uint64_t seen = 0;
        float heat = 0;
        bool device = false;
#ifdef __linux__
        std::uint64_t bytes = 0;
#endif
        unsigned char history = 0;  // bit 0 is the last completed verification
        int dropped = -1;  // phase of most recent explicit eviction, -1 if touched since
    };
    struct Counters {
        std::uint64_t calls = 0, groups = 0, new_groups = 0, returned[3]{}, return_bytes = 0;
        std::uint64_t absent_returned = 0, absent_other = 0, samples = 0, bad_samples = 0;
        std::uint64_t trims = 0, hot_trims = 0, released = 0, dropped_decode = 0, ranked = 0;
        std::uint64_t cpu_faults = 0, affected_faults = 0;
        double trim_ms = 0;
#ifdef __linux__
        std::uint64_t peak_after_dispatch = 0;
#endif
    } stats;
    struct Snapshot {
        std::uint32_t faults;
        std::uint64_t working;
#ifdef __linux__
        std::uint64_t minor, major;
#endif
    };
#ifdef __linux__
    // File cache is reclaimable on Linux. MemAvailable alone cannot enforce
    // the engine's budget for file mappings, even inside a cgroup.
    std::uint64_t live_bytes = 0;
    std::function<void()> after_experts;
    bool held(const std::uint8_t* key) const;
    static bool linux_requested();
    static std::uint64_t linux_budget(std::uint64_t configured, std::uint64_t available,
                                      std::uint64_t reserve);
#endif
    static inline thread_local Dsv41Memory* active = nullptr;
    Dsv41Hybrid* prompt_lane = nullptr;
    const void* owner;
    unsigned request = 0;
    bool forecast = false;
    bool direct_vram = false;
    uint64_t step = 0;
    float demand(const Entry&) const;
    float retention(const std::uint8_t*) const;
    int phase = -1;
    bool trace = false, prefer = false, affected = false;
    // Opt-in similarity lookup. Keys are short-lived fingerprints of token
    // windows. They can only affect the eviction order, never routing or KV.
    static constexpr int history_size = 4;
    struct Pattern {
        std::vector<std::uint64_t> grams;
        unsigned id = 0;
    } pending, history[history_size];
    bool select_history = false;
    unsigned match = 0;
    void predict(const std::vector<std::int32_t>& ids);
    void record();
    Snapshot initial{};
    std::unordered_map<const std::uint8_t*, Entry> state;

    Dsv41Memory(const void* engine, bool eligible);
    Dsv41Memory(const Dsv41Memory&) = delete;
    ~Dsv41Memory() { if (active == this) active = nullptr; }
    static Snapshot snapshot(bool working = true);
#if defined(_WIN32) || defined(__linux__)
    static bool in_working_set(const std::uint8_t* src, std::size_t bytes);
#endif
#ifdef STRATA_DS41_R2_CUDA
    static std::uint64_t cache_available(std::uint64_t effective);
#endif
    void change(int next);
    float priority(const std::uint8_t* key) const;
    void drop(const std::uint8_t* key);
    std::uint32_t visit(const CpuExpert* jobs, const int* order, const int* runs, int count,
                        std::uint64_t bytes, bool verification);
    void finish(std::uint32_t before);
};
}  // namespace strata::poly
