// Counts at the CPU worker dispatch point, scoped to a single verification call.
#pragma once

#include "dsv41_hybrid.hpp"

#include <cstdlib>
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
extern const Dsv41Dots ds41_scalar_order_avx2;
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
extern const Dsv41Dots ds41_vnni;
extern const Dsv41Dots ds41_scalar_order_vnni;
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
        unsigned char history = 0;  // bit 0 is the last completed verification
        int dropped = -1;  // phase of most recent explicit eviction, -1 if touched since
    };
    struct Counters {
        std::uint64_t calls = 0, groups = 0, new_groups = 0, returned[3]{}, return_bytes = 0;
        std::uint64_t absent_returned = 0, absent_other = 0, samples = 0, bad_samples = 0;
        std::uint64_t trims = 0, hot_trims = 0, released = 0, dropped_decode = 0, ranked = 0;
        std::uint64_t cpu_faults = 0, affected_faults = 0;
        double trim_ms = 0;
    } stats;
    struct Snapshot {
        std::uint32_t faults;
        std::uint64_t working;
    };
    static inline thread_local Dsv41Memory* active = nullptr;
    Dsv41Hybrid* prompt_lane = nullptr;
    const void* owner;
    unsigned request = 0;
    bool forecast = false;
    // Ranking of decode pages only, independent of routing and read-ahead.
    bool keep_cpu = false, auto_keep = false;
    void choose_retention();
    bool rank_cpu() const { return keep_cpu && phase == 1; }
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
    static bool in_working_set(const uint8_t* data, size_t bytes);
    void change(int next);
    float priority(const std::uint8_t* key) const;
    void drop(const std::uint8_t* key);
    std::uint32_t visit(const CpuExpert* jobs, const int* order, const int* runs, int count,
                        std::uint64_t bytes, bool verification);
    void finish(std::uint32_t before);
};
}  // namespace strata::poly
