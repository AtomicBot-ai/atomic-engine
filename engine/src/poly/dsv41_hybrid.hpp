// Optional DSpark target verification. No CUDA dependencies in the CPU worker.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {
struct CpuExpert;

struct Dsv41HybridStats {
    int calls = 0, split = 0, groups = 0, routes = 0, hits = 0, hit_routes = 0;
    std::uint64_t bytes = 0, gu_bytes = 0;
    int gu_groups = 0, gu_routes = 0, gu_hits = 0, gu_hit_routes = 0;
    int gu_evictions = 0, gu_slots = 0, gu_occupied = 0;
    int joint_hits = 0, joint_routes = 0;  // Both the gate/up pair and down served from device memory.
    std::uint64_t gu_saved = 0;
    bool swap_pending = false;  // current verification has candidate observations
    int transfers() const { return groups - hits + 2 * (gu_groups - gu_hits); }
    double gu_stage_ms = 0, gu_copy_ms = 0, gu_kernel_ms = 0, gu_activation_ms = 0;
    double cpu_ms = 0, worker_ms = 0, stage_ms = 0, h2d_ms = 0, gpu_ms = 0, wait_ms = 0, merge_ms = 0;
};

// One group owns every use of a gate pointer, including repeated tokens.
// A call is only valid until join(). The next layer cannot reuse its inputs
// or trim the underlying GGUF pages before that barrier.
struct Dsv41Hybrid {
    // GGML weight types with an ordered Q8_K dot in both the CPU and CUDA lanes.
    // The extended formats use the single-row AVX2 reduction for every use.
    static constexpr bool extended_type(int type) {
        return type == 10 || type == 11 || type == 12 || type == 19 || type == 22;
    }
    static constexpr bool ordered_type(int type) {
        return type == 16 || type == 17 || type == 29 || extended_type(type);
    }
    static constexpr int prompt_tile = 16;
    static constexpr int width = 5120, hidden = 2304, max_routes = 36;
    static constexpr int q8k_bytes = hidden / 256 * 292;
    static constexpr int input_bytes = width / 256 * 292;
    struct Batch {
        const CpuExpert* jobs;
        const int* by;
        const int* starts;
        const float* x;
        int groups, rows, gate_type, down_type;
        std::size_t gate_bytes, down_bytes;
        float limit;
        // Only Q8_K rows assigned to this worker may be written here.
        // CPU rows become readable after gates_ready().
        std::uint8_t* down_q8k;
        const std::uint8_t* input_q8k;
        void (*quantize)(const float*, void*, std::int64_t);
    };
    struct Split {
        static constexpr int capacity = 64 * 6;
        bool on_gpu[capacity]{};
        bool down_only = false;
        bool gpu_gate[capacity]{};
        int copy_tasks = 0;
        // Unweighted results indexed by original route, never by completion order.
        float* output = nullptr;
    };
    virtual ~Dsv41Hybrid() = default;
    virtual const Split* submit(const Batch&, Dsv41HybridStats&) = 0;
    virtual const Split* submit_prompt(const Batch&) { return nullptr; }
    virtual void copy_gate_tile(int task) noexcept = 0;
    virtual void gates_ready(double elapsed_ms) = 0;
    virtual void join(double cpu_ms) = 0;
    virtual void drain() noexcept = 0;
    // Only after keep(), once every layer has joined, including all-CPU windows.
    virtual void after_verify(int /*kept*/) {}
};

#if defined(__linux__) || defined(STRATA_DS41_R2_CUDA)
// Passed by value to CUDA. Each entry is one packed route, including repeats.
struct Ds41RouteWeights {
    const std::uint8_t* ptr[Dsv41Hybrid::max_routes];
};
bool ds41_ordered_routes(bool gate_up, int type, const Ds41RouteWeights& weights,
                         const void* act, float* out, int routes, void* stream);
#endif

bool ds41_gate_up_q8k(int type, const std::uint8_t* w, const void* act, float* y,
                      int uses, bool xs_exact, void* stream);
bool ds41_prompt_down_q8k(int type, const std::uint8_t* w, const void* act, float* y,
                          int uses, int group_uses, void* stream);
bool ds41_down_q8k(int type, const std::uint8_t* w, const void* act, float* y,
                   int uses, bool xs_exact, void* stream);
}  // namespace strata::poly
