#pragma once

#include "strata/poly/kernels.hpp"

namespace strata::poly {

#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
// One writer per ordered direct-cache pull. The caller clears these counters
// before replay and reads them only after the last pull joins the main stream.
struct FarPullStats {
    uint64_t calls, empty, experts, bytes;
};

// Same contract as far_pull. compact uses a fixed grid irrespective of the
// maximum number of assignments. stats may be null. A split transfer
// uses two consecutive 16-byte-aligned ranges on the same stream.
void far_direct_pull(const FarFetch* fetch, const int* count, int most, size_t bytes, void* stream,
                     bool compact, FarPullStats* stats, size_t offset = 0);

/// Host launch parameters for Qwen4 (1..15 rows of 8 picks). All pointers are device-accessible.
struct FarHybrid {
    ExpertBell* bell;
    uint32_t* seq;
    const float* x;
    float* hx;
    const float* weights;
    void* zero;
    int layer, dim, cpu_cap, min_fetch;
};

/// As far_plan() for 256 experts and 1..128 picks, with a pinned mirror for every expert. Updates the layer's
/// slots, scores (initially zero) and spare stack depth *available. spare may be null when the stack is empty.
/// Keep tab separate from slots. Run far_pull() on the same stream before using the updated slots or tab.
/// With hybrid, cold singleton misses beyond the spare slots may go to the CPU. Their tab entries point
/// to the zero expert. Merge once via bell_add after the GPU sum or scatter_iq before it. A single
/// job transfers only its input row. Optional picks accumulates all router uses, including CPU jobs.
void far_cache_plan(void** slots, const void* const* far, const int32_t* ids, int rr, uint8_t* stage, size_t stride,
                    void** tab, FarFetch* fetch, int* count, float* scores, void* const* spare, int* available,
                    void* stream, const FarHybrid* hybrid = nullptr, int32_t* picks = nullptr);
#endif

}  // namespace strata::poly
