#pragma once

#include <cstddef>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace strata::poly {

// Preserve even explicit default values such as --window 0 and --draft-cache-boost 1.
struct Qwen4Overrides {
    bool window = false, stage_next = false, stage_read = false, boost = false, swaps = false;
};

struct Qwen4Plan {
    bool enabled = false;
    bool hybrid = false;
    bool spare = false;
};

inline bool poly_auto_enabled(bool requested, const char* all, const char* q4, bool is_qwen4) {
    if (is_qwen4 && q4) return std::strcmp(q4, "1") == 0;
    return requested || (all && std::strcmp(all, "1") == 0);
}

inline bool qwen4_direct_ple(std::uint64_t bytes, std::uint64_t budget) {
    return budget && bytes > budget;
}

// Admission estimate, not the allocation limit. Leave at least 6 GiB for
// model, prompt buffers (including 512 MiB staging) and expert slots.
// The engine sizes the actual cache after allocating weights and scratch.
inline std::size_t qwen4_direct_min_mib(int reserve_mib, int stage_read_mib) {
    const auto reserve = std::size_t(std::max(512, reserve_mib));
    const auto extra_stage = std::size_t(std::max(512, stage_read_mib) - 512);
    return 6 * 1024 + reserve + extra_stage;
}

inline Qwen4Plan qwen4_plan(std::size_t free_mib, double gbps, bool direct_ple = false,
                            int reserve_mib = -1, int stage_read_mib = -1) {
    if (free_mib < qwen4_direct_min_mib(reserve_mib, stage_read_mib) ||
        !std::isfinite(gbps) || gbps <= 0.) return {};
    // A 1 MiB miss takes ~58 us at 18 GB/s. Above this rate a single
    // CPU job can cost more than transferring the weights to the GPU.
    const bool slow_link = gbps < 18.;
    // On small cards with cheap transfers, preserve the original target
    // allocation and wide speculative windows instead of favouring MTP.
    // With more cache, fewer layers have enough misses to hide a CPU job.
    const bool roomy = free_mib >= 9216;
    return {true, slow_link && !roomy, slow_link || direct_ple || roomy};
}

} // namespace strata::poly
