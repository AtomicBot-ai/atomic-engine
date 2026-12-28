#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::poly::ds41_budget {
constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t GiB = 1024 * MiB;

// One DS41 --serve process, one mapped model. Published once before model
// construction. Library callers and fixed research profiles stay opt-out.
struct Plan {
    uint64_t reserve = 0;
    uint64_t experts = 0;
    explicit operator bool() const { return reserve != 0; }
    uint64_t checkpoint() const { return reserve ? reserve - GiB : 18 * GiB; }
    uint64_t ahead() const { return reserve ? reserve : 16 * GiB; }
    uint64_t sweep() const { return reserve ? reserve + 512 * MiB : 19 * GiB; }
};
inline Plan active{};

// Keep a 1 GiB gap between reclaim and the hard boundary, at least
// 8 GiB after a layer, and another 2 GiB for load-time host allocations.
inline Plan plan(uint64_t available, uint64_t requested_floor = 0) {
    const uint64_t target = std::clamp<uint64_t>(available / 3, 9 * GiB, 20 * GiB);
    const uint64_t floor = std::max(requested_floor, target / (256 * MiB) * (256 * MiB));
    if (available < 12 * GiB || floor > available - 3 * GiB) return {};
    return {floor, (available - floor - 2 * GiB) / MiB * MiB};
}

// Keep about five sixteenths of installed RAM free for the OS and
// applications, rounded to GiB to ignore firmware reservations. Low free
// RAM caps this request, never the existing 9 GiB minimum or load guard.
inline uint64_t auto_floor(uint64_t physical, uint64_t available) {
    if (!physical || available < 12 * GiB) return 0;
    const auto target = std::clamp<uint64_t>((physical / 16 * 5 + GiB / 2) / GiB, 9, 20);
    return std::min(target * GiB, (available - 3 * GiB) / MiB * MiB);
}

// A complete expert needs three matrix slots. Budget the draft, staging
// and late allocations before committing to an optional frequency profile.
inline bool can_seed(size_t free, size_t total, size_t reserve, size_t minimum_slots) {
    return free >= reserve + total / 32 + (128 + 512 + minimum_slots * 4) * MiB;
}

// cudaMemGetInfo is sampled after dense, KV, draft and prefill allocations.
// Never charge these twice. Count matrix slots, not complete experts.
inline size_t room(size_t free, size_t floor, size_t stride, size_t cap) {
    return stride && free > floor ? std::min(cap, (free - floor) / stride) : 0;
}
constexpr size_t block = 32;
constexpr size_t max_entries = 40 * 384;
inline size_t grow(size_t used, size_t limit, size_t free, size_t floor, size_t stride,
                   size_t lanes, size_t count) {
    if (!lanes || count >= max_entries || used >= limit) return 0;
    const size_t n = std::min({block, max_entries - count, (limit - used) / lanes});
    // A partial block is necessarily last. Do not grow it in-place.
    return n && room(free, floor, stride, n * lanes) == n * lanes ? n : 0;
}
}  // namespace strata::poly::ds41_budget
