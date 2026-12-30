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
    int staged_attention = 0;  // 1214 Q5_K layer pairs copied from pinned RAM
    explicit operator bool() const { return reserve != 0; }
    uint64_t checkpoint() const { return reserve ? reserve - GiB : 18 * GiB; }
    uint64_t ahead() const { return reserve ? reserve : 16 * GiB; }
    uint64_t sweep() const { return reserve ? reserve + 512 * MiB : 19 * GiB; }
};
inline Plan active{};

// Keep a 1 GiB gap between reclaim and the hard boundary, at least
// 8 GiB after a layer, and another 2 GiB for load-time host allocations.
inline uint64_t host_floor(uint64_t available, uint64_t requested_floor) {
    const uint64_t target = std::clamp<uint64_t>(available / 3, 9 * GiB, 20 * GiB);
    return std::max(requested_floor, target / (256 * MiB) * (256 * MiB));
}
inline Plan plan(uint64_t available, uint64_t requested_floor = 0, uint64_t occupied = 0) {
    const uint64_t floor = host_floor(available, requested_floor);
    if (available < 12 * GiB || floor > available - 3 * GiB || occupied > available - floor - 3 * GiB)
        return {};
    return {floor, (available - floor - 2 * GiB - occupied) / MiB * MiB};
}

// Gate and up occupy two adjacent slots, down occupies one. Keep the same
// tail and alignment in the GGUF budget, pinned staging and device arena.
constexpr size_t slot_stride(size_t bytes) {
    return bytes ? (bytes + 4096 + 255) / 256 * 256 : 0;
}
constexpr size_t expert_stride(size_t gate, size_t up, size_t down, bool split) {
    return slot_stride(split ? std::max({gate, up, down}) : gate + up + down);
}

// cudaMemGetInfo is sampled after dense, KV, draft and prefill allocations.
// Never charge these twice. Count matrix slots, not complete experts.
inline size_t room(size_t free, size_t floor, size_t stride, size_t cap) {
    return stride && free > floor ? std::min(cap, (free - floor) / stride) : 0;
}
constexpr size_t block = 32;
constexpr size_t max_entries = 40 * 384;
// The ordinary layout leaves a partial block above the reserve. Packing
// only needs to cover the missing bytes of the next full replacement block.
constexpr bool compact_adds_block(size_t free, size_t floor, size_t block_bytes, size_t saved) {
    return block_bytes && free > floor && saved >= block_bytes - (free - floor) % block_bytes;
}
inline size_t grow(size_t used, size_t limit, size_t free, size_t floor, size_t stride,
                   size_t lanes, size_t count) {
    if (!lanes || count >= max_entries || used >= limit) return 0;
    const size_t n = std::min({block, max_entries - count, (limit - used) / lanes});
    // A partial block is necessarily last. Do not grow it in-place.
    return n && room(free, floor, stride, n * lanes) == n * lanes ? n : 0;
}
}  // namespace strata::poly::ds41_budget
