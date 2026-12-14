// src/poly/host_res_alloc.hpp - host residual buffer allocation with pinned-first + pageable fallback,
// lock-loop headroom checks, and host-registration overlap detection.
#pragma once

#include "host_budget.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::poly {

struct HostResDenied {
    const char* reason;
    size_t requested;
};

// Host-side buffer for Engine::read() residual packs (`h_res_`).
//
// Tries page-locked (`cudaMallocHost`) memory first so the healthy default path stays byte-identical
// and keeps full async H2D/D2H overlap.  When a large single pinned allocation (up to kReadBytes = 2 GiB)
// is refused by the driver (for example Windows WDDM returning cudaErrorAlreadyMapped / "resource already
// mapped" or cudaErrorMemoryAllocation when --lock-experts + --basinkv + vision hold pinned/system RAM),
// retries at exact `need_rows` if rounded up, then falls back cleanly to pageable host memory.
// Always resets (ptr, rows, pinned, bytes) before releasing or reallocating so a failure can never leave
// a non-zero row count paired with a null pointer.
struct HostResBuffer {
    HostResBuffer() = default;
    HostResBuffer(const HostResBuffer&) = delete;
    HostResBuffer& operator=(const HostResBuffer&) = delete;

    float* ptr = nullptr;
    int rows = 0;
    bool pinned = false;
    size_t bytes = 0;
    HostBudget* charged = nullptr;  // Engine owns the budget until after release().

    template <class FreePinned, class FreePageable>
    void release(FreePinned&& free_pinned, FreePageable&& free_pageable) noexcept {
        float* const p = ptr;
        const bool was_pinned = pinned;
        ptr = nullptr;
        rows = 0;
        pinned = false;
        const size_t held = bytes;
        HostBudget* const owner = charged;
        charged = nullptr;
        bytes = 0;
        if (!p) return;
        if (was_pinned) free_pinned(p);
        else free_pageable(p);
        if (owner) owner->release(HostUse::scratch, held);
    }

    template <class AllocPinned, class FreePinned, class AllocPageable, class FreePageable, class OnFallback>
    float* ensure(int need_rows, int max_rows, size_t row_bytes, AllocPinned&& alloc_pinned,
                  FreePinned&& free_pinned, AllocPageable&& alloc_pageable, FreePageable&& free_pageable,
                  OnFallback&& on_fallback, HostBudget* budget = nullptr) {
        if (need_rows <= 0 || max_rows < need_rows || row_bytes == 0)
            throw std::invalid_argument("invalid host residual buffer geometry");
        if (ptr && rows >= need_rows) return ptr;

        release(free_pinned, free_pageable);

        const int64_t rounded = ((int64_t(need_rows) + 4095) / 4096) * 4096;
        const int want_rows = (int) std::min<int64_t>(max_rows, rounded);

        auto calc_bytes = [&](int r) -> size_t {
            const size_t ur = (size_t) r;
            if (ur > std::numeric_limits<size_t>::max() / row_bytes)
                throw std::overflow_error("host residual buffer size overflow");
            return std::max<size_t>(ur * row_bytes, size_t(256));
        };

        const size_t want_bytes = calc_bytes(want_rows);
        // A budget refusal is an admission failure. Only driver allocation failures
        // can trigger a retry. Keep the reservation through the pageable fallback.
        const char* reason = nullptr;
        if (budget && !budget->acquire(HostUse::scratch, want_bytes, &reason))
            throw HostResDenied{reason, want_bytes};
        struct Reservation {
            HostBudget* budget;
            size_t reserved;
            ~Reservation() { if (budget && reserved) budget->release(HostUse::scratch, reserved); }
        } reservation{budget, want_bytes};
        void* p = nullptr;
        int count = want_rows;
        int err = alloc_pinned(&p, want_bytes);
        if ((err || !p) && want_rows > need_rows) {
            count = need_rows;
            p = nullptr;
            err = alloc_pinned(&p, calc_bytes(count));
        }
        const size_t actual = calc_bytes(count);
        const bool page_locked = !err && p;
        if (!page_locked) {
            on_fallback(actual, err);
            p = alloc_pageable(actual);
            if (!p) throw std::runtime_error("out of host RAM for prompt residual buffer (" +
                                             std::to_string(actual) + " bytes)");
        }
        ptr = (float*) p;
        rows = count;
        pinned = page_locked;
        bytes = actual;
        charged = budget;
        reservation.reserved -= actual;  // refund any unused rounding
        return ptr;
    }
};

// Returns true iff allocating and pinning `piece_bytes` in the background --lock-experts loop leaves at
// least `floor_bytes` of available RAM for subsequent requests (prompt staging, checkpoints, vision).
inline bool lock_loop_has_headroom(size_t avail_bytes, size_t floor_bytes, size_t piece_bytes) noexcept {
    return avail_bytes > floor_bytes && (avail_bytes - floor_bytes) >= piece_bytes;
}

// Returns true iff half-open address intervals [a_lo, a_lo + a_len) and [b_lo, b_lo + b_len) overlap.
// Zero-length ranges never overlap; upper bounds saturate safely without unsigned wrap.
inline bool host_ranges_overlap(uintptr_t a_lo, size_t a_len, uintptr_t b_lo, size_t b_len) noexcept {
    if (a_len == 0 || b_len == 0) return false;
    const uintptr_t max_u = std::numeric_limits<uintptr_t>::max();
    const uintptr_t a_last = (a_len - 1 > max_u - a_lo) ? max_u : (a_lo + (a_len - 1));
    const uintptr_t b_last = (b_len - 1 > max_u - b_lo) ? max_u : (b_lo + (b_len - 1));
    return a_lo <= b_last && b_lo <= a_last;
}

// Checks whether [base, base + bytes) overlaps any already-registered MirrorPiece in `pieces`.
template <class PieceRange>
inline bool host_range_overlaps_registered(const PieceRange& pieces, const void* base, size_t bytes) noexcept {
    if (!base || bytes == 0) return false;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
    for (const auto& p : pieces) {
        if (!p.base || !p.registered || p.bytes == 0) continue;
        if (host_ranges_overlap(lo, bytes, reinterpret_cast<uintptr_t>(p.base), p.bytes)) return true;
    }
    return false;
}

}  // namespace strata::poly
