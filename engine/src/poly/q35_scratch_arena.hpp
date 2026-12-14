#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace poly_scratch {

// Sizes and offsets are float counts. Sixty-four floats give 256-byte alignment.
template <size_t A, size_t B>
struct Plan {
    std::array<size_t, A> a{};
    std::array<size_t, B> b{};
    size_t total = 0;
};

inline size_t plus(size_t a, size_t b) {
    if (b > std::numeric_limits<size_t>::max() - a)
        throw std::overflow_error("scratch arena overflow");
    return a + b;
}

inline size_t aligned(size_t value) {
    return plus(value, 63) & ~size_t(63);
}

template <size_t N>
size_t offsets(const std::array<size_t, N>& sizes, std::array<size_t, N>& at) {
    size_t size = 0;
    for (size_t i = 0; i < N; ++i) {
        at[i] = size;
        size = plus(size, aligned(sizes[i]));
    }
    return size;
}

template <size_t A, size_t B>
Plan<A, B> plan(const std::array<size_t, A>& a, const std::array<size_t, B>& b) {
    Plan<A, B> result;
    const size_t a_size = offsets(a, result.a);
    const size_t b_size = offsets(b, result.b);
    result.total = std::max(a_size, b_size);
    return result;
}

// PLE needs both its value and gated output. The draft join needs
// two hidden vectors. Each phase can reuse the complete layer workspace.
inline Plan<1, 2> qwen4_phases(size_t layer, size_t hidden, size_t value) {
    auto layout = plan(std::array<size_t, 1>{plus(hidden, hidden)}, std::array<size_t, 2>{value, hidden});
    layout.total = std::max(layout.total, aligned(layer));
    return layout;
}

// PLE uses value, gated output, gate and norm together. The same norm
// must also coexist with the two hidden vectors in the draft join.
// Put it last, beyond both layouts, even for an unaligned hidden size.
inline Plan<1, 4> qwen4_mix_phases(size_t layer, size_t hidden, size_t value) {
    auto layout = plan(std::array<size_t, 1>{plus(hidden, hidden)},
                       std::array<size_t, 4>{value, hidden, hidden, hidden});
    layout.total = std::max(layout.total, aligned(layer));
    return layout;
}

} // namespace poly_scratch
