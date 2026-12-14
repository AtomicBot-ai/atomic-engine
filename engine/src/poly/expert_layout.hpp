// Expert strides are whole quant blocks. Each layer must also leave the next
// one aligned for the CUDA kernels that issue 16-byte vector loads.
#pragma once

#include <cstddef>
#include <cstdint>
#include <numeric>

namespace strata::poly {

constexpr size_t expert_stride(size_t bytes, size_t gate_block, size_t up_block, size_t down_block = 1) {
    const size_t unit = std::lcm(std::lcm(gate_block, up_block), std::lcm(down_block, size_t(16)));
    return (bytes + unit - 1) / unit * unit;
}

// Offsets alone cannot prove alignment if the base or down projection is shifted.
constexpr bool aligned_expert_base(uintptr_t base, size_t down_offset) {
    return base != 0 && base % 16 == 0 && down_offset % 16 == 0;
}

}  // namespace strata::poly
