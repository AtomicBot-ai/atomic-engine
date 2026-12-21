// Q8_1 activation arithmetic for the split CPU/CUDA IQ expert path.
#pragma once

#include <cstdint>

namespace strata::poly::detail {

// Private CPU layout. Each scale is rounded through binary16, then widened for AVX2.
// The IQ dots never read the sum field of CUDA's block_q8_1.
struct IqQ81Block {
    float scale[8];
    int8_t qs[256];
};

// Activate one 32-value Nano tile and write one private Q8_1 group.
void nano_activate_q81(float* tile, IqQ81Block& block, int group);

void quantize_iq_q81(const float* x, void* dst, int64_t n);

template <int Type>
void iq_q81_rows(int n, int rows, float* out, const void* w, const void* const* a);
template <int Type>
void iq_q81_one(int n, float* out, const void* w, const void* a);

}  // namespace strata::poly::detail
