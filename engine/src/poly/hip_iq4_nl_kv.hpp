#pragma once

#include "strata/poly/kernels.hpp"

namespace strata::poly {

// IQ4_NL uses the same 18-byte layout as Q4_0. The attention reader gets
// the exact signed table values and the original half scale, without rounding
// them a second time. A null source expands previously saved packed rows.
void hip_iq4_nl_kv(const float* src, block_q4_0* packed, int8_t* codes, uint16_t* scales,
                   int width, int rows, int64_t pos, const long long* at, void* stream);

}  // namespace strata::poly
