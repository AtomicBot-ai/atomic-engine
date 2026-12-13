#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

// One Qwen4 row, 16 query heads, 2 KV heads, HD256. steps[3] holds
// the live selection count on device. Scratch is measured in floats.
bool q4_qsa_verify_tc(const float* q, const uint16_t* keys, const uint16_t* values,
                      const int* ids, const int* steps, float* out, float* scratch,
                      size_t scratch_floats, void* stream);

}  // namespace strata::poly
