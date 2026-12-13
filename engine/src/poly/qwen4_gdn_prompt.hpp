#pragma once

#include <cstddef>

namespace strata::poly {

// CUDA Qwen4 prompt only. A false result leaves inputs, history and state
// untouched, so the caller can reuse the same scratch for the stock path.
bool q4_gdn_prompt_fused(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                         const float* alpha_in, const float* beta_in, int ab_stride,
                         const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                         float* state, const float* o_norm, float* out,
                         void* work, size_t work_bytes,
                         int s_dim, int v_heads, int k_heads, int rows, float eps,
                         bool sigmoid_gate, void* stream);

}  // namespace strata::poly
