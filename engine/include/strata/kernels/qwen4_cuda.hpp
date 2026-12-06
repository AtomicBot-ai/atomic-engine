#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/q4_lite_shape.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

// Only these CUDA implementations need a second compiled shape for Poly.
// Keep the ordinary symbols and geometry available to every other model.
namespace strata::kernels::qwen4 {
decltype(kernels::fused_gr_supported) fused_gr_supported;
decltype(kernels::fused_gr_check) fused_gr_check;
decltype(kernels::fused_gr_read_multi) fused_gr_read_multi;
decltype(kernels::qsa_decode_attn_batch) qsa_decode_attn_batch;
decltype(kernels::qsa_prompt_attn_batch) qsa_prompt_attn_batch;
}  // namespace strata::kernels::qwen4
