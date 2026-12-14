// Qwen4 CUDA subset of PolyStrata draft_head_q4.cuh at 0903bdb96a62.
// Atomic orders packing, activation quantization and projection on one stream.
// The optional fused shortlist uses the same stream and the Atomic DfTop merge.
// Layout of planar Q4_0 draft head (`dst_q4`, `nb = n_in / 32`):
//   - codes  [0 .. align256(n_rows * n_in / 2)):  16 bytes (uint4) per 32-element block, standard ggml Q4_0 nibble
//     order (byte i low nibble = q[i], high nibble = q[i + 16], unsigned 0..15 representing (q - 8) * d).
//   - scales [codes_bytes .. +align256(n_rows * nb * 2)):  uint16_t IEEE FP16 scale bits per 32-element block.
//
// Activation scratch (`act_buf`, for up to `max_cols` columns):
//   - xq        [max_cols][n_in] int8_t
//   - xd        [max_cols][nb]   float
//   - xsum_neg8 [max_cols][nb]   int32_t  (-8 * sum_{k=0..31} xq[c][b*32+k])
//
#pragma once

#include "draft_head_q4.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::poly {
namespace {

inline size_t dhq4_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline cudaStream_t dhq4_cs(void* s) { return static_cast<cudaStream_t>(s); }

inline void dhq4_launched(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__constant__ int8_t kDhq4Iq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

template <typename T>
__device__ __forceinline__ T dhq4_ldg(const T* p) {
#if defined(__HIPCC__)
    return *p;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ float dhq4_f16_bytes(const uint8_t* p) {
    const uint16_t bits = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float dhq4_bf16f(uint16_t h) {
    return __uint_as_float((uint32_t) h << 16);
}

__device__ __forceinline__ void dhq4_k4_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ int dhq4_warp_sum_i32(int x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

__device__ __forceinline__ float dhq4_warp_sum_f32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

__device__ __forceinline__ float dhq4_warp_max_f32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, 32));
    return x;
}

// Dequantize one 32-element block `b` of row `src_r` from any supported GGUF format into `v[32]`.
__device__ __forceinline__ void dhq4_dequant_block32(const uint8_t* __restrict__ src, uint32_t src_type, int n_in,
                                                     int64_t src_r, int b, float (&v)[32]) {
    const int nb = n_in >> 5;
    if (src_type == 0u) {   // F32
        const float* p = reinterpret_cast<const float*>(src) + (size_t) src_r * n_in + (size_t) b * 32u;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = p[i];
    } else if (src_type == 1u) {   // F16
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src) + (size_t) src_r * n_in + (size_t) b * 32u;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = __half2float(__ushort_as_half(p[i]));
    } else if (src_type == 30u) {   // BF16
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src) + (size_t) src_r * n_in + (size_t) b * 32u;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = dhq4_bf16f(p[i]);
    } else if (src_type == 6u) {   // Q5_0: 22 B / 32
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 22u;
        const float d = dhq4_f16_bytes(blk);
        const uint32_t qh = (uint32_t) blk[2] | ((uint32_t) blk[3] << 8) | ((uint32_t) blk[4] << 16) |
                            ((uint32_t) blk[5] << 24);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blk[6 + j];
            const int lo = (byte & 15) | (int) (((qh >> j) & 1u) << 4);
            const int hi = (byte >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4);
            v[j] = d * (float) (lo - 16);
            v[j + 16] = d * (float) (hi - 16);
        }
    } else if (src_type == 8u) {   // Q8_0: 34 B / 32
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 34u;
        const float d = dhq4_f16_bytes(blk);
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = d * (float) (int8_t) blk[2 + i];
    } else if (src_type == 12u) {   // Q4_K: 144 B / 256
        const int sb = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 144u;
        const float d = dhq4_f16_bytes(blk);
        const float dmin = dhq4_f16_bytes(blk + 2);
        uint8_t s0, m0;
        dhq4_k4_scale_min(sb, blk + 4, s0, m0);
        const float sc = d * (float) s0;
        const float mn = dmin * (float) m0;
        const uint8_t* qs = blk + 16 + 32 * (sb >> 1);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int qv = (sb & 1) ? (qs[l] >> 4) : (qs[l] & 15);
            v[l] = sc * (float) qv - mn;
        }
    } else if (src_type == 13u) {   // Q5_K: 176 B / 256
        const int sb = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 176u;
        const float d = dhq4_f16_bytes(blk);
        const float dmin = dhq4_f16_bytes(blk + 2);
        uint8_t s0, m0;
        dhq4_k4_scale_min(sb, blk + 4, s0, m0);
        const float sc = d * (float) s0;
        const float mn = dmin * (float) m0;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48 + 32 * (sb >> 1);
        const uint8_t hmask = (uint8_t) (1u << sb);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int qv = ((sb & 1) ? (qs[l] >> 4) : (qs[l] & 15)) + ((qh[l] & hmask) ? 16 : 0);
            v[l] = sc * (float) qv - mn;
        }
    } else if (src_type == 14u) {   // Q6_K: 210 B / 256
        const int sb = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 210u;
        const float d = dhq4_f16_bytes(blk + 208);
        const int half = sb >> 2, q_grp = sb & 3;
        const uint8_t* ql = blk + half * 64;
        const uint8_t* qh = blk + 128 + half * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int lo = (q_grp & 1) ? ql[l + 32] : ql[l];
            const int q = ((q_grp & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * q_grp)) & 3) << 4);
            v[l] = d * (float) sc[(l >> 4) + 2 * q_grp] * (float) (q - 32);
        }
    } else if (src_type == 20u) {   // IQ4_NL: 18 B / 32
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 18u;
        const float d = dhq4_f16_bytes(blk);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blk[2 + j];
            v[j] = d * (float) kDhq4Iq4Nl[byte & 15];
            v[j + 16] = d * (float) kDhq4Iq4Nl[byte >> 4];
        }
    } else if (src_type == 23u) {   // IQ4_XS: 136 B / 256
        const int ib = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 136u;
        const float d = dhq4_f16_bytes(blk);
        const uint16_t sh = (uint16_t) blk[2] | ((uint16_t) blk[3] << 8);
        const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t* qs = blk + 8 + ib * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = qs[j];
            v[j] = dl * (float) kDhq4Iq4Nl[byte & 15];
            v[j + 16] = dl * (float) kDhq4Iq4Nl[byte >> 4];
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = 0.0f;
    }
}

// One thread per 32-element output block: gathers `vocab_dev[out_r]` (or `out_r`), dequantizes, and packs planar Q4_0.
__global__ void dhq4_pack_kernel(const uint8_t* __restrict__ src, uint32_t src_type, int n_in, int64_t src_rows,
                                 const int32_t* __restrict__ vocab_dev, int64_t out_rows,
                                 uint4* __restrict__ codes_u4, uint16_t* __restrict__ scales) {
    const int nb = n_in >> 5;
    const int64_t bi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= out_rows * nb) return;
    const int64_t out_r = bi / nb;
    const int b = (int) (bi % nb);
    const int64_t src_r = vocab_dev ? (int64_t) vocab_dev[out_r] : out_r;
    if (src_r < 0 || src_r >= src_rows) {
        codes_u4[bi] = make_uint4(0u, 0u, 0u, 0u);
        scales[bi] = 0u;
        return;
    }

    if (src_type == 2u) {   // Already Q4_0: exact lossless repack into planar (codes, scales)
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 18u;
        scales[bi] = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const uint8_t* q = blk + 2;
        uint32_t w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int o = k * 4;
            w[k] = (uint32_t) q[o] | ((uint32_t) q[o + 1] << 8) | ((uint32_t) q[o + 2] << 16) |
                   ((uint32_t) q[o + 3] << 24);
        }
        codes_u4[bi] = make_uint4(w[0], w[1], w[2], w[3]);
        return;
    }

    float v[32];
    dhq4_dequant_block32(src, src_type, n_in, src_r, b, v);

    // ggml quantize_row_q4_0_ref: d = mx / -8.0f where |mx| = max |v_i|; q = clamp(floor(v / d + 8.5), 0, 15)
    float amax = 0.0f, mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float a = fabsf(v[i]);
        if (a > amax) {
            amax = a;
            mx = v[i];
        }
    }
    const float d = mx / -8.0f;
    const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
    scales[bi] = __half_as_ushort(__float2half(d));

    uint32_t w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int q0 = (int) (v[i] * inv + 8.5f);
        int q1 = (int) (v[i + 16] * inv + 8.5f);
        q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
        q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
        const uint32_t byte = (uint32_t) (q0 | (q1 << 4));
        w[i >> 2] |= byte << ((i & 3) * 8);
    }
    codes_u4[bi] = make_uint4(w[0], w[1], w[2], w[3]);
}

// Quantizes x[ncols][n_in] into planar int8 xq, float xd, and precomputed int32 xsum_neg8 = -8 * sum(xq_block).
// Grid: dim3((nb + 7) / 8, ncols), Block: 256 (8 warps, 1 warp per 32-element block).
template<bool Pdl = false>
__global__ void __launch_bounds__(256) dhq4_quant_act_kernel(const float* x, int n_in, int8_t* xq, float* xd,
                                                             int32_t* xsum_neg8) {
    if constexpr (Pdl) {
        kernels::pdl_trigger();
        kernels::pdl_wait();
    }
    const int nb = n_in >> 5;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int col = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (blk >= nb) return;

    const float v = x[(size_t) col * n_in + (size_t) blk * 32u + lane];
    const float amax = dhq4_warp_max_f32(fabsf(v));
    const float d = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    xq[(size_t) col * n_in + (size_t) blk * 32u + lane] = (int8_t) q;
    const int qsum = dhq4_warp_sum_i32(q);
    if (lane == 0) {
        xd[(size_t) col * nb + blk] = d;
        xsum_neg8[(size_t) col * nb + blk] = -8 * qsum;
    }
}

__device__ __forceinline__ int dhq4_dp4a_block(const uint4 w, const int32_t (&x)[8], int init_sum) {
    int s = init_sum;
    s = STRATA_DP4A((int) (w.x & 0x0F0F0F0Fu), x[0], s);
    s = STRATA_DP4A((int) (w.y & 0x0F0F0F0Fu), x[1], s);
    s = STRATA_DP4A((int) (w.z & 0x0F0F0F0Fu), x[2], s);
    s = STRATA_DP4A((int) (w.w & 0x0F0F0F0Fu), x[3], s);
    s = STRATA_DP4A((int) ((w.x >> 4) & 0x0F0F0F0Fu), x[4], s);
    s = STRATA_DP4A((int) ((w.y >> 4) & 0x0F0F0F0Fu), x[5], s);
    s = STRATA_DP4A((int) ((w.z >> 4) & 0x0F0F0F0Fu), x[6], s);
    s = STRATA_DP4A((int) ((w.w >> 4) & 0x0F0F0F0Fu), x[7], s);
    return s;
}

// Specialized fast single-column GEMV for n_in == 2048 (embedded MTP): entire quantized x fits in lane registers
// (20 regs/lane), 8 warps/CTA, 4 pipelined rows per warp per iteration.
template<bool Pdl = false>
__global__ void __launch_bounds__(256) dhq4_gemv_k2048_c1_kernel(const uint4* __restrict__ codes_u4,
                                                                 const uint16_t* __restrict__ scales,
                                                                 const int32_t* xq_i32, const float* xd,
                                                                 const int32_t* xsum_neg8, int64_t n_rows, float scale,
                                                                 float* y) {
    constexpr int kNb = 64;
    constexpr int kRowsPerWarp = 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row0 = ((int64_t) blockIdx.x * 8 + warp) * kRowsPerWarp;
    if (row0 >= n_rows) return;

    uint4 w0[kRowsPerWarp], w1[kRowsPerWarp];
    uint16_t h0[kRowsPerWarp], h1[kRowsPerWarp];
#pragma unroll
    for (int u = 0; u < kRowsPerWarp; ++u) {
        const int64_t r = (row0 + u < n_rows) ? (row0 + u) : (n_rows - 1);
        w0[u] = dhq4_ldg(codes_u4 + (size_t) r * kNb + lane);
        w1[u] = dhq4_ldg(codes_u4 + (size_t) r * kNb + 32 + lane);
        h0[u] = dhq4_ldg(scales + (size_t) r * kNb + lane);
        h1[u] = dhq4_ldg(scales + (size_t) r * kNb + 32 + lane);
    }

    // Only the immutable packed head is safe to prefetch. Quantized
    // activations, scales and sums belong to the preceding graph node.
    if constexpr (Pdl) {
        kernels::pdl_trigger();
        kernels::pdl_wait();
    }
    int32_t x0[8], x1[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        x0[k] = xq_i32[(size_t) lane * 8 + k];
        x1[k] = xq_i32[(size_t) (lane + 32) * 8 + k];
    }
    const float xd0 = xd[lane];
    const float xd1 = xd[lane + 32];
    const int32_t xs0 = xsum_neg8[lane];
    const int32_t xs1 = xsum_neg8[lane + 32];

#pragma unroll
    for (int u = 0; u < kRowsPerWarp; ++u) {
        const int64_t r = row0 + u;
        if (r >= n_rows) break;
        const int s0 = dhq4_dp4a_block(w0[u], x0, xs0);
        const int s1 = dhq4_dp4a_block(w1[u], x1, xs1);
        const float d0 = __half2float(__ushort_as_half(h0[u])) * xd0;
        const float d1 = __half2float(__ushort_as_half(h1[u])) * xd1;
        float acc = fmaf(d0, (float) s0, d1 * (float) s1);
        acc = dhq4_warp_sum_f32(acc);
        if (lane == 0) y[r] = acc * scale;
    }
}

// Specialize the upstream multi-column kernel to one 2048-element tile.
// A warp loads two blocks per lane and reuses them across the entire window.
// Keep the two-block FMA order identical to the single-column MTP projection.
template<int NC, bool Fused, bool Pdl = false>
__global__ void __launch_bounds__(256) dhq4_gemv_columns(const uint4* codes, const uint16_t* scales,
                                                        const int32_t* xq, const float* xd, const int32_t* xs,
                                                        int rows, float scale, float* y) {
    if constexpr (Pdl) {
        kernels::pdl_trigger();
        kernels::pdl_wait();
    }
    constexpr int nb = 64;
    __shared__ int32_t words[NC][8][nb];
    __shared__ float delta[NC][nb];
    __shared__ int32_t bias[NC][nb];
    const int tid = threadIdx.x, lane = tid & 31;
    for (int i = tid; i < NC * nb * 8; i += 256)
        words[i / (nb * 8)][i % 8][i / 8 % nb] = xq[i];
    for (int i = tid; i < NC * nb; i += 256) {
        delta[i / nb][i % nb] = xd[i];
        bias[i / nb][i % nb] = xs[i];
    }
    __syncthreads();
    const int warp = tid >> 5;
    // The fused variant owns one contiguous slice per CTA. Lanes 0..15
    // of each warp hold the best compact rows, including ties in file order.
    float top_v[NC], min_v[NC];
    int32_t top_i[NC];
    if constexpr (Fused) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            top_v[c] = min_v[c] = -INFINITY;
            top_i[c] = 0x7fffffff;
        }
    }
    const int chunk = Fused ? (rows + gridDim.x - 1) / gridDim.x : 32;
    const int first = blockIdx.x * chunk + (Fused ? warp : warp * 4);
    const int end = Fused ? int(blockIdx.x + 1) * chunk : first + 4;
    for (int row = first; row < end && row < rows; row += Fused ? 8 : 1) {
        const int offset = row * nb + lane;
        const uint4 w0 = dhq4_ldg(codes + offset), w1 = dhq4_ldg(codes + offset + 32);
        const float d0 = __half2float(__ushort_as_half(dhq4_ldg(scales + offset)));
        const float d1 = __half2float(__ushort_as_half(dhq4_ldg(scales + offset + 32)));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int32_t a[8], b[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                a[k] = words[c][k][lane];
                b[k] = words[c][k][lane + 32];
            }
            const int s0 = dhq4_dp4a_block(w0, a, bias[c][lane]);
            const int s1 = dhq4_dp4a_block(w1, b, bias[c][lane + 32]);
            const float dot = fmaf(d0 * delta[c][lane], float(s0), d1 * delta[c][lane + 32] * float(s1));
            const float val = dhq4_warp_sum_f32(dot) * scale;
            if constexpr (!Fused) {
                if (lane == 0) y[c * rows + row] = val;
            } else {
                if (val >= min_v[c]) {
                    const int32_t min_i = __shfl_sync(0xffffffffu, top_i[c], 15, 32);
                    if (val > min_v[c] || row < min_i) {
                        const bool beat = (lane < 16) && (val > top_v[c] || (val == top_v[c] && row < top_i[c]));
                        const unsigned mask = __ballot_sync(0xffffffffu, beat) & 0xFFFFu;
                        const int pos = __ffs(mask) - 1;
                        const float prev_v = __shfl_up_sync(0xffffffffu, top_v[c], 1, 32);
                        const int32_t prev_i = __shfl_up_sync(0xffffffffu, top_i[c], 1, 32);
                        if (lane == pos) {
                            top_v[c] = val;
                            top_i[c] = row;
                        } else if (lane > pos && lane < 16) {
                            top_v[c] = prev_v;
                            top_i[c] = prev_i;
                        }
                        min_v[c] = __shfl_sync(0xffffffffu, top_v[c], 15, 32);
                    }
                }
            }
        }
    }
    if constexpr (Fused) {
        __shared__ float wv[NC][8][16];
        __shared__ int32_t wi[NC][8][16];
        if (lane < 16) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                wv[c][warp][lane] = top_v[c];
                wi[c][warp][lane] = top_i[c];
            }
        }
        __syncthreads();

        if (warp < NC) {
            int head = 0;
            for (int k = 0; k < 16; ++k) {
                float bv = (lane < 8 && head < 16) ? wv[warp][lane][head] : -INFINITY;
                int32_t bi = (lane < 8 && head < 16) ? wi[warp][lane][head] : 0x7fffffff;
                int bwho = lane;
#pragma unroll
                for (int o = 4; o >= 1; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, o, 32);
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o, 32);
                    const int owho = __shfl_xor_sync(0xffffffffu, bwho, o, 32);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                        bwho = owho;
                    }
                }
                if (lane == 0) {
                    const size_t out_o = ((size_t) warp * gridDim.x + blockIdx.x) * 16u + (size_t) k;
                    // Atomic DfTop reads interleaved scores and compact row IDs.
                    y[2 * out_o] = bv == -INFINITY ? -3.40282346e38f : bv;
                    y[2 * out_o + 1] = float(bi);
                }
                if (lane == bwho && head < 16) ++head;
            }
        }
    }
}

}  // namespace

size_t q4_draft_head_bytes(int n_in, int64_t n_rows) {
    if (n_in <= 0 || (n_in % 32) != 0 || n_rows <= 0)
        throw std::invalid_argument("q4_draft_head_bytes: n_in must be a positive multiple of 32 and n_rows > 0");
    const size_t codes_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 2));
    const size_t scales_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 32) * sizeof(uint16_t));
    return codes_bytes + scales_bytes;
}

size_t q4_draft_head_act_bytes(int n_in, int max_cols) {
    if (n_in <= 0 || (n_in % 32) != 0 || max_cols <= 0)
        throw std::invalid_argument("q4_draft_head_act_bytes: n_in must be a positive multiple of 32 and max_cols > 0");
    const size_t nb = (size_t) (n_in / 32);
    const size_t xq_bytes = dhq4_align256((size_t) max_cols * (size_t) n_in);
    const size_t xd_bytes = dhq4_align256((size_t) max_cols * nb * sizeof(float));
    const size_t xs_bytes = dhq4_align256((size_t) max_cols * nb * sizeof(int32_t));
    return xq_bytes + xd_bytes + xs_bytes;
}

void q4_draft_head_pack(const void* head_src, uint32_t src_type, int n_in, int64_t src_rows,
                        const int32_t* vocab_dev, int64_t out_rows, void* dst_q4, void* stream) {
    if (!head_src || !dst_q4 || n_in <= 0 || src_rows <= 0 || out_rows <= 0)
        throw std::invalid_argument("q4_draft_head_pack: invalid pointer or shape");
    if (!q4_draft_head_type_supported(src_type))
        throw std::invalid_argument("q4_draft_head_pack: unsupported GGUF type " + std::to_string(src_type));
    const int align = q4_draft_head_type_align(src_type);
    if ((n_in % align) != 0)
        throw std::invalid_argument("q4_draft_head_pack: n_in=" + std::to_string(n_in) + " must be a multiple of " +
                                    std::to_string(align) + " for GGUF type " + std::to_string(src_type));
    if (!vocab_dev && out_rows > src_rows)
        throw std::invalid_argument("q4_draft_head_pack: out_rows exceeds src_rows");

    const size_t codes_bytes = dhq4_align256((size_t) out_rows * (size_t) (n_in / 2));
    uint4* codes_u4 = reinterpret_cast<uint4*>(dst_q4);
    uint16_t* scales = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(dst_q4) + codes_bytes);
    const int64_t total_blks = out_rows * (int64_t) (n_in / 32);
    const unsigned grid = (unsigned) ((total_blks + 255) / 256);
    dhq4_pack_kernel<<<grid, 256, 0, dhq4_cs(stream)>>>(static_cast<const uint8_t*>(head_src), src_type, n_in, src_rows,
                                                        vocab_dev, out_rows, codes_u4, scales);
    dhq4_launched("q4_draft_head_pack");
}

void q4_draft_head_step(const void* weights, const float* x, void* scratch, float* logits,
                        int rows, float scale, void* stream) {
    constexpr int width = 2048, blocks = width / 32;
    const auto* codes = static_cast<const uint4*>(weights);
    const auto* scales = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(weights) +
                                                          dhq4_align256(size_t(rows) * (width / 2)));
    auto* xq = static_cast<int8_t*>(scratch);
    auto* xd = reinterpret_cast<float*>(xq + width);
    auto* xs = reinterpret_cast<int32_t*>(xd + blocks);
    dhq4_quant_act_kernel<<<blocks / 8, 256, 0, dhq4_cs(stream)>>>(x, width, xq, xd, xs);
    dhq4_launched("q4_draft_head_quant_act");
    dhq4_gemv_k2048_c1_kernel<<<(rows + 31) / 32, 256, 0, dhq4_cs(stream)>>>(
        codes, scales, reinterpret_cast<const int32_t*>(xq), xd, xs, rows, scale, logits);
    dhq4_launched("q4_draft_head_step");
}

void q4_draft_head_columns(const void* weights, const float* x, void* scratch, float* logits,
                           int rows, int columns, float scale, void* stream, int fused_groups) {
    if (fused_groups < 0 || fused_groups > 256 || columns < 1 || columns > 7 || rows < 1 || rows > 248320)
        throw std::invalid_argument("invalid Qwen4 DFlash2 head dimensions");
    const bool pdl = kernels::pdl_scope();
    if (!pdl && !fused_groups && columns == 1)
        return q4_draft_head_step(weights, x, scratch, logits, rows, scale, stream);
    constexpr int width = 2048, blocks = width / 32;
    const auto* codes = static_cast<const uint4*>(weights);
    const auto* scales = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(weights) +
                                                          dhq4_align256(size_t(rows) * (width / 2)));
    auto* xq = static_cast<int8_t*>(scratch);
    auto* xd = reinterpret_cast<float*>(xq + columns * width);
    auto* xs = reinterpret_cast<int32_t*>(xd + columns * blocks);
    const auto st = dhq4_cs(stream);
    if (pdl)
        kernels::launch_pdl(dhq4_quant_act_kernel<true>, dim3(blocks / 8, columns), dim3(256), 0, st, x, width, xq, xd, xs);
    else
        dhq4_quant_act_kernel<<<dim3(blocks / 8, columns), 256, 0, st>>>(x, width, xq, xd, xs);
    dhq4_launched("q4_draft_head_quant_act");
    const auto launch = [&](auto nc) {
        constexpr int count = decltype(nc)::value;
        const auto* words = reinterpret_cast<const int32_t*>(xq);
        if (pdl) {
            if (fused_groups)
                kernels::launch_pdl(dhq4_gemv_columns<count, true, true>, dim3(fused_groups), dim3(256), 0, st,
                                    codes, scales, words, xd, xs, rows, scale, logits);
            else if constexpr (count == 1)
                kernels::launch_pdl(dhq4_gemv_k2048_c1_kernel<true>, dim3((rows + 31) / 32), dim3(256), 0, st,
                                    codes, scales, words, xd, xs, int64_t(rows), scale, logits);
            else
                kernels::launch_pdl(dhq4_gemv_columns<count, false, true>, dim3((rows + 31) / 32), dim3(256), 0, st,
                                    codes, scales, words, xd, xs, rows, scale, logits);
        } else if (fused_groups)
            dhq4_gemv_columns<count, true><<<fused_groups, 256, 0, st>>>(codes, scales, words, xd, xs, rows, scale, logits);
        else if constexpr (count > 1)
            dhq4_gemv_columns<count, false><<<(rows + 31) / 32, 256, 0, st>>>(codes, scales, words, xd, xs, rows, scale, logits);
    };
    switch (columns) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
    }
    dhq4_launched("q4_draft_head_columns");
}

}  // namespace strata::poly
