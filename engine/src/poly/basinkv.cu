// src/poly/basinkv.cu - CUDA / HIP implementation of BasinKV sparse KV offload & lookahead prefetch
// for strata-poly (native row-major NHD FP16 hot slabs, Quest INT8 & SphereIndex INT4 block indices,
// INT8 & WHT-INT4 pinned host KV tiers, fused Radix Top-K + LRS eviction, CUDA-graph-safe decode).
//
// Attribution: clean-room strata-poly implementation inspired by BasinKV (Zellige AI, Apache-2.0)
// and OasisKV (Xiao, Cho, et al., arXiv:2608.08097, 2026).
#include "basinkv.hpp"
#include "qwen4_qsa_verify.hpp"
#include "strata/core/conversation_file.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <memory>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

constexpr int32_t kMaxSparseSlots = 2048;
constexpr int32_t kMaxTransferCap = 64;
constexpr int32_t kPrefillTile    = 256;   // blocks per non-UVA staging tile

// Strict outward-rounding scale factor: (1 + 2^-20) / 127, paired with 1-ULP IEEE-754 guard.
constexpr float kQuestScaleFactor = static_cast<float>((1.0 + (1.0 / 1048576.0)) / 127.0);

inline void bck(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return;
    cudaGetLastError();
    throw std::runtime_error(std::string("BasinKV: ") + what + ": " + cudaGetErrorString(err));
}

struct ScopedDevice {
    int prev = -1;
    bool switched = false;
    explicit ScopedDevice(int target) {
        if (target < 0) return;
        bck(cudaGetDevice(&prev), "cudaGetDevice");
        if (prev != target) {
            bck(cudaSetDevice(target), "cudaSetDevice");
            switched = true;
        }
    }
    ~ScopedDevice() {
        if (switched && prev >= 0) (void) cudaSetDevice(prev);
    }
    ScopedDevice(const ScopedDevice&) = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;
};

inline cudaStream_t to_stream(void* s) noexcept { return static_cast<cudaStream_t>(s); }

// ---- 32-lane logical-warp primitives (CUDA + HIP wave32/wave64 safe) ----

template <typename T>
__device__ __forceinline__ T b_shfl_xor_32(T v, int mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask, 32);
}

template <typename T>
__device__ __forceinline__ T b_shfl_down_32(T v, unsigned int delta) {
    return __shfl_down_sync(0xffffffffu, v, delta, 32);
}

template <typename T>
__device__ __forceinline__ T b_shfl_xor_width(T v, int mask, int width, unsigned int cuda_mask) {
#if defined(STRATA_USE_HIP)
    (void) cuda_mask;
    return __shfl_xor(v, mask, width);
#else
    return __shfl_xor_sync(cuda_mask, v, mask, width);
#endif
}

__device__ __forceinline__ uint32_t b_ballot_32(bool pred) {
#if defined(STRATA_USE_HIP) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
    return static_cast<uint32_t>(static_cast<unsigned long long>(__ballot(pred)) >> (__lane_id() & 32u));
#else
    return __ballot_sync(0xffffffffu, pred);
#endif
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += b_shfl_down_32(v, off);
    return v;
}

__device__ __forceinline__ float warp_max_all_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = b_shfl_xor_32(v, off);
        if (isnan(o) || o > v) v = o;
    }
    return v;
}

template <typename T>
__device__ __forceinline__ float to_f32(T x);
template <> __device__ __forceinline__ float to_f32<half>(half x) { return __half2float(x); }
template <> __device__ __forceinline__ float to_f32<float>(float x) { return x; }

template <typename T>
__device__ __forceinline__ float2 load_pair_f32(const T* p) {
    return make_float2(to_f32(p[0]), to_f32(p[1]));
}
template <>
__device__ __forceinline__ float2 load_pair_f32<half>(const half* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) return __half22float2(*reinterpret_cast<const half2*>(p));
    return make_float2(__half2float(p[0]), __half2float(p[1]));
}
template <>
__device__ __forceinline__ float2 load_pair_f32<float>(const float* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) return *reinterpret_cast<const float2*>(p);
    return make_float2(p[0], p[1]);
}

// ---- In-register orthonormal Walsh-Hadamard Transform across a 32-lane warp ----
// Full-D orthonormal WHT for power-of-2 D in {64, 128, 256, 512};
// 64-element block-diagonal orthonormal WHT for D in {192, 320}.
template <int D_CONST>
__device__ __forceinline__ void warp_wht_inplace(float* v, int lane) {
    constexpr int C = D_CONST / 64;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        float a = v[2 * c], b = v[2 * c + 1];
        v[2 * c]     = a + b;
        v[2 * c + 1] = a - b;
    }
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 2 * C; ++i) {
            float x = v[i];
            float o = b_shfl_xor_32(x, mask);
            v[i] = hi ? (o - x) : (x + o);
        }
    }
    if constexpr (D_CONST == 128) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a = v[r], b = v[2 + r];
            v[r] = a + b;
            v[2 + r] = a - b;
        }
    } else if constexpr (D_CONST == 256) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a0 = v[r], b0 = v[2 + r];
            v[r] = a0 + b0; v[2 + r] = a0 - b0;
            float a1 = v[4 + r], b1 = v[6 + r];
            v[4 + r] = a1 + b1; v[6 + r] = a1 - b1;
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float a = v[r], b = v[4 + r];
            v[r] = a + b; v[4 + r] = a - b;
        }
    } else if constexpr (D_CONST == 512) {
#pragma unroll
        for (int base = 0; base < 16; base += 4)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float a = v[base + r], b = v[base + 2 + r];
                v[base + r] = a + b; v[base + 2 + r] = a - b;
            }
#pragma unroll
        for (int base = 0; base < 16; base += 8)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float a = v[base + r], b = v[base + 4 + r];
                v[base + r] = a + b; v[base + 4 + r] = a - b;
            }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float a = v[r], b = v[8 + r];
            v[r] = a + b; v[8 + r] = a - b;
        }
    }
    constexpr float inv_sqrt =
        (D_CONST == 512) ? 0.04419417382415922f :
        (D_CONST == 256) ? 0.0625f :
        (D_CONST == 128) ? 0.08838834764831845f :
                           0.125f;
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) v[i] *= inv_sqrt;
}

__device__ __forceinline__ void unpack_u32_to_8f(uint32_t w, float* dst) {
    dst[0] = static_cast<float>(static_cast<int>((w      ) & 0xFu) - 8);
    dst[1] = static_cast<float>(static_cast<int>((w >>  4) & 0xFu) - 8);
    dst[2] = static_cast<float>(static_cast<int>((w >>  8) & 0xFu) - 8);
    dst[3] = static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8);
    dst[4] = static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8);
    dst[5] = static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8);
    dst[6] = static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8);
    dst[7] = static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8);
}

// ---- Per-token INT8 and WHT-INT4 quantize/dequantize (1 warp per token) ----

// Keep the symmetric codes. For fixed codes q, the scalar minimizing
// sum((x - scale*q)^2) is dot(x,q)/dot(q,q). Only lane zero consumes
// the warp reductions. A zero vector keeps its original positive scale.
template <typename T>
__device__ __forceinline__ void store_fitted_int8(T x, int8_t* codes, float* out_scale,
                                                  int n, int lane, float scale, float inv_scale) {
    float xq = 0.0f, qq = 0.0f;
    for (int d = lane; d < n; d += 32) {
        const float value = to_f32(x[d]);
        const float q = fminf(fmaxf(rintf(value * inv_scale), -127.0f), 127.0f);
        codes[d] = static_cast<int8_t>(q);
        xq += value * q;
        qq += q * q;
    }
    xq = warp_sum_f32(xq);
    qq = warp_sum_f32(qq);
    if (lane == 0) *out_scale = qq > 0.0f ? xq / qq : scale;
}

template <typename IN_T>
__device__ __forceinline__ void quantize_token_int8_warp(
    const IN_T* __restrict__ tk, const IN_T* __restrict__ tv,
    int8_t* __restrict__ dtk, int8_t* __restrict__ dtv,
    float* __restrict__ out_sk, float* __restrict__ out_sv,
    int32_t D, int lane, bool fit_scale
) {
    float mk = 0.0f, mv = 0.0f;
    for (int32_t d = lane; d < D; d += 32) {
        float fk = fabsf(to_f32(tk[d]));
        float fv = fabsf(to_f32(tv[d]));
        if (fk > mk) mk = fk;
        if (fv > mv) mv = fv;
    }
    mk = warp_max_all_f32(mk);
    mv = warp_max_all_f32(mv);
    float sk = fmaxf(__fdiv_rn(mk, 127.0f), 1e-7f);
    float sv = fmaxf(__fdiv_rn(mv, 127.0f), 1e-7f);
    float inv_sk = __fdiv_rn(1.0f, sk);
    float inv_sv = __fdiv_rn(1.0f, sv);
    if (fit_scale) {
        store_fitted_int8(tk, dtk, out_sk, D, lane, sk, inv_sk);
        store_fitted_int8(tv, dtv, out_sv, D, lane, sv, inv_sv);
        return;
    }
    if (lane == 0) {
        *out_sk = sk;
        *out_sv = sv;
    }
    if ((D & 3) == 0 && (((reinterpret_cast<uintptr_t>(dtk) | reinterpret_cast<uintptr_t>(dtv)) & 3u) == 0u)) {
        int32_t vecs = D >> 2;
        uint32_t* dk4 = reinterpret_cast<uint32_t*>(dtk);
        uint32_t* dv4 = reinterpret_cast<uint32_t*>(dtv);
        for (int32_t v = lane; v < vecs; v += 32) {
            int32_t base = v << 2;
            int8_t ck[4], cv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ck[i] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[base + i]) * inv_sk), -127.0f), 127.0f));
                cv[i] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[base + i]) * inv_sv), -127.0f), 127.0f));
            }
            uint32_t pk = 0u, pv = 0u;
            memcpy(&pk, ck, 4);
            memcpy(&pv, cv, 4);
            dk4[v] = pk;
            dv4[v] = pv;
        }
    } else {
        for (int32_t d = lane; d < D; d += 32) {
            dtk[d] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[d]) * inv_sk), -127.0f), 127.0f));
            dtv[d] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[d]) * inv_sv), -127.0f), 127.0f));
        }
    }
}

template <typename IN_T, int D_CONST>
__device__ __forceinline__ void quantize_vec_wht4_warp(
    const IN_T* __restrict__ src, const float* __restrict__ signs,
    uint8_t* __restrict__ dst_packed, float* __restrict__ out_scale, int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 p = load_pair_f32<IN_T>(src + d0);
        float2 s = load_pair_f32<float>(signs + d0);
        v[2 * c]     = p.x * s.x;
        v[2 * c + 1] = p.y * s.y;
    }
    warp_wht_inplace<D_CONST>(v, lane);
    float lm = 0.0f;
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(v[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmaxf(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0) *out_scale = scale;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int q0 = static_cast<int>(fminf(fmaxf(rintf(v[2 * c] / scale), -7.0f), 7.0f));
        int q1 = static_cast<int>(fminf(fmaxf(rintf(v[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + lane] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

template <int D_CONST>
__device__ __forceinline__ void dequantize_vec_wht4_to_f16_warp(
    const uint8_t* __restrict__ src_packed, float scale, const float* __restrict__ signs,
    half* __restrict__ dst, int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        uint8_t b = src_packed[c * 32 + lane];
        v[2 * c]     = static_cast<float>(static_cast<int>(b & 0xFu) - 8) * scale;
        v[2 * c + 1] = static_cast<float>(static_cast<int>((b >> 4) & 0xFu) - 8) * scale;
    }
    warp_wht_inplace<D_CONST>(v, lane);
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 s = load_pair_f32<float>(signs + d0);
        dst[d0]     = __float2half(v[2 * c] * s.x);
        dst[d0 + 1] = __float2half(v[2 * c + 1] * s.y);
    }
}

// ---- Strict outward-rounding Quest INT8 sealer (warp 0 min, warp 1 max) ----

__device__ __forceinline__ void seal_quest_int8_head(
    const float* __restrict__ k_min_f32, const float* __restrict__ k_max_f32,
    int8_t* __restrict__ dst_min, int8_t* __restrict__ dst_max,
    float* __restrict__ dst_smin, float* __restrict__ dst_smax,
    int32_t D, int warp_id, int lane
) {
    if (warp_id == 0) {
        float mx = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            float a = fabsf(k_min_f32[d]);
            if (a > mx) mx = a;
        }
        mx = warp_max_all_f32(mx);
        float scale = fmaxf(mx * kQuestScaleFactor, 1e-30f);
        if (lane == 0) *dst_smin = scale;
        for (int32_t d = lane; d < D; d += 32) {
            float x = k_min_f32[d];
            float q = fminf(fmaxf(floorf(__fdiv_rn(x, scale)), -127.0f), 127.0f);
            if (__fmul_rn(q, scale) > x && q > -127.0f) q -= 1.0f;
            dst_min[d] = static_cast<int8_t>(q);
        }
    } else if (warp_id == 1) {
        float mx = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            float a = fabsf(k_max_f32[d]);
            if (a > mx) mx = a;
        }
        mx = warp_max_all_f32(mx);
        float scale = fmaxf(mx * kQuestScaleFactor, 1e-30f);
        if (lane == 0) *dst_smax = scale;
        for (int32_t d = lane; d < D; d += 32) {
            float x = k_max_f32[d];
            float q = fminf(fmaxf(ceilf(__fdiv_rn(x, scale)), -127.0f), 127.0f);
            if (__fmul_rn(q, scale) < x && q < 127.0f) q += 1.0f;
            dst_max[d] = static_cast<int8_t>(q);
        }
    }
}

// ---- Warp-level SphereIndex INT4 WHT sealer ----

template <typename T, int D_CONST>
__device__ __forceinline__ void seal_sphere_block_warp(
    const T* __restrict__ k_blk, int64_t tok_stride,
    const float* __restrict__ signs, int32_t B, int32_t rope_dim,
    uint8_t* __restrict__ dst_packed, float* __restrict__ dst_scale, half* __restrict__ dst_radii,
    int lane
) {
    constexpr int C = D_CONST / 64;
    float mu[2 * C];
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) mu[i] = 0.0f;

    for (int32_t t = 0; t < B; ++t) {
        const T* row = k_blk + static_cast<int64_t>(t) * tok_stride;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            int d0 = c * 64 + 2 * lane;
            float2 p = load_pair_f32<T>(row + d0);
            mu[2 * c]     += p.x;
            mu[2 * c + 1] += p.y;
        }
    }
    const float inv_B = 1.0f / static_cast<float>(B);
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) mu[i] *= inv_B;

    float max_sq_rope = 0.0f, max_sq_nope = 0.0f;
    if (B > 1) {
        for (int32_t t = 0; t < B; ++t) {
            const T* row = k_blk + static_cast<int64_t>(t) * tok_stride;
            float sr = 0.0f, sn = 0.0f;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 p = load_pair_f32<T>(row + d0);
                float df0 = p.x - mu[2 * c];
                float df1 = p.y - mu[2 * c + 1];
                if (d0 < rope_dim) sr = fmaf(df0, df0, sr);
                else sn = fmaf(df0, df0, sn);
                if (d0 + 1 < rope_dim) sr = fmaf(df1, df1, sr);
                else sn = fmaf(df1, df1, sn);
            }
            sr = warp_sum_f32(sr);
            sn = warp_sum_f32(sn);
            if (lane == 0) {
                if (isnan(sr) || sr > max_sq_rope) max_sq_rope = sr;
                if (isnan(sn) || sn > max_sq_nope) max_sq_nope = sn;
            }
        }
    }
    if (lane == 0) {
        dst_radii[0] = __float2half(fminf(fmaxf(sqrtf(max_sq_rope), 0.0f), 65504.0f));
        dst_radii[1] = __float2half(fminf(fmaxf(sqrtf(max_sq_nope), 0.0f), 65504.0f));
    }

#pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 s = load_pair_f32<float>(signs + d0);
        mu[2 * c]     *= s.x;
        mu[2 * c + 1] *= s.y;
    }
    warp_wht_inplace<D_CONST>(mu, lane);
    float lm = 0.0f;
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(mu[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmaxf(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0) *dst_scale = scale;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int q0 = static_cast<int>(fminf(fmaxf(rintf(mu[2 * c] / scale), -7.0f), 7.0f));
        int q1 = static_cast<int>(fminf(fmaxf(rintf(mu[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + lane] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

// ---- Bijection-preserving page table rebind (single KV head) ----

__device__ __forceinline__ void rebind_slot(
    int32_t* __restrict__ g2c, int32_t* __restrict__ c2g,
    int32_t W, int32_t M, int32_t slot, int32_t new_blk
) {
    if (slot < 0 || slot >= W) return;
    int32_t old_cpu = g2c[slot];
    if (old_cpu >= 0 && old_cpu < M && c2g[old_cpu] == slot) c2g[old_cpu] = -1;
    if (new_blk >= 0 && new_blk < M) {
        int32_t prev_slot = c2g[new_blk];
        if (prev_slot >= 0 && prev_slot < W && prev_slot != slot) g2c[prev_slot] = -1;
        c2g[new_blk] = slot;
    }
    g2c[slot] = new_blk;
}

__host__ __device__ __forceinline__ int32_t canonical_ring_slot(
    int32_t blk, int32_t lstart, int32_t local_blocks
) {
    const int32_t cap = local_blocks - 1;
    if (cap <= 0) return -1;
    int32_t off = (blk - lstart) % cap;
    if (off < 0) off += cap;
    return lstart + off;
}

// Keep the old sparse entries in place until the other mappings have been
// installed. Only thread zero reads or writes those entries during rebuild.
__global__ void rebuild_page_tables_kernel(int32_t* g2c, int32_t* c2g, int64_t* lrs,
                                           int32_t W, int32_t M, int32_t n_blks,
                                           int32_t sink, int32_t local, int32_t lstart,
                                           bool linear, bool preserve_sparse, int64_t step,
                                           uint8_t* reseed_prefix, bool sparse_reseed_needed) {
    g2c += static_cast<int64_t>(blockIdx.x) * W;
    c2g += static_cast<int64_t>(blockIdx.x) * M;
    lrs += static_cast<int64_t>(blockIdx.x) * W;
    if (reseed_prefix) reseed_prefix += static_cast<int64_t>(blockIdx.x) * lstart;
    const int32_t tid = threadIdx.x;
    const int32_t stride = blockDim.x;
    for (int32_t s = tid; s < W; s += stride) lrs[s] = step;
    if (linear) {
        for (int32_t s = tid; s < W; s += stride) g2c[s] = s < n_blks ? s : -1;
        for (int32_t b = tid; b < M; b += stride) c2g[b] = b < n_blks ? b : -1;
        return;
    }

    for (int32_t b = tid; b < M; b += stride) c2g[b] = -1;
    __syncthreads();
    const int32_t last = n_blks - 1;
    const int32_t ring_first = last - (local - 1);
    for (int32_t b = tid; b < sink; b += stride) {
        if (reseed_prefix) reseed_prefix[b] = g2c[b] != b;
        g2c[b] = b;
        c2g[b] = b;
    }
    for (int32_t b = ring_first + tid; b < last; b += stride) {
        const int32_t slot = canonical_ring_slot(b, lstart, local);
        g2c[slot] = b;
        c2g[b] = slot;
    }
    if (tid == 0) {
        g2c[W - 1] = last;
        c2g[last] = W - 1;
        // All candidates here are strictly outside the disjoint sink and ring.
        for (int32_t s = sink; s < lstart; ++s) {
            const int32_t b = preserve_sparse ? g2c[s] : -1;
            const bool keep = b >= sink && b < ring_first && c2g[b] < 0;
            if (reseed_prefix) reseed_prefix[s] = !keep || sparse_reseed_needed;
            if (keep) c2g[b] = s;
            else g2c[s] = -1;
        }
        int32_t b = ring_first - 1;
        for (int32_t s = sink; s < lstart; ++s) {
            if (g2c[s] >= 0) continue;
            while (b >= sink && c2g[b] >= 0) --b;
            if (b < sink) break;
            g2c[s] = b;
            c2g[b--] = s;
        }
    }
}

// ---- Tiny stream-ordered scalar / q-staging kernels ----

__global__ void set_scalars_kernel(int32_t* d_seq_len, int32_t seq_val,
                                   int64_t* d_step, int64_t step_val,
                                   long long* d_eff_pos, long long eff_val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (d_seq_len) *d_seq_len = seq_val;
        if (d_step) *d_step = step_val;
        if (d_eff_pos) *d_eff_pos = eff_val;
    }
}

__global__ void stage_q_and_inc_step_kernel(float* __restrict__ dst_q, const float* __restrict__ src_q,
                                            int32_t n_elems, int64_t* __restrict__ d_step) {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n_elems; i += static_cast<int32_t>(blockDim.x))
        dst_q[i] = src_q[i];
    if (threadIdx.x == 0 && d_step) *d_step = (*d_step) + 1;
}

__global__ void fill_i32_kernel(int32_t* dst, int64_t n, int32_t val) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

// ---- 1. Shrunk-Box Quest INT8 Scorer (Fast Path D in {128, 256} + General Fallback) ----

template <int D_CONST>
__global__ void quest_score_fast_kernel(
    const float* __restrict__ q,             // [H_q, D]
    const int8_t* __restrict__ k_min,        // [H_kv, M, D]
    const int8_t* __restrict__ k_max,        // [H_kv, M, D]
    const float* __restrict__ k_min_scale,   // [H_kv, M]
    const float* __restrict__ k_max_scale,   // [H_kv, M]
    float* __restrict__ scores_out,          // [H_kv, M]
    int32_t H_q, int32_t H_kv, int32_t M, int32_t B, int32_t local_blocks,
    int32_t elig_start, int32_t elig_end, const int32_t* __restrict__ d_seq_len_ptr,
    float alpha, int32_t reduce_mode
) {
    constexpr int kWarps = 8;
    constexpr int kBlocksPerWarp = 4;
    constexpr int kBlocksPerCta = kWarps * kBlocksPerWarp;
    constexpr int kKW = D_CONST / 32;
    constexpr int kSmemHalf = 2048;

    const int32_t h = static_cast<int32_t>(blockIdx.y);
    const int32_t tile_start = static_cast<int32_t>(blockIdx.x) * kBlocksPerCta;
    if (h >= H_kv || tile_start >= M) return;
    int32_t tile_end = tile_start + kBlocksPerCta;
    if (tile_end > M) tile_end = M;

    const int tid = threadIdx.x;
    float* out_row = scores_out + static_cast<int64_t>(h) * M;
    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = sl > 0 ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }
    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) out_row[b] = -INFINITY;
        return;
    }

    __shared__ __align__(16) float smem_q_hi[kSmemHalf];
    __shared__ __align__(16) float smem_q_lo[kSmemHalf];

    const int32_t G = H_q / H_kv;
    const float c_hi = 0.5f * (1.0f + alpha);
    const float c_lo = 0.5f * (1.0f - alpha);
    const float* q_base = q + static_cast<int64_t>(h) * G * D_CONST;

    const int32_t q_elems = G * D_CONST;
    for (int32_t idx = tid; idx < q_elems; idx += 256) {
        int32_t g = idx / D_CONST;
        int32_t d = idx - g * D_CONST;
        int32_t l = d / kKW;
        int32_t k = d - l * kKW;
        float qf = q_base[idx];
        float qp = isnan(qf) ? qf : (qf > 0.0f ? qf : 0.0f);
        float qn = isnan(qf) ? qf : (qf < 0.0f ? qf : 0.0f);
        int32_t sidx = (g * kKW + k) * 32 + l;
        smem_q_hi[sidx] = c_hi * qp + c_lo * qn;
        smem_q_lo[sidx] = c_hi * qn + c_lo * qp;
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int8_t* kmin_base = k_min + static_cast<int64_t>(h) * M * D_CONST;
    const int8_t* kmax_base = k_max + static_cast<int64_t>(h) * M * D_CONST;
    const float* smin_base  = k_min_scale + static_cast<int64_t>(h) * M;
    const float* smax_base  = k_max_scale + static_cast<int64_t>(h) * M;
    const float inv_g = 1.0f / static_cast<float>(G);

#pragma unroll 1
    for (int it = 0; it < kBlocksPerWarp; ++it) {
        int32_t b = tile_start + it * kWarps + warp_id;
        if (b >= tile_end) continue;
        if (b < elig_start || b >= elig_end) {
            if (lane == 0) out_row[b] = -INFINITY;
            continue;
        }
        const int8_t* kmn = kmin_base + static_cast<int64_t>(b) * D_CONST;
        const int8_t* kmx = kmax_base + static_cast<int64_t>(b) * D_CONST;
        float s_min = smin_base[b], s_max = smax_base[b];
        float fn[kKW], fx[kKW];
        if constexpr (D_CONST == 256) {
            uint2 vn = reinterpret_cast<const uint2*>(kmn)[lane];
            uint2 vx = reinterpret_cast<const uint2*>(kmx)[lane];
            int8_t cn[8], cx[8];
            memcpy(cn, &vn, 8);
            memcpy(cx, &vx, 8);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                fn[k] = static_cast<float>(cn[k]) * s_min;
                fx[k] = static_cast<float>(cx[k]) * s_max;
            }
        } else {
            uint32_t vn = reinterpret_cast<const uint32_t*>(kmn)[lane];
            uint32_t vx = reinterpret_cast<const uint32_t*>(kmx)[lane];
            int8_t cn[4], cx[4];
            memcpy(cn, &vn, 4);
            memcpy(cx, &vx, 4);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                fn[k] = static_cast<float>(cn[k]) * s_min;
                fx[k] = static_cast<float>(cx[k]) * s_max;
            }
        }
        float best = (reduce_mode == 0) ? -INFINITY : 0.0f;
        for (int32_t g = 0; g < G; ++g) {
            float acc = 0.0f;
            int32_t base_s = g * kKW * 32 + lane;
#pragma unroll
            for (int k = 0; k < kKW; ++k) {
                acc = fmaf(smem_q_hi[base_s + k * 32], fx[k], acc);
                acc = fmaf(smem_q_lo[base_s + k * 32], fn[k], acc);
            }
            acc = warp_sum_f32(acc);
            if (lane == 0) {
                if (reduce_mode == 0) {
                    if (g == 0 || isnan(acc) || acc > best) best = acc;
                } else {
                    best += acc;
                }
            }
        }
        if (lane == 0) out_row[b] = (reduce_mode == 0) ? best : (best * inv_g);
    }
}

__global__ void quest_score_general_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_min, const int8_t* __restrict__ k_max,
    const float* __restrict__ k_min_scale, const float* __restrict__ k_max_scale,
    float* __restrict__ scores_out,
    int32_t H_q, int32_t H_kv, int32_t M, int32_t B, int32_t local_blocks, int32_t D,
    int32_t elig_start, int32_t elig_end, const int32_t* __restrict__ d_seq_len_ptr,
    float alpha, int32_t reduce_mode
) {
    constexpr int kWarps = 8;
    constexpr int kBlocksPerWarp = 4;
    constexpr int kBlocksPerCta = kWarps * kBlocksPerWarp;
    constexpr int kSmemHalf = 2048;

    const int32_t h = static_cast<int32_t>(blockIdx.y);
    const int32_t tile_start = static_cast<int32_t>(blockIdx.x) * kBlocksPerCta;
    if (h >= H_kv || tile_start >= M) return;
    int32_t tile_end = tile_start + kBlocksPerCta;
    if (tile_end > M) tile_end = M;

    const int tid = threadIdx.x;
    float* out_row = scores_out + static_cast<int64_t>(h) * M;
    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = sl > 0 ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }
    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) out_row[b] = -INFINITY;
        return;
    }

    __shared__ __align__(16) float smem_q_hi[kSmemHalf];
    __shared__ __align__(16) float smem_q_lo[kSmemHalf];

    const int32_t G = H_q / H_kv;
    int32_t g_chunk = kSmemHalf / D;
    if (g_chunk > 8) g_chunk = 8;
    if (g_chunk < 1) g_chunk = 1;
    const float c_hi = 0.5f * (1.0f + alpha);
    const float c_lo = 0.5f * (1.0f - alpha);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int8_t* kmin_base = k_min + static_cast<int64_t>(h) * M * D;
    const int8_t* kmax_base = k_max + static_cast<int64_t>(h) * M * D;
    const float* smin_base  = k_min_scale + static_cast<int64_t>(h) * M;
    const float* smax_base  = k_max_scale + static_cast<int64_t>(h) * M;
    const float* q_base     = q + static_cast<int64_t>(h) * G * D;

    float out_val[kBlocksPerWarp];
#pragma unroll
    for (int it = 0; it < kBlocksPerWarp; ++it) out_val[it] = (reduce_mode == 0) ? -INFINITY : 0.0f;

    for (int32_t g0 = 0; g0 < G; g0 += g_chunk) {
        int32_t gc = G - g0;
        if (gc > g_chunk) gc = g_chunk;
        int32_t q_elems = gc * D;
        for (int32_t idx = tid; idx < q_elems; idx += 256) {
            float qf = q_base[static_cast<int64_t>(g0) * D + idx];
            float qp = isnan(qf) ? qf : (qf > 0.0f ? qf : 0.0f);
            float qn = isnan(qf) ? qf : (qf < 0.0f ? qf : 0.0f);
            smem_q_hi[idx] = c_hi * qp + c_lo * qn;
            smem_q_lo[idx] = c_hi * qn + c_lo * qp;
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < kBlocksPerWarp; ++it) {
            int32_t b = tile_start + it * kWarps + warp_id;
            if (b >= elig_start && b < elig_end) {
                const int8_t* kmn = kmin_base + static_cast<int64_t>(b) * D;
                const int8_t* kmx = kmax_base + static_cast<int64_t>(b) * D;
                float s_min = smin_base[b], s_max = smax_base[b];
                float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int32_t d = lane; d < D; d += 32) {
                    float fn = static_cast<float>(kmn[d]) * s_min;
                    float fx = static_cast<float>(kmx[d]) * s_max;
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        if (g < gc) {
                            float a = acc[g];
                            a = fmaf(smem_q_hi[g * D + d], fx, a);
                            a = fmaf(smem_q_lo[g * D + d], fn, a);
                            acc[g] = a;
                        }
                    }
                }
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (g < gc) {
                        float val = warp_sum_f32(acc[g]);
                        if (lane == 0) {
                            if (reduce_mode == 0) {
                                if ((g0 == 0 && g == 0) || isnan(val) || val > out_val[it]) out_val[it] = val;
                            } else {
                                out_val[it] += val;
                            }
                        }
                    }
                }
            }
        }
        if (g0 + g_chunk < G) __syncthreads();
    }
    if (lane == 0) {
        const float inv_g = 1.0f / static_cast<float>(G);
#pragma unroll
        for (int it = 0; it < kBlocksPerWarp; ++it) {
            int32_t b = tile_start + it * kWarps + warp_id;
            if (b < tile_end) {
                out_row[b] = (b < elig_start || b >= elig_end)
                    ? -INFINITY
                    : ((reduce_mode == 0) ? out_val[it] : (out_val[it] * inv_g));
            }
        }
    }
}

// ---- 1b. Fused SphereIndex INT4 WHT Scorer ----

template <int D_CONST>
__global__ void sphere_score_int4_kernel(
    const float* __restrict__ q,          // [H_q, D]
    const uint8_t* __restrict__ packed,   // [H_kv, M, D/2]
    const float* __restrict__ scale,      // [H_kv, M]
    const half* __restrict__ radii,       // [H_kv, M, 2]
    const float* __restrict__ signs,      // [D]
    float* __restrict__ scores_out,       // [H_kv, M]
    int32_t H_q, int32_t H_kv, int32_t M, int32_t B, int32_t local_blocks, int32_t rope_dim,
    int32_t elig_start, int32_t elig_end, const int32_t* __restrict__ d_seq_len_ptr,
    float beta, int32_t reduce_mode
) {
    constexpr int NUM_WARPS = 8;
    constexpr int C = D_CONST / 64;
    constexpr int SUBWARP = (D_CONST == 64 || D_CONST == 128) ? 4 : (D_CONST == 512 ? 16 : 8);
    constexpr int SUBWARPS_PER_CTA = NUM_WARPS * (32 / SUBWARP);
    constexpr int BLOCKS_PER_CTA = 64;
    constexpr int ITERS = BLOCKS_PER_CTA / SUBWARPS_PER_CTA;
    constexpr int ELEMS = D_CONST / SUBWARP;
    constexpr int Q_TILE = (D_CONST <= 128) ? 32 : (D_CONST <= 256 ? 16 : (D_CONST == 320 ? 12 : 8));

    const int32_t tile_start = static_cast<int32_t>(blockIdx.x) * BLOCKS_PER_CTA;
    const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
    if (h_kv >= H_kv || tile_start >= M) return;
    int32_t tile_end = tile_start + BLOCKS_PER_CTA;
    if (tile_end > M) tile_end = M;

    const int tid = threadIdx.x;
    float* out_row = scores_out + static_cast<int64_t>(h_kv) * M;
    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = sl > 0 ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }
    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) out_row[b] = -INFINITY;
        return;
    }

    __shared__ float smem_q[Q_TILE * D_CONST];
    __shared__ float smem_qn_rope[Q_TILE];
    __shared__ float smem_qn_nope[Q_TILE];

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int subwarp_id = tid / SUBWARP;
    const int gl = tid & (SUBWARP - 1);
    const unsigned int sub_mask = ((1u << SUBWARP) - 1u) << ((lane / SUBWARP) * SUBWARP);

    const int32_t G = H_q / H_kv;
    const float inv_g = 1.0f / static_cast<float>(G);
    const bool use_beta = (beta != 0.0f);

    const uint8_t* packed_base = packed + (static_cast<int64_t>(h_kv) * M) * (D_CONST / 2);
    const float* scale_base = scale + static_cast<int64_t>(h_kv) * M;
    const half* radii_base = radii + (static_cast<int64_t>(h_kv) * M) * 2;

    float best[ITERS];
#pragma unroll
    for (int it = 0; it < ITERS; ++it) best[it] = (reduce_mode == 0) ? -INFINITY : 0.0f;

    for (int32_t q0 = 0; q0 < G; q0 += Q_TILE) {
        int q_n = G - q0;
        if (q_n > Q_TILE) q_n = Q_TILE;

        for (int ql = warp_id; ql < q_n; ql += NUM_WARPS) {
            int32_t g = q0 + ql;
            const float* q_vec = q + static_cast<int64_t>(h_kv * G + g) * D_CONST;
            float v[2 * C];
            float sq_r = 0.0f, sq_n = 0.0f;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 pq = load_pair_f32<float>(q_vec + d0);
                if (use_beta) {
                    if (d0 < rope_dim) sq_r = fmaf(pq.x, pq.x, sq_r);
                    else sq_n = fmaf(pq.x, pq.x, sq_n);
                    if (d0 + 1 < rope_dim) sq_r = fmaf(pq.y, pq.y, sq_r);
                    else sq_n = fmaf(pq.y, pq.y, sq_n);
                }
                float2 ps = load_pair_f32<float>(signs + d0);
                v[2 * c]     = pq.x * ps.x;
                v[2 * c + 1] = pq.y * ps.y;
            }
            if (use_beta) {
                sq_r = warp_sum_f32(sq_r);
                sq_n = warp_sum_f32(sq_n);
                if (lane == 0) {
                    smem_qn_rope[ql] = sqrtf(sq_r);
                    smem_qn_nope[ql] = sqrtf(sq_n);
                }
            }
            warp_wht_inplace<D_CONST>(v, lane);
            float* sq_dst = smem_q + ql * D_CONST;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int d = d0 + r;
                    int dst_gl, dst_k;
                    if constexpr (D_CONST == 64) {
                        dst_gl = d >> 4; dst_k = d & 15;
                    } else if constexpr (D_CONST == 128 || D_CONST == 256 || D_CONST == 512) {
                        dst_gl = d >> 5; dst_k = d & 31;
                    } else {
                        dst_gl = (d >> 3) & 7; dst_k = ((d >> 6) << 3) | (d & 7);
                    }
                    sq_dst[dst_k * SUBWARP + dst_gl] = v[2 * c + r];
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            int32_t b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
            if (b >= tile_end) continue;
            if (b < elig_start || b >= elig_end) {
                if (q0 == 0 && gl == 0) out_row[b] = -INFINITY;
                continue;
            }
            const uint8_t* p_blk = packed_base + static_cast<int64_t>(b) * (D_CONST / 2);
            float kv[ELEMS];
            if constexpr (D_CONST == 64) {
                uint2 raw;
                memcpy(&raw, p_blk + gl * 8, 8);
                unpack_u32_to_8f(raw.x, kv + 0);
                unpack_u32_to_8f(raw.y, kv + 8);
            } else if constexpr (D_CONST == 128 || D_CONST == 256 || D_CONST == 512) {
                uint4 raw;
                memcpy(&raw, p_blk + gl * 16, 16);
                unpack_u32_to_8f(raw.x, kv + 0);
                unpack_u32_to_8f(raw.y, kv + 8);
                unpack_u32_to_8f(raw.z, kv + 16);
                unpack_u32_to_8f(raw.w, kv + 24);
            } else {
#pragma unroll
                for (int u = 0; u < C; ++u) {
                    uint32_t w;
                    memcpy(&w, p_blk + (u * 8 + gl) * 4, 4);
                    unpack_u32_to_8f(w, kv + u * 8);
                }
            }
            float sc = 0.0f, rr = 0.0f, rn = 0.0f;
            if (gl == 0) {
                sc = scale_base[b];
                if (use_beta) {
                    const half* rp = radii_base + static_cast<int64_t>(b) * 2;
                    rr = __half2float(rp[0]);
                    rn = __half2float(rp[1]);
                }
            }
            float cur = best[it];
            for (int ql = 0; ql < q_n; ++ql) {
                const float* sq_ptr = smem_q + ql * D_CONST + gl;
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < ELEMS; ++k) acc = fmaf(sq_ptr[k * SUBWARP], kv[k], acc);
#pragma unroll
                for (int off = SUBWARP >> 1; off > 0; off >>= 1)
                    acc += b_shfl_xor_width(acc, off, SUBWARP, sub_mask);
                if (gl == 0) {
                    float s = acc * sc;
                    if (use_beta) s = fmaf(beta, fmaf(smem_qn_rope[ql], rr, smem_qn_nope[ql] * rn), s);
                    if (reduce_mode == 0) {
                        if ((q0 == 0 && ql == 0) || isnan(s) || s > cur) cur = s;
                    } else {
                        cur += s;
                    }
                }
            }
            best[it] = cur;
        }
        if (q0 + Q_TILE < G) __syncthreads();
    }
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int32_t b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
        if (b < tile_end && b >= elig_start && b < elig_end && gl == 0)
            out_row[b] = (reduce_mode == 0) ? best[it] : (best[it] * inv_g);
    }
}

// ---- 2. Fused 1-Launch Radix Top-K + Bitonic Sort + 1-Hop Co-Fetch + LRS Evict + Rebind ----

__device__ __forceinline__ bool valid_score(float sc) {
    return !isnan(sc) && (sc != -INFINITY);
}

__device__ __forceinline__ float effective_score(const float* __restrict__ row, int32_t b,
                                                 int32_t elig_start, bool cofetch) {
    float sc = row[b];
    if (!cofetch || b <= elig_start || !valid_score(sc)) return sc;
    float prev = row[b - 1];
    if (isfinite(prev)) {
        float prop = nextafterf(prev, -INFINITY);
        if (prop > sc) sc = prop;
    }
    return sc;
}

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    uint32_t bits = 0u;
    memcpy(&bits, &f, 4);
    uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ bool topk_better(uint32_t ua, int32_t ba, uint32_t ub, int32_t bb) {
    if (ba < 0) return false;
    if (bb < 0) return true;
    return (ua > ub) || (ua == ub && ba < bb);
}

__device__ __forceinline__ bool victim_better(int32_t ar, int32_t ae, int64_t al,
                                              int32_t br, int32_t be, int64_t bl) {
    if (ar < 0) return false;
    if (br < 0) return true;
    if (ae != be) return ae > be;
    if (ae) return ar < br;
    if (al != bl) return al < bl;
    return ar < br;
}

__global__ void topk_evict_rebind_kernel(
    const float* __restrict__ scores,         // [H_kv, M]
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    int32_t* __restrict__ src_cpu_blocks,     // [H_kv, C]
    int32_t* __restrict__ dst_gpu_slots,      // [H_kv, C]
    uint8_t* __restrict__ admit_valid,        // [H_kv, C]
    uint64_t* __restrict__ admitted_counter,  // [1]
    int32_t H_kv, int32_t M, int32_t W, int32_t B, int32_t local_blocks,
    int32_t sink, int32_t lstart, int32_t elig_start, int32_t elig_end,
    const int32_t* __restrict__ d_seq_len_ptr, const int64_t* __restrict__ d_step_ptr,
    int32_t C, int64_t step, bool successor_cofetch
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = sl > 0 ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }
    if (d_step_ptr != nullptr) step = *d_step_ptr;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int32_t s_cnt = lstart - sink;

    for (int32_t j = tid; j < C; j += 256) {
        src_cpu_blocks[h * C + j] = -1;
        dst_gpu_slots[h * C + j]  = -1;
        admit_valid[h * C + j]    = 0;
    }

    const int32_t n_elig = elig_end - elig_start;
    if (n_elig <= 0 || s_cnt <= 0) return;

    int32_t K_req = (s_cnt < n_elig) ? s_cnt : n_elig;
    if (K_req > kMaxSparseSlots) K_req = kMaxSparseSlots;

    union SharedStage {
        uint32_t top_u[kMaxSparseSlots];
        int32_t  sparse_g2c[kMaxSparseSlots];
    };
    __shared__ SharedStage s_stage;
    __shared__ int32_t  s_top_blk[kMaxSparseSlots];
    __shared__ int32_t  s_top_slot[kMaxSparseSlots];
    __shared__ int64_t  s_sparse_lrs[kMaxSparseSlots];
    __shared__ uint32_t s_prot[64];
    __shared__ int32_t  s_misses[kMaxTransferCap];
    __shared__ int32_t  s_n_miss, s_best_rel;
    __shared__ int32_t  s_red_rel[8], s_red_empty[8];
    __shared__ int64_t  s_red_lrs[8];
    __shared__ uint32_t s_hist[256];
    __shared__ int32_t  s_warp_gt[8], s_warp_eq[8];
    __shared__ uint32_t s_prefix, s_mask, s_remaining, s_n_greater, s_total_valid;
    __shared__ int32_t  s_gt_off, s_eq_off, s_cgt, s_ceq;

    const float* score_row = scores + static_cast<int64_t>(h) * M;

    // Pass 0 (bits 24..31)
    s_hist[tid] = 0u;
    __syncthreads();
    for (int32_t b = elig_start + tid; b < elig_end; b += 256) {
        float sc = effective_score(score_row, b, elig_start, successor_cofetch);
        if (valid_score(sc)) atomicAdd(&s_hist[f32_to_ordered_u32(sc) >> 24], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t tot = 0u;
        for (int bin = 255; bin >= 0; --bin) tot += s_hist[bin];
        s_total_valid = tot;
        s_prefix = 0u; s_mask = 0u; s_n_greater = 0u;
        s_remaining = static_cast<uint32_t>(K_req);
        if (tot > static_cast<uint32_t>(K_req)) {
            uint32_t acc = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                uint32_t cnt = s_hist[bin];
                if (acc + cnt >= static_cast<uint32_t>(K_req)) {
                    s_n_greater = acc;
                    s_remaining = static_cast<uint32_t>(K_req) - acc;
                    s_prefix = static_cast<uint32_t>(bin) << 24;
                    s_mask = 0xff000000u;
                    break;
                }
                acc += cnt;
            }
        }
    }
    __syncthreads();

    const uint32_t total_valid = s_total_valid;
    if (total_valid == 0u) return;

    int32_t K_eff = 0;
    if (total_valid <= static_cast<uint32_t>(K_req)) {
        K_eff = static_cast<int32_t>(total_valid);
        if (tid == 0) s_gt_off = 0;
        __syncthreads();
        for (int32_t base = elig_start; base < elig_end; base += 256) {
            int32_t b = base + tid;
            bool ok = false;
            uint32_t u = 0u;
            if (b < elig_end) {
                float sc = effective_score(score_row, b, elig_start, successor_cofetch);
                if (valid_score(sc)) { ok = true; u = f32_to_ordered_u32(sc); }
            }
            uint32_t wm = b_ballot_32(ok);
            int32_t intra = __popc(wm & ((1u << lane) - 1u));
            if (lane == 0) s_warp_gt[warp_id] = __popc(wm);
            __syncthreads();
            if (tid == 0) {
                int32_t sum = 0;
                for (int w = 0; w < 8; ++w) { int32_t c = s_warp_gt[w]; s_warp_gt[w] = sum; sum += c; }
                s_cgt = s_gt_off;
                s_gt_off += sum;
            }
            __syncthreads();
            if (ok) {
                int32_t dst = s_cgt + s_warp_gt[warp_id] + intra;
                if (dst < K_eff) { s_stage.top_u[dst] = u; s_top_blk[dst] = b; }
            }
            __syncthreads();
        }
    } else {
        K_eff = K_req;
#pragma unroll
        for (int pass = 1; pass < 4; ++pass) {
            int shift = 24 - pass * 8;
            s_hist[tid] = 0u;
            __syncthreads();
            uint32_t cm = s_mask, cp = s_prefix;
            for (int32_t b = elig_start + tid; b < elig_end; b += 256) {
                float sc = effective_score(score_row, b, elig_start, successor_cofetch);
                if (valid_score(sc)) {
                    uint32_t u = f32_to_ordered_u32(sc);
                    if ((u & cm) == cp) atomicAdd(&s_hist[(u >> shift) & 0xffu], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u, rem = s_remaining;
                for (int bin = 255; bin >= 0; --bin) {
                    uint32_t cnt = s_hist[bin];
                    if (acc + cnt >= rem) {
                        s_n_greater += acc;
                        s_remaining = rem - acc;
                        s_prefix |= (static_cast<uint32_t>(bin) << shift);
                        s_mask |= (0xffu << shift);
                        break;
                    }
                    acc += cnt;
                }
            }
            __syncthreads();
        }
        const uint32_t thresh = s_prefix;
        const int32_t n_gt = static_cast<int32_t>(s_n_greater);
        const int32_t n_eq_need = K_eff - n_gt;
        if (tid == 0) { s_gt_off = 0; s_eq_off = 0; }
        __syncthreads();
        for (int32_t base = elig_start; base < elig_end; base += 256) {
            int32_t b = base + tid;
            bool is_gt = false, is_eq = false;
            uint32_t u = 0u;
            if (b < elig_end) {
                float sc = effective_score(score_row, b, elig_start, successor_cofetch);
                if (valid_score(sc)) {
                    u = f32_to_ordered_u32(sc);
                    is_gt = (u > thresh);
                    is_eq = (u == thresh);
                }
            }
            uint32_t mg = b_ballot_32(is_gt), me = b_ballot_32(is_eq);
            uint32_t lm = (1u << lane) - 1u;
            int32_t ig = __popc(mg & lm), ie = __popc(me & lm);
            if (lane == 0) { s_warp_gt[warp_id] = __popc(mg); s_warp_eq[warp_id] = __popc(me); }
            __syncthreads();
            if (tid == 0) {
                int32_t sg = 0, se = 0;
                for (int w = 0; w < 8; ++w) {
                    int32_t cg = s_warp_gt[w], ce = s_warp_eq[w];
                    s_warp_gt[w] = sg; s_warp_eq[w] = se;
                    sg += cg; se += ce;
                }
                s_cgt = s_gt_off; s_gt_off += sg;
                s_ceq = s_eq_off; s_eq_off += se;
            }
            __syncthreads();
            if (is_gt) {
                int32_t dst = s_cgt + s_warp_gt[warp_id] + ig;
                if (dst < n_gt) { s_stage.top_u[dst] = u; s_top_blk[dst] = b; }
            }
            if (is_eq) {
                int32_t eqi = s_ceq + s_warp_eq[warp_id] + ie;
                if (eqi < n_eq_need) { int32_t dst = n_gt + eqi; s_stage.top_u[dst] = u; s_top_blk[dst] = b; }
            }
            __syncthreads();
        }
    }

    // Parallel Bitonic Sort: descending score, ascending block id tie-break
    int32_t P = 1;
    while (P < K_eff) P <<= 1;
    for (int32_t i = K_eff + tid; i < P; i += 256) { s_stage.top_u[i] = 0u; s_top_blk[i] = -1; }
    __syncthreads();
    for (int32_t k = 2; k <= P; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            for (int32_t idx = tid; idx < P; idx += 256) {
                int32_t ixj = idx ^ j;
                if (ixj > idx) {
                    bool asc = ((idx & k) == 0);
                    uint32_t ua = s_stage.top_u[idx], ub = s_stage.top_u[ixj];
                    int32_t  ba = s_top_blk[idx],     bb = s_top_blk[ixj];
                    if (asc ? topk_better(ub, bb, ua, ba) : topk_better(ua, ba, ub, bb)) {
                        s_stage.top_u[idx] = ub; s_top_blk[idx] = bb;
                        s_stage.top_u[ixj] = ua; s_top_blk[ixj] = ba;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Stage sparse page table & LRS into SMEM
    int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
    int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
    int64_t* lrs_row = last_selected_step + static_cast<int64_t>(h) * W;
    for (int32_t rel = tid; rel < s_cnt; rel += 256) {
        s_stage.sparse_g2c[rel] = g2c[sink + rel];
        s_sparse_lrs[rel] = lrs_row[sink + rel];
    }
    int n_words = (s_cnt + 31) >> 5;
    if (n_words > 64) n_words = 64;
    if (tid < n_words) s_prot[tid] = 0u;
    __syncthreads();

    // Protect hits & refresh LRS
    for (int32_t i = tid; i < K_eff; i += 256) {
        int32_t blk = s_top_blk[i];
        int32_t slot = (blk >= 0 && blk < M) ? c2g[blk] : INT32_MIN;
        s_top_slot[i] = slot;
        if (slot >= sink && slot < lstart) {
            int32_t rel = slot - sink;
            if (rel < kMaxSparseSlots) {
                atomicOr(&s_prot[rel >> 5], 1u << (rel & 31));
                s_sparse_lrs[rel] = step;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t max_c = (C < kMaxTransferCap) ? C : kMaxTransferCap;
        int32_t nm = 0;
        for (int32_t i = 0; i < K_eff && nm < max_c; ++i) {
            int32_t slot = s_top_slot[i];
            if (slot < 0 && slot != INT32_MIN) s_misses[nm++] = s_top_blk[i];
        }
        s_n_miss = nm;
    }
    __syncthreads();

    const int32_t n_miss_total = s_n_miss;
    uint64_t admitted_local = 0u;
    for (int32_t j = 0; j < n_miss_total; ++j) {
        int32_t my_rel = -1, my_empty = 0;
        int64_t my_lrs = (1LL << 62);
        for (int32_t rel = tid; rel < s_cnt; rel += 256) {
            if (rel < kMaxSparseSlots && (s_prot[rel >> 5] & (1u << (rel & 31)))) continue;
            int32_t cur_cpu = s_stage.sparse_g2c[rel];
            int32_t ce = (cur_cpu < 0) ? 1 : 0;
            int64_t cl = ce ? 0LL : s_sparse_lrs[rel];
            if (victim_better(rel, ce, cl, my_rel, my_empty, my_lrs)) {
                my_rel = rel; my_empty = ce; my_lrs = cl;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            int32_t o_rel = b_shfl_down_32(my_rel, off);
            int32_t o_emp = b_shfl_down_32(my_empty, off);
            int64_t o_lrs = static_cast<int64_t>(b_shfl_down_32(static_cast<long long>(my_lrs), off));
            if (victim_better(o_rel, o_emp, o_lrs, my_rel, my_empty, my_lrs)) {
                my_rel = o_rel; my_empty = o_emp; my_lrs = o_lrs;
            }
        }
        if (lane == 0) {
            s_red_rel[warp_id] = my_rel;
            s_red_empty[warp_id] = my_empty;
            s_red_lrs[warp_id] = my_lrs;
        }
        __syncthreads();
        if (tid == 0) {
            int32_t br = -1, be = 0;
            int64_t bl = (1LL << 62);
            for (int w = 0; w < 8; ++w) {
                if (victim_better(s_red_rel[w], s_red_empty[w], s_red_lrs[w], br, be, bl)) {
                    br = s_red_rel[w]; be = s_red_empty[w]; bl = s_red_lrs[w];
                }
            }
            s_best_rel = br;
            if (br >= 0) {
                int32_t best_slot = sink + br;
                if (br < kMaxSparseSlots) s_prot[br >> 5] |= (1u << (br & 31));
                int32_t old_cpu = s_stage.sparse_g2c[br];
                if (old_cpu >= 0 && old_cpu < M) c2g[old_cpu] = -1;
                int32_t new_cpu = s_misses[j];
                s_stage.sparse_g2c[br] = new_cpu;
                c2g[new_cpu] = best_slot;
                s_sparse_lrs[br] = step;
                src_cpu_blocks[h * C + j] = new_cpu;
                dst_gpu_slots[h * C + j]  = best_slot;
                admit_valid[h * C + j]    = 1;
                ++admitted_local;
            }
        }
        __syncthreads();
        if (s_best_rel < 0) break;
    }

    if (tid == 0 && admitted_local > 0u && admitted_counter != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(admitted_counter),
                  static_cast<unsigned long long>(admitted_local));
    }
    __syncthreads();
    for (int32_t rel = tid; rel < s_cnt; rel += 256) {
        g2c[sink + rel] = s_stage.sparse_g2c[rel];
        lrs_row[sink + rel] = s_sparse_lrs[rel];
    }
}

// ---- 3. Zero-Copy UVA & Staged Host KV -> GPU Hot Slab Gather (NHD FP16) ----

__global__ void uva_gather_int8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    const int32_t* __restrict__ src_blks, const int32_t* __restrict__ dst_slots,
    const uint8_t* __restrict__ valid,
    int32_t H_kv, int32_t C, int32_t M, int32_t W, int32_t B, int32_t D
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !valid[task]) return;
    const int32_t h = task / C;
    const int32_t sb = src_blks[task], ds = dst_slots[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    const int64_t src_idx = static_cast<int64_t>(h) * M + sb;
    const int8_t* sk_src = cpu_k + src_idx * blk_elems;
    const int8_t* sv_src = cpu_v + src_idx * blk_elems;
    const float* ks_ptr = cpu_sk + src_idx * B;
    const float* vs_ptr = cpu_sv + src_idx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;

    if ((D & 3) == 0 && (((reinterpret_cast<uintptr_t>(sk_src) | reinterpret_cast<uintptr_t>(sv_src)) & 3u) == 0u)) {
        const int64_t vecs = blk_elems >> 2;
        const uint32_t* k4 = reinterpret_cast<const uint32_t*>(sk_src);
        const uint32_t* v4 = reinterpret_cast<const uint32_t*>(sv_src);
        for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
            int64_t base = v << 2;
            int64_t tok = base / D;
            int64_t d0  = base - tok * D;
            float ks = ks_ptr[tok], vs = vs_ptr[tok];
            uint32_t pk = k4[v], pv = v4[v];
            int8_t ck[4], cv[4];
            memcpy(ck, &pk, 4); memcpy(cv, &pv, 4);
            int64_t off = tok * tok_stride + d0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dk[off + i] = __float2half(static_cast<float>(ck[i]) * ks);
                dv[off + i] = __float2half(static_cast<float>(cv[i]) * vs);
            }
        }
    } else {
        for (int64_t idx = threadIdx.x; idx < blk_elems; idx += blockDim.x) {
            int64_t tok = idx / D, d = idx - tok * D;
            int64_t off = tok * tok_stride + d;
            dk[off] = __float2half(static_cast<float>(sk_src[idx]) * ks_ptr[tok]);
            dv[off] = __float2half(static_cast<float>(sv_src[idx]) * vs_ptr[tok]);
        }
    }
}

template <int D_CONST>
__global__ void uva_gather_wht4_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    const int32_t* __restrict__ src_blks, const int32_t* __restrict__ dst_slots,
    const uint8_t* __restrict__ valid,
    int32_t H_kv, int32_t C, int32_t M, int32_t W, int32_t B
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !valid[task]) return;
    const int32_t h = task / C;
    const int32_t sb = src_blks[task], ds = dst_slots[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    constexpr int32_t D_HALF = D_CONST / 2;
    const int64_t blk_bytes = static_cast<int64_t>(B) * D_HALF;
    const int64_t src_idx = static_cast<int64_t>(h) * M + sb;
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(cpu_k) + src_idx * blk_bytes;
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(cpu_v) + src_idx * blk_bytes;
    const float* ks_ptr = cpu_sk + src_idx * B;
    const float* vs_ptr = cpu_sv + src_idx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk_src + static_cast<int64_t>(tok) * D_HALF, ks_ptr[tok],
                                                 signs, dk + static_cast<int64_t>(tok) * tok_stride, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv_src + static_cast<int64_t>(tok) * D_HALF, vs_ptr[tok],
                                                 signs, dv + static_cast<int64_t>(tok) * tok_stride, lane);
    }
}

// Non-UVA staged gather kernels (reads packed GPU staging buffer [n_valid, B, host_kv_dim])
__global__ void staged_gather_int8_kernel(
    const int8_t* __restrict__ st_k, const int8_t* __restrict__ st_v,
    const float* __restrict__ st_sk, const float* __restrict__ st_sv,
    const int32_t* __restrict__ th, const int32_t* __restrict__ ts,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int32_t n_valid, int32_t H_kv, int32_t W, int32_t B, int32_t D
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;
    const int32_t h = th[task], ds = ts[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    const int8_t* sk_src = st_k + static_cast<int64_t>(task) * blk_elems;
    const int8_t* sv_src = st_v + static_cast<int64_t>(task) * blk_elems;
    const float* ks_ptr = st_sk + static_cast<int64_t>(task) * B;
    const float* vs_ptr = st_sv + static_cast<int64_t>(task) * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;
    for (int64_t idx = threadIdx.x; idx < blk_elems; idx += blockDim.x) {
        int64_t tok = idx / D, d = idx - tok * D;
        int64_t off = tok * tok_stride + d;
        dk[off] = __float2half(static_cast<float>(sk_src[idx]) * ks_ptr[tok]);
        dv[off] = __float2half(static_cast<float>(sv_src[idx]) * vs_ptr[tok]);
    }
}

template <int D_CONST>
__global__ void staged_gather_wht4_kernel(
    const int8_t* __restrict__ st_k, const int8_t* __restrict__ st_v,
    const float* __restrict__ st_sk, const float* __restrict__ st_sv,
    const float* __restrict__ signs,
    const int32_t* __restrict__ th, const int32_t* __restrict__ ts,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int32_t n_valid, int32_t H_kv, int32_t W, int32_t B
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;
    const int32_t h = th[task], ds = ts[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    constexpr int32_t D_HALF = D_CONST / 2;
    const int64_t blk_bytes = static_cast<int64_t>(B) * D_HALF;
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(st_k) + static_cast<int64_t>(task) * blk_bytes;
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(st_v) + static_cast<int64_t>(task) * blk_bytes;
    const float* ks_ptr = st_sk + static_cast<int64_t>(task) * B;
    const float* vs_ptr = st_sv + static_cast<int64_t>(task) * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk_src + static_cast<int64_t>(tok) * D_HALF, ks_ptr[tok],
                                                 signs, dk + static_cast<int64_t>(tok) * tok_stride, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv_src + static_cast<int64_t>(tok) * D_HALF, vs_ptr[tok],
                                                 signs, dv + static_cast<int64_t>(tok) * tok_stride, lane);
    }
}

// ---- 4. 1-Launch Block-Boundary Flush + Ring Rotate + Seal + Zero + Rebind ----
// Handles BOTH linear fill (`new_blk < W`: flush & seal prev_slot = prev_blk, zero new_slot = new_blk, no ring rotate)
// AND sparse steady state (`new_blk >= W`: flush & seal tail_slot = W-1, copy -> ring_slot, zero W-1, rebind).

template <int D_CONST, bool SPHERE, bool WHT4>
__global__ void flush_rotate_seal_kernel(
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int8_t* __restrict__ cpu_k, int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_sk, float* __restrict__ cpu_sv,
    int32_t* __restrict__ gpu_to_cpu, int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    const float* __restrict__ tail_k_min, const float* __restrict__ tail_k_max,
    int8_t* __restrict__ idx_k_min, int8_t* __restrict__ idx_k_max,
    float* __restrict__ idx_smin, float* __restrict__ idx_smax,
    const float* __restrict__ wht_signs,
    uint8_t* __restrict__ sphere_packed, float* __restrict__ sphere_scale, half* __restrict__ sphere_radii,
    int32_t H_kv, int32_t W, int32_t M, int32_t B, int32_t D_runtime, int32_t rope_dim,
    int32_t max_seq_len, int32_t local_blocks, int32_t lstart,
    int32_t cpu_M, int32_t cpu_dst_blk,
    int32_t static_pos, int64_t step,
    const long long* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr, bool fit_scale
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    int32_t pos = static_pos;
    if (d_pos_ptr != nullptr) pos = static_cast<int32_t>(*d_pos_ptr);
    else if (d_seq_len_ptr != nullptr) pos = *d_seq_len_ptr;
    if (pos <= 0 || pos >= max_seq_len) return;
    const int32_t new_blk = pos / B;
    if (pos != new_blk * B) return;   // not on a block boundary
    if (d_step_ptr != nullptr) step = *d_step_ptr;

    const int32_t prev_blk  = new_blk - 1;
    const int32_t prev_slot = (new_blk < W) ? prev_blk : (W - 1);
    const int32_t new_slot  = (new_blk < W) ? new_blk  : (W - 1);
    const int32_t ring_slot = (new_blk < W) ? -1 : canonical_ring_slot(prev_blk, lstart, local_blocks);
    const int32_t host_blk  = (cpu_dst_blk >= 0) ? cpu_dst_blk : prev_blk;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int32_t D = (D_CONST > 0) ? D_CONST : D_runtime;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t slot_stride = static_cast<int64_t>(B) * tok_stride;
    const int64_t head_off = static_cast<int64_t>(h) * D;
    const int64_t blk_elems = static_cast<int64_t>(B) * D;

    // 1) Quantize & flush prev_slot -> pinned host (or non-UVA flush staging at host_blk)
    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M && host_blk >= 0 && host_blk < cpu_M) {
        const int64_t src_base = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
        const int64_t dst_blk_idx = static_cast<int64_t>(h) * cpu_M + host_blk;
        float* sk_ptr = cpu_sk + dst_blk_idx * B;
        float* sv_ptr = cpu_sv + dst_blk_idx * B;
        if constexpr (WHT4) {
            constexpr int32_t DH = D_CONST / 2;
            uint8_t* dk = reinterpret_cast<uint8_t*>(cpu_k) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            uint8_t* dv = reinterpret_cast<uint8_t*>(cpu_v) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            for (int32_t t = warp_id; t < B; t += 8) {
                const half* tk = hot_k + src_base + static_cast<int64_t>(t) * tok_stride;
                const half* tv = hot_v + src_base + static_cast<int64_t>(t) * tok_stride;
                quantize_vec_wht4_warp<half, D_CONST>(tk, wht_signs, dk + static_cast<int64_t>(t) * DH, sk_ptr + t, lane);
                quantize_vec_wht4_warp<half, D_CONST>(tv, wht_signs, dv + static_cast<int64_t>(t) * DH, sv_ptr + t, lane);
            }
        } else {
            int8_t* dk = cpu_k + dst_blk_idx * blk_elems;
            int8_t* dv = cpu_v + dst_blk_idx * blk_elems;
            for (int32_t t = warp_id; t < B; t += 8) {
                const half* tk = hot_k + src_base + static_cast<int64_t>(t) * tok_stride;
                const half* tv = hot_v + src_base + static_cast<int64_t>(t) * tok_stride;
                quantize_token_int8_warp<half>(tk, tv, dk + static_cast<int64_t>(t) * D, dv + static_cast<int64_t>(t) * D,
                                               sk_ptr + t, sv_ptr + t, D, lane, fit_scale);
            }
        }
    }

    // 2) Copy prev_slot -> ring_slot when rotating into local ring
    if (ring_slot >= 0 && ring_slot < W && ring_slot != prev_slot) {
        const int64_t src_base = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
        const int64_t dst_base = static_cast<int64_t>(ring_slot) * slot_stride + head_off;
        for (int64_t idx = tid; idx < blk_elems; idx += 256) {
            int64_t t = idx / D, d = idx - t * D;
            int64_t off = t * tok_stride + d;
            hot_k[dst_base + off] = hot_k[src_base + off];
            hot_v[dst_base + off] = hot_v[src_base + off];
        }
    }

    // 3) Seal completed block into GPU index (BEFORE zeroing new_slot, since prev_slot == new_slot == W-1!)
    if constexpr (SPHERE) {
        if (sphere_packed && warp_id == 0 && prev_slot >= 0 && prev_blk >= 0 && prev_blk < M) {
            const int64_t src_base = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
            const int64_t bidx = static_cast<int64_t>(h) * M + prev_blk;
            seal_sphere_block_warp<half, D_CONST>(
                hot_k + src_base, tok_stride, wht_signs, B, rope_dim,
                sphere_packed + bidx * (D_CONST / 2), sphere_scale + bidx, sphere_radii + bidx * 2, lane);
        }
    } else {
        if (prev_blk >= 0 && prev_blk < M && tail_k_min != nullptr && idx_k_min != nullptr) {
            const int64_t bidx = static_cast<int64_t>(h) * M + prev_blk;
            seal_quest_int8_head(
                tail_k_min + static_cast<int64_t>(h) * D, tail_k_max + static_cast<int64_t>(h) * D,
                idx_k_min + bidx * D, idx_k_max + bidx * D,
                idx_smin + bidx, idx_smax + bidx, D, warp_id, lane);
        }
    }

    __syncthreads();

    // 4) Zero new_slot
    if (new_slot >= 0 && new_slot < W) {
        const int64_t dst_base = static_cast<int64_t>(new_slot) * slot_stride + head_off;
        const half zf = __float2half(0.0f);
        for (int64_t idx = tid; idx < blk_elems; idx += 256) {
            int64_t t = idx / D, d = idx - t * D;
            int64_t off = t * tok_stride + d;
            hot_k[dst_base + off] = zf;
            hot_v[dst_base + off] = zf;
        }
    }

    // 5) Rebind page tables (ring first, then new open slot)
    if (tid == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

// ---- 5. Single-Token Decode Append (Dynamic / CUDA-Graph-Safe & Eager) ----
// Grid: (1), Block: (256). Writes hot_k/hot_v using __float2half (bit-identical to store_f16!),
// updates open-tail FP32 extrema (Quest mode), rebinds on off == 0, updates *d_seq_len and *d_eff_pos.
__global__ void append_decode_token_kernel(
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    float* __restrict__ tail_k_min, float* __restrict__ tail_k_max,
    int32_t* __restrict__ gpu_to_cpu, int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    const float* __restrict__ k_new, const float* __restrict__ v_new,
    const long long* __restrict__ d_pos_ptr,
    int32_t* __restrict__ d_seq_len, const int64_t* __restrict__ d_step_ptr,
    long long* __restrict__ d_eff_pos,
    int32_t static_pos, int64_t static_step,
    int32_t H_kv, int32_t W, int32_t M, int32_t B, int32_t D, int32_t max_seq_len
) {
    int32_t pos = static_pos;
    if (d_pos_ptr != nullptr) pos = static_cast<int32_t>(*d_pos_ptr);
    else if (static_pos < 0 && d_seq_len != nullptr) pos = *d_seq_len;
    if (pos < 0 || pos >= max_seq_len) return;
    int64_t step = (d_step_ptr != nullptr) ? (*d_step_ptr) : static_step;

    const int32_t blk = pos / B;
    const int32_t off = pos - blk * B;
    const int32_t dst_slot = (blk < W) ? blk : (W - 1);
    const int32_t dst_row  = dst_slot * B + off;
    const int64_t total    = static_cast<int64_t>(H_kv) * D;
    const int64_t row_off  = static_cast<int64_t>(dst_row) * total;

    for (int64_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const half kv = __float2half(k_new[idx]);
        const half vv = __float2half(v_new[idx]);
        hot_k[row_off + idx] = kv;
        hot_v[row_off + idx] = vv;

        if (tail_k_min != nullptr) {
            const float f = __half2float(kv);
            if (off == 0) {
                tail_k_min[idx] = f;
                tail_k_max[idx] = f;
            } else {
                tail_k_min[idx] = fminf(tail_k_min[idx], f);
                tail_k_max[idx] = fmaxf(tail_k_max[idx], f);
            }
        }
        if (off == 0) {
            int32_t h = static_cast<int32_t>(idx / D);
            int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);
            if (d == 0) {
                rebind_slot(gpu_to_cpu + static_cast<int64_t>(h) * W,
                            cpu_to_gpu + static_cast<int64_t>(h) * M, W, M, dst_slot, blk);
                last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (d_seq_len) *d_seq_len = pos + 1;
        if (d_eff_pos) *d_eff_pos = static_cast<long long>(dst_row);
    }
}

// ---- 6. Prefill Block Quantize + Index Seal Kernels ----
// Quantize `n_blks` full blocks starting at `blk0` directly from FP32 NHD `[n_tokens, H_kv, D]`
// (token offset `tok0 = blk0 * B - start_pos`, may start mid-block if handled separately; here all
// tokens of each full block lie inside `k_in`/`v_in`, OR come from host/hot_k for boundary block).

template <int D_CONST, bool SPHERE, bool WHT4>
__global__ void prefill_seal_full_blocks_kernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in, // NHD FP32 [n_tok, H_kv, D]
    int8_t* __restrict__ cpu_k, int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_sk, float* __restrict__ cpu_sv,
    int8_t* __restrict__ idx_k_min, int8_t* __restrict__ idx_k_max,
    float* __restrict__ idx_smin, float* __restrict__ idx_smax,
    const float* __restrict__ wht_signs,
    uint8_t* __restrict__ sphere_packed, float* __restrict__ sphere_scale, half* __restrict__ sphere_radii,
    int32_t H_kv, int32_t M, int32_t cpu_M, int32_t B, int32_t D_runtime, int32_t rope_dim,
    int32_t blk0, int32_t cpu_blk0, int32_t n_blks, int32_t in_tok_offset, bool fit_scale
) {
    const int32_t bi = static_cast<int32_t>(blockIdx.x);
    const int32_t h  = static_cast<int32_t>(blockIdx.y);
    if (bi >= n_blks || h >= H_kv) return;

    const int32_t blk     = blk0 + bi;
    const int32_t cpu_blk = cpu_blk0 + bi;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int32_t D = (D_CONST > 0) ? D_CONST : D_runtime;
    const int64_t in_tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t in_blk_base = static_cast<int64_t>(in_tok_offset + bi * B) * in_tok_stride + static_cast<int64_t>(h) * D;
    const int64_t dst_blk_idx = static_cast<int64_t>(h) * cpu_M + cpu_blk;
    float* sk_ptr = cpu_sk + dst_blk_idx * B;
    float* sv_ptr = cpu_sv + dst_blk_idx * B;

    // 1) Quantize each token in block -> host KV (matches FP16-rounded values for exact parity with hot slab)
    if constexpr (WHT4) {
        constexpr int32_t DH = D_CONST / 2;
        uint8_t* dk = reinterpret_cast<uint8_t*>(cpu_k) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
        uint8_t* dv = reinterpret_cast<uint8_t*>(cpu_v) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
        for (int32_t t = warp_id; t < B; t += 8) {
            const float* tk = k_in + in_blk_base + static_cast<int64_t>(t) * in_tok_stride;
            const float* tv = v_in + in_blk_base + static_cast<int64_t>(t) * in_tok_stride;
            quantize_vec_wht4_warp<float, D_CONST>(tk, wht_signs, dk + static_cast<int64_t>(t) * DH, sk_ptr + t, lane);
            quantize_vec_wht4_warp<float, D_CONST>(tv, wht_signs, dv + static_cast<int64_t>(t) * DH, sv_ptr + t, lane);
        }
    } else {
        int8_t* dk = cpu_k + dst_blk_idx * (static_cast<int64_t>(B) * D);
        int8_t* dv = cpu_v + dst_blk_idx * (static_cast<int64_t>(B) * D);
        for (int32_t t = warp_id; t < B; t += 8) {
            const float* tk = k_in + in_blk_base + static_cast<int64_t>(t) * in_tok_stride;
            const float* tv = v_in + in_blk_base + static_cast<int64_t>(t) * in_tok_stride;
            quantize_token_int8_warp<float>(tk, tv, dk + static_cast<int64_t>(t) * D, dv + static_cast<int64_t>(t) * D,
                                            sk_ptr + t, sv_ptr + t, D, lane, fit_scale);
        }
    }

    // 2) Seal GPU index for block `blk`
    const int64_t idx_blk = static_cast<int64_t>(h) * M + blk;
    if constexpr (SPHERE) {
        if (sphere_packed && warp_id == 0) {
            seal_sphere_block_warp<float, D_CONST>(
                k_in + in_blk_base, in_tok_stride, wht_signs, B, rope_dim,
                sphere_packed + idx_blk * (D_CONST / 2), sphere_scale + idx_blk, sphere_radii + idx_blk * 2, lane);
        }
    } else if (idx_k_min) {
        // Compute exact per-dim min/max across B tokens into shared memory, then outward-round into INT8
        extern __shared__ float smem_mm[];
        float* s_min = smem_mm;
        float* s_max = smem_mm + D;
        for (int32_t d = tid; d < D; d += 256) {
            float mn = __half2float(__float2half(k_in[in_blk_base + d]));
            float mx = mn;
            for (int32_t t = 1; t < B; ++t) {
                float f = __half2float(__float2half(k_in[in_blk_base + static_cast<int64_t>(t) * in_tok_stride + d]));
                mn = fminf(mn, f);
                mx = fmaxf(mx, f);
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        __syncthreads();
        seal_quest_int8_head(s_min, s_max, idx_k_min + idx_blk * D, idx_k_max + idx_blk * D,
                             idx_smin + idx_blk, idx_smax + idx_blk, D, warp_id, lane);
    }
}

// Seal & quantize ONE full block already sitting in FP16 hot_k/hot_v[src_slot] -> host[host_blk] & index[blk]
template <int D_CONST, bool SPHERE, bool WHT4>
__global__ void seal_hot_slot_block_kernel(
    const half* __restrict__ hot_k, const half* __restrict__ hot_v,
    int8_t* __restrict__ cpu_k, int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_sk, float* __restrict__ cpu_sv,
    int8_t* __restrict__ idx_k_min, int8_t* __restrict__ idx_k_max,
    float* __restrict__ idx_smin, float* __restrict__ idx_smax,
    const float* __restrict__ wht_signs,
    uint8_t* __restrict__ sphere_packed, float* __restrict__ sphere_scale, half* __restrict__ sphere_radii,
    int32_t H_kv, int32_t M, int32_t cpu_M, int32_t B, int32_t D_runtime, int32_t rope_dim,
    int32_t src_slot, int32_t blk, int32_t host_blk, bool fit_scale
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int32_t D = (D_CONST > 0) ? D_CONST : D_runtime;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t src_base = static_cast<int64_t>(src_slot) * B * tok_stride + static_cast<int64_t>(h) * D;
    const int64_t dst_blk_idx = static_cast<int64_t>(h) * cpu_M + host_blk;
    float* sk_ptr = cpu_sk + dst_blk_idx * B;
    float* sv_ptr = cpu_sv + dst_blk_idx * B;

    if constexpr (WHT4) {
        constexpr int32_t DH = D_CONST / 2;
        uint8_t* dk = reinterpret_cast<uint8_t*>(cpu_k) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
        uint8_t* dv = reinterpret_cast<uint8_t*>(cpu_v) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
        for (int32_t t = warp_id; t < B; t += 8) {
            const half* tk = hot_k + src_base + static_cast<int64_t>(t) * tok_stride;
            const half* tv = hot_v + src_base + static_cast<int64_t>(t) * tok_stride;
            quantize_vec_wht4_warp<half, D_CONST>(tk, wht_signs, dk + static_cast<int64_t>(t) * DH, sk_ptr + t, lane);
            quantize_vec_wht4_warp<half, D_CONST>(tv, wht_signs, dv + static_cast<int64_t>(t) * DH, sv_ptr + t, lane);
        }
    } else {
        int8_t* dk = cpu_k + dst_blk_idx * (static_cast<int64_t>(B) * D);
        int8_t* dv = cpu_v + dst_blk_idx * (static_cast<int64_t>(B) * D);
        for (int32_t t = warp_id; t < B; t += 8) {
            const half* tk = hot_k + src_base + static_cast<int64_t>(t) * tok_stride;
            const half* tv = hot_v + src_base + static_cast<int64_t>(t) * tok_stride;
            quantize_token_int8_warp<half>(tk, tv, dk + static_cast<int64_t>(t) * D, dv + static_cast<int64_t>(t) * D,
                                           sk_ptr + t, sv_ptr + t, D, lane, fit_scale);
        }
    }

    const int64_t idx_blk = static_cast<int64_t>(h) * M + blk;
    if constexpr (SPHERE) {
        if (sphere_packed && warp_id == 0) {
            seal_sphere_block_warp<half, D_CONST>(
                hot_k + src_base, tok_stride, wht_signs, B, rope_dim,
                sphere_packed + idx_blk * (D_CONST / 2), sphere_scale + idx_blk, sphere_radii + idx_blk * 2, lane);
        }
    } else if (idx_k_min) {
        extern __shared__ float smem_mm[];
        float* s_min = smem_mm;
        float* s_max = smem_mm + D;
        for (int32_t d = tid; d < D; d += 256) {
            float mn = __half2float(hot_k[src_base + d]);
            float mx = mn;
            for (int32_t t = 1; t < B; ++t) {
                float f = __half2float(hot_k[src_base + static_cast<int64_t>(t) * tok_stride + d]);
                mn = fminf(mn, f);
                mx = fmaxf(mx, f);
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        __syncthreads();
        seal_quest_int8_head(s_min, s_max, idx_k_min + idx_blk * D, idx_k_max + idx_blk * D,
                             idx_smin + idx_blk, idx_smax + idx_blk, D, warp_id, lane);
    }
}

// Copy `count` contiguous FP32 NHD rows from `k_in`/`v_in` [in_row0 ..) into FP16 NHD `hot_k`/`hot_v` [dst_row0 ..)
__global__ void copy_f32_to_f16_rows_kernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int64_t in_row0, int64_t dst_row0, int32_t count, int32_t row_elems
) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t src_i = in_row0 * row_elems + idx;
    const int64_t dst_i = dst_row0 * row_elems + idx;
    hot_k[dst_i] = __float2half(k_in[src_i]);
    hot_v[dst_i] = __float2half(v_in[src_i]);
}

// Recompute exact FP32 tail_k_min / tail_k_max from hot_k[slot][0 .. valid_toks)
__global__ void recompute_tail_extrema_kernel(
    const half* __restrict__ hot_k, float* __restrict__ tail_k_min, float* __restrict__ tail_k_max,
    int32_t H_kv, int32_t B, int32_t D, int32_t slot, int32_t valid_toks
) {
    const int64_t total = static_cast<int64_t>(H_kv) * D;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t h = static_cast<int32_t>(idx / D);
    const int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);
    if (valid_toks <= 0) {
        tail_k_min[idx] = 0.0f;
        tail_k_max[idx] = 0.0f;
        return;
    }
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D + d;
    float mn = __half2float(hot_k[base]);
    float mx = mn;
    for (int32_t t = 1; t < valid_toks; ++t) {
        float f = __half2float(hot_k[base + static_cast<int64_t>(t) * tok_stride]);
        mn = fminf(mn, f);
        mx = fmaxf(mx, f);
    }
    tail_k_min[idx] = mn;
    tail_k_max[idx] = mx;
}

// Zero `count` rows starting at `dst_row0` in hot_k/hot_v
__global__ void zero_f16_rows_kernel(half* hot_k, half* hot_v, int64_t dst_row0, int32_t count, int32_t row_elems) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t dst_i = dst_row0 * row_elems + idx;
    hot_k[dst_i] = __float2half(0.0f);
    hot_v[dst_i] = __float2half(0.0f);
}

// ---- 7. Materialize Logical Range [row0, row0 + count) -> Contiguous NHD FP16 ----
// Dequantizes full-block rows from pinned host KV (INT8 or WHT-INT4) and copies any unsealed
// open-tail rows (`row >= flushed_blks * B`) directly from hot_k/hot_v[tail_slot].

// Only QSA consumes this archive. There is no Quest rotation or lookahead.
// Keep the open block in FP16 even when its final row is provisionally sealed.
// Retrying that position overwrites the provisional row and reseals the block.
__global__ void qsa_write(half* keys, half* vals, const float* k, const float* v,
                          int pos, const long long* live, int width, int B, int W) {
    if (live) pos += int(*live);
    const int row = min(pos / B, W - 1) * B + pos % B;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        keys[int64_t(row) * width + i] = __float2half(k[i]);
        vals[int64_t(row) * width + i] = __float2half(v[i]);
    }
}

__global__ void qsa_seal(const half* keys, const half* vals, int8_t* k, int8_t* v,
                         float* sk, float* sv, int pos, const long long* live,
                         int H, int M, int B, int W, int D, bool fit, int valid) {
    if (live) pos += int(*live);
    if ((pos + 1) % B) return;
    const int h = blockIdx.x, block = pos / B;
    for (int t = threadIdx.x / 32; t < valid; t += blockDim.x / 32) {
        const int64_t src = ((int64_t(min(block, W - 1)) * B + t) * H + h) * D;
        const int64_t dst = (int64_t(h) * M + block) * B + t;
        quantize_token_int8_warp(keys + src, vals + src, k + dst * D, v + dst * D,
                                 sk + dst, sv + dst, D, threadIdx.x % 32, fit);
    }
}

// Linear windows of three or more rows cannot cross a block boundary.
// Stage the open rows once and elect one reader per shared history group.
__global__ void qsa_window_rows(const long long* at, const int* ids, const int* steps, int* owner,
                                const float* k, const float* v, half* hot_k, half* hot_v,
                                half* keys, half* vals, int width, int B, int W) {
    const int row = blockIdx.x, pos = int(at[0]) + row, t = threadIdx.x;
    const int hot = min(pos / B, W - 1) * B + pos % B;
    for (int j = t; j < width; j += blockDim.x) {
        keys[pos * width + j] = hot_k[hot * width + j] = __float2half(k[row * width + j]);
        vals[pos * width + j] = hot_v[hot * width + j] = __float2half(v[row * width + j]);
    }
    for (int j = t * 4; j < steps[4 * row + 3]; j += blockDim.x * 4) {
        const int id = ids[2052 * row + j];
        if (id < at[0]) atomicMin(owner + id / 4, row);
    }
}

// After the dense prefix the terminal QSA path only needs the last hot
// slot for appends. Reuse earlier slots for the preceding selection. Copy
// after gathering so no reader can observe an overwritten slot. Never reuse
// the block containing the last proposal, even if provisionally sealed.
__global__ void remember_qsa(const int* rows, int* tags, const half* keys, const half* vals,
                             half* hot_k, half* hot_v, int width, int pos, const long long* live,
                             int B, int W) {
    if (live) pos += int(*live);
    if (pos < W * B) return;
    const int group = blockIdx.x, first = rows[4 * group];
    const int limit = pos / B * B;
    if (!threadIdx.x) {
        if (!group) tags[0] = limit;
        tags[1 + group] = first;
    }
    if (first >= limit) return;
    for (int i = threadIdx.x; i < 4 * width; i += blockDim.x) {
        const int64_t src = int64_t(first) * width + i;
        hot_k[group * 4 * width + i] = keys[src];
        hot_v[group * 4 * width + i] = vals[src];
    }
}

// A lane expands eight adjacent INT8 codes. Pack them into one aligned
// store so neighboring lanes write a contiguous span of the staging row.
__device__ __forceinline__ uint32_t qsa_half_pair(unsigned x, float scale) {
    const unsigned lo = __half_as_ushort(__float2half(float(int8_t(x)) * scale));
    const unsigned hi = __half_as_ushort(__float2half(float(int8_t(x >> 8)) * scale));
    return lo | (hi << 16);
}

__device__ __forceinline__ uint4 qsa_expand(int2 x, float scale) {
    return make_uint4(qsa_half_pair(x.x, scale), qsa_half_pair(unsigned(x.x) >> 16, scale),
                      qsa_half_pair(x.y, scale), qsa_half_pair(unsigned(x.y) >> 16, scale));
}

// Only the sealing query sees its block rounded to INT8. Earlier queries
// finish first. Refresh at most one block instead of gathering history again.
__global__ void qsa_refresh_sealed(const long long* at, int n, const int8_t* k, const int8_t* v,
                                   const float* sk, const float* sv, half* keys, half* vals, int H, int M, int B) {
    const int end = int(at[0]) + n;
    if (end % B) return;
    const int h = blockIdx.y, j = blockIdx.x, row = end - B + j;
    const int64_t src = int64_t(h) * M * B + row, dst = int64_t(row) * H + h;
    const int lane = threadIdx.x;
    reinterpret_cast<uint4*>(keys + dst * 256)[lane] =
        qsa_expand(reinterpret_cast<const int2*>(k + src * 256)[lane], sk[src]);
    reinterpret_cast<uint4*>(vals + dst * 256)[lane] =
        qsa_expand(reinterpret_cast<const int2*>(v + src * 256)[lane], sv[src]);
}

// CUDA graphs outlive individual prompts. Read the valid extent on replay.
struct QsaMirror {
    int8_t* k = nullptr;
    int8_t* v = nullptr;
    float* sk = nullptr;
    float* sv = nullptr;
    int* sealed = nullptr;
    int capacity = 0;
};

// Keep mirror selection out of the large prefill grids. Those launches
// already split the input by residency and pass the correct planes directly.
template <bool Decode = false, bool Tree = false>
__global__ void materialize_range_int8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const half* __restrict__ hot_k, const half* __restrict__ hot_v,
    half* __restrict__ dst_k, half* __restrict__ dst_v,
    int32_t H_kv, int32_t M, int32_t B, int32_t D,
    int32_t row0, int32_t count, int32_t flushed_rows, int32_t tail_slot,
    const int32_t* selected = nullptr, int32_t limit = 0,
    const long long* live = nullptr, int slots = 0, const int* tags = nullptr, QsaMirror mirror = {},
    const int* steps = nullptr, const int* owner = nullptr
) {
    if (slots) {
        if (live) limit += int(*live);
        count = selected ? 2048 + limit % 4 : limit;
        flushed_rows = limit / B * B;
        tail_slot = min(limit / B, slots - 1);
    }
    if constexpr (Tree) {
        count = steps[4 * blockIdx.z + 3];
        selected += 2052 * blockIdx.z;
    }
    // Qwen4 selects four consecutive cells per group. Issue their four
    // warps together so repeated groups retire with one block dispatch.
    const int lane = Tree ? int(threadIdx.x % 32) : int(threadIdx.x);
    const int lanes = Tree ? 32 : int(blockDim.x);
    const int32_t r = Tree ? int(4 * blockIdx.x + threadIdx.x / 32) : int(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (r >= count || h >= H_kv) return;
    const int32_t log_row = selected ? selected[r] : row0 + r;
    if (selected && (log_row < 0 || log_row >= limit)) return;
    // Speculative nodes already occupy private FP16 rows. Only the first
    // query selecting a historical group stages it, avoiding racing stores.
    if constexpr (Tree) {
        if (owner[log_row / 4] != int(blockIdx.z)) return;
    }
    const int32_t dst_row = selected ? log_row : r;
    const int64_t dst_off = (static_cast<int64_t>(dst_row) * H_kv + h) * D;

    const bool mirrored = Decode && mirror.sealed && log_row < *mirror.sealed && log_row < flushed_rows;
    if (!mirrored && tags && log_row < tags[0]) {
        const int group = log_row & ~3;
        const int size = min(512, (slots - 1) * B / 4);
        int lo = 0, hi = size;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (tags[1 + mid] < group) lo = mid + 1;
            else hi = mid;
        }
        if (lo < size && tags[1 + lo] == group) {
            const int src = ((4 * lo + log_row % 4) * H_kv + h) * D;
            for (int d = lane; d < D; d += lanes) {
                dst_k[dst_off + d] = hot_k[src + d];
                dst_v[dst_off + d] = hot_v[src + d];
            }
            return;
        }
    }
    if (log_row < flushed_rows) {
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        const int pitch = mirrored ? mirror.capacity / B : M;
        const auto* src_k = mirrored ? mirror.k : cpu_k;
        const auto* src_v = mirrored ? mirror.v : cpu_v;
        const auto* src_sk = mirrored ? mirror.sk : cpu_sk;
        const auto* src_sv = mirrored ? mirror.sv : cpu_sv;
        const int64_t bidx = static_cast<int64_t>(h) * pitch + blk;
        const int64_t src_base = (bidx * B + off) * D;
        // One warp owns a Qwen4 row and head. Fetch eight consecutive
        // bytes per lane and share the scale transaction across that warp.
        // The archive and output offsets are multiples of a 256-element row.
        if (slots && D == 256) {
            const int d = lane * 8;
            const int2 k = *reinterpret_cast<const int2*>(src_k + src_base + d);
            const int2 v = *reinterpret_cast<const int2*>(src_v + src_base + d);
            const float ks = src_sk[bidx * B + off], vs = src_sv[bidx * B + off];
            if (Decode && ((uintptr_t(dst_k) | uintptr_t(dst_v)) & 15u) == 0) {
                *reinterpret_cast<uint4*>(dst_k + dst_off + d) = qsa_expand(k, ks);
                *reinterpret_cast<uint4*>(dst_v + dst_off + d) = qsa_expand(v, vs);
                return;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int8_t x = int8_t(unsigned(j < 4 ? k.x : k.y) >> (8 * (j % 4)));
                const int8_t y = int8_t(unsigned(j < 4 ? v.x : v.y) >> (8 * (j % 4)));
                dst_k[dst_off + d + j] = __float2half(float(x) * ks);
                dst_v[dst_off + d + j] = __float2half(float(y) * vs);
            }
            return;
        }
        const float ks = src_sk[bidx * B + off];
        const float vs = src_sv[bidx * B + off];
        for (int32_t d = lane; d < D; d += lanes) {
            dst_k[dst_off + d] = __float2half(static_cast<float>(src_k[src_base + d]) * ks);
            dst_v[dst_off + d] = __float2half(static_cast<float>(src_v[src_base + d]) * vs);
        }
    } else {
        const int32_t off = log_row - flushed_rows;
        const int64_t hot_row = static_cast<int64_t>(tail_slot) * B + off;
        const int64_t src_off = (hot_row * H_kv + h) * D;
        for (int32_t d = lane; d < D; d += lanes) {
            dst_k[dst_off + d] = hot_k[src_off + d];
            dst_v[dst_off + d] = hot_v[src_off + d];
        }
    }
}

template <int D_CONST>
__global__ void materialize_range_wht4_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs,
    const half* __restrict__ hot_k, const half* __restrict__ hot_v,
    half* __restrict__ dst_k, half* __restrict__ dst_v,
    int32_t H_kv, int32_t M, int32_t B,
    int32_t row0, int32_t count, int32_t flushed_rows, int32_t tail_slot
) {
    // 1 warp per (row, h) -> 8 warps per block
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t item = static_cast<int32_t>(blockIdx.x) * 8 + warp_id;
    const int32_t total_items = count * H_kv;
    if (item >= total_items) return;
    const int32_t r = item / H_kv;
    const int32_t h = item - r * H_kv;
    const int32_t log_row = row0 + r;
    const int64_t dst_off = static_cast<int64_t>(item) * D_CONST;

    if (log_row < flushed_rows) {
        constexpr int32_t DH = D_CONST / 2;
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        const int64_t bidx = static_cast<int64_t>(h) * M + blk;
        const int64_t src_base = (bidx * B + off) * DH;
        const uint8_t* sk = reinterpret_cast<const uint8_t*>(cpu_k) + src_base;
        const uint8_t* sv = reinterpret_cast<const uint8_t*>(cpu_v) + src_base;
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk, cpu_sk[bidx * B + off], signs, dst_k + dst_off, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv, cpu_sv[bidx * B + off], signs, dst_v + dst_off, lane);
    } else {
        const int32_t off = log_row - flushed_rows;
        const int64_t hot_row = static_cast<int64_t>(tail_slot) * B + off;
        const int64_t src_off = (hot_row * H_kv + h) * D_CONST;
        for (int32_t d = lane; d < D_CONST; d += 32) {
            dst_k[dst_off + d] = hot_k[src_off + d];
            dst_v[dst_off + d] = hot_v[src_off + d];
        }
    }
}

// Re-seed hot slab from host KV according to `gpu_to_cpu[H_kv, W]` (for truncate / prefill / import)
__global__ void reseed_hot_from_host_int8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const int32_t* __restrict__ gpu_to_cpu, const uint8_t* __restrict__ reseed_prefix,
    int32_t prefix_slots,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int32_t H_kv, int32_t M, int32_t W, int32_t B, int32_t D,
    int32_t flushed_blks
) {
    const int32_t slot = static_cast<int32_t>(blockIdx.x);
    const int32_t h    = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;
    if (reseed_prefix && slot < prefix_slots && !reseed_prefix[static_cast<int64_t>(h) * prefix_slots + slot]) return;
    const int32_t blk = gpu_to_cpu[static_cast<int64_t>(h) * W + slot];
    if (blk < 0 || blk >= flushed_blks) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    const int64_t bidx = static_cast<int64_t>(h) * M + blk;
    const int8_t* sk_src = cpu_k + bidx * blk_elems;
    const int8_t* sv_src = cpu_v + bidx * blk_elems;
    const float* ks_ptr = cpu_sk + bidx * B;
    const float* vs_ptr = cpu_sv + bidx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t dst_base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;
    for (int64_t idx = threadIdx.x; idx < blk_elems; idx += blockDim.x) {
        int64_t tok = idx / D, d = idx - tok * D;
        int64_t off = tok * tok_stride + d;
        dk[off] = __float2half(static_cast<float>(sk_src[idx]) * ks_ptr[tok]);
        dv[off] = __float2half(static_cast<float>(sv_src[idx]) * vs_ptr[tok]);
    }
}

template <int D_CONST>
__global__ void reseed_hot_from_host_wht4_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs, const int32_t* __restrict__ gpu_to_cpu,
    const uint8_t* __restrict__ reseed_prefix, int32_t prefix_slots,
    half* __restrict__ hot_k, half* __restrict__ hot_v,
    int32_t H_kv, int32_t M, int32_t W, int32_t B, int32_t flushed_blks
) {
    const int32_t slot = static_cast<int32_t>(blockIdx.x);
    const int32_t h    = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;
    if (reseed_prefix && slot < prefix_slots && !reseed_prefix[static_cast<int64_t>(h) * prefix_slots + slot]) return;
    const int32_t blk = gpu_to_cpu[static_cast<int64_t>(h) * W + slot];
    if (blk < 0 || blk >= flushed_blks) return;

    constexpr int32_t DH = D_CONST / 2;
    const int64_t bidx = static_cast<int64_t>(h) * M + blk;
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(cpu_k) + bidx * (static_cast<int64_t>(B) * DH);
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(cpu_v) + bidx * (static_cast<int64_t>(B) * DH);
    const float* ks_ptr = cpu_sk + bidx * B;
    const float* vs_ptr = cpu_sv + bidx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t dst_base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    half* dk = hot_k + dst_base;
    half* dv = hot_v + dst_base;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk_src + static_cast<int64_t>(tok) * DH, ks_ptr[tok],
                                                 signs, dk + static_cast<int64_t>(tok) * tok_stride, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv_src + static_cast<int64_t>(tok) * DH, vs_ptr[tok],
                                                 signs, dv + static_cast<int64_t>(tok) * tok_stride, lane);
    }
}

// Convert FP16 NHD [n_rows, H_kv, D] -> FP32 NHD [n_rows, H_kv, D] (for import_rows_f16)
__global__ void f16_to_f32_kernel(const half* src, float* dst, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// ============================================================================
// ---- 8. Opt-in Q8_0 GPU Hot Slab Helpers & Kernels (WHI-1372, P2-C) ----
// ============================================================================

__device__ __forceinline__ float2 load_q8_pair_f32(const int8_t* codes, const half* scales, int32_t d0) {
    const float sc = __half2float(scales[d0 >> 5]);
    return make_float2(static_cast<float>(codes[d0]) * sc, static_cast<float>(codes[d0 + 1]) * sc);
}

// The QSA host archive has one fitted scale per token and head. The
// active window instead has one FP16 scale per 32 values.
struct Q8Values {
    const int8_t* codes;
    const half* scales;
    __device__ float operator[](int i) const { return float(codes[i]) * __half2float(scales[i >> 5]); }
};

template<bool Fit = false>
__device__ __forceinline__ void quantize_token_int8_from_q8_warp(
    const int8_t* __restrict__ tk_c, const half* __restrict__ tk_s,
    const int8_t* __restrict__ tv_c, const half* __restrict__ tv_s,
    int8_t* __restrict__ dtk, int8_t* __restrict__ dtv,
    float* __restrict__ out_sk, float* __restrict__ out_sv,
    int32_t D, int lane
) {
    float mk = 0.0f, mv = 0.0f;
    for (int32_t d = lane; d < D; d += 32) {
        float fk = fabsf(static_cast<float>(tk_c[d]) * __half2float(tk_s[d >> 5]));
        float fv = fabsf(static_cast<float>(tv_c[d]) * __half2float(tv_s[d >> 5]));
        if (fk > mk) mk = fk;
        if (fv > mv) mv = fv;
    }
    mk = warp_max_all_f32(mk);
    mv = warp_max_all_f32(mv);
    float sk = fmaxf(__fdiv_rn(mk, 127.0f), 1e-7f);
    float sv = fmaxf(__fdiv_rn(mv, 127.0f), 1e-7f);
    float inv_sk = __fdiv_rn(1.0f, sk);
    float inv_sv = __fdiv_rn(1.0f, sv);
    if constexpr (Fit) {
        store_fitted_int8(Q8Values{tk_c, tk_s}, dtk, out_sk, D, lane, sk, inv_sk);
        store_fitted_int8(Q8Values{tv_c, tv_s}, dtv, out_sv, D, lane, sv, inv_sv);
        return;
    }
    if (lane == 0) {
        *out_sk = sk;
        *out_sv = sv;
    }
    for (int32_t d = lane; d < D; d += 32) {
        float fk = static_cast<float>(tk_c[d]) * __half2float(tk_s[d >> 5]);
        float fv = static_cast<float>(tv_c[d]) * __half2float(tv_s[d >> 5]);
        dtk[d] = static_cast<int8_t>(fminf(fmaxf(rintf(fk * inv_sk), -127.0f), 127.0f));
        dtv[d] = static_cast<int8_t>(fminf(fmaxf(rintf(fv * inv_sv), -127.0f), 127.0f));
    }
}

__global__ void qsa_seal_q8(const int8_t* keys, const int8_t* values, const half* ks, const half* vs,
                            int8_t* k, int8_t* v, float* sk, float* sv,
                            int slot, int block, int valid, int H, int M, int B, int D,
                            int pos = 0, const long long* live = nullptr, int W = 0) {
    if (W) {
        if (live) pos += int(*live);
        if ((pos + 1) % B) return;
        block = pos / B;
        slot = min(block, W - 1);
    }
    const int h = blockIdx.x;
    for (int t = threadIdx.x / 32; t < valid; t += blockDim.x / 32) {
        const int64_t src = ((int64_t(slot) * B + t) * H + h) * D;
        const int64_t dst = (int64_t(h) * M + block) * B + t;
        quantize_token_int8_from_q8_warp<true>(keys + src, ks + src / 32, values + src, vs + src / 32,
                                              k + dst * D, v + dst * D, sk + dst, sv + dst, D, threadIdx.x % 32);
    }
}

template <int D_CONST>
__device__ __forceinline__ void quantize_vec_wht4_from_q8_warp(
    const int8_t* __restrict__ src_c, const half* __restrict__ src_s,
    const float* __restrict__ signs,
    uint8_t* __restrict__ dst_packed, float* __restrict__ out_scale, int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 p = load_q8_pair_f32(src_c, src_s, d0);
        float2 s = load_pair_f32<float>(signs + d0);
        v[2 * c]     = p.x * s.x;
        v[2 * c + 1] = p.y * s.y;
    }
    warp_wht_inplace<D_CONST>(v, lane);
    float lm = 0.0f;
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(v[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmaxf(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0) *out_scale = scale;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int q0 = static_cast<int>(fminf(fmaxf(rintf(v[2 * c] / scale), -7.0f), 7.0f));
        int q1 = static_cast<int>(fminf(fmaxf(rintf(v[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + lane] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

__device__ __forceinline__ void dequantize_token_int8_to_q8_warp(
    const int8_t* __restrict__ sk_src, const int8_t* __restrict__ sv_src,
    float ks, float vs,
    int8_t* __restrict__ dk_c, half* __restrict__ dk_s,
    int8_t* __restrict__ dv_c, half* __restrict__ dv_s,
    int32_t D, int lane
) {
    const int32_t n_groups = D >> 5;
    for (int32_t g = 0; g < n_groups; ++g) {
        const int32_t d = (g << 5) + lane;
        const float fk = static_cast<float>(sk_src[d]) * ks;
        const float fv = static_cast<float>(sv_src[d]) * vs;
        const float dk = warp_max_all_f32(fabsf(fk)) / 127.0f;
        const float dv = warp_max_all_f32(fabsf(fv)) / 127.0f;
        const float idk = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
        const float idv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;
        dk_c[d] = static_cast<int8_t>(fminf(fmaxf(rintf(fk * idk), -127.0f), 127.0f));
        dv_c[d] = static_cast<int8_t>(fminf(fmaxf(rintf(fv * idv), -127.0f), 127.0f));
        if (lane == 0) {
            dk_s[g] = __float2half(dk);
            dv_s[g] = __float2half(dv);
        }
    }
}

template <int D_CONST>
__device__ __forceinline__ void dequantize_vec_wht4_to_q8_warp(
    const uint8_t* __restrict__ src_packed, float scale, const float* __restrict__ signs,
    int8_t* __restrict__ dst_c, half* __restrict__ dst_s, int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        uint8_t b = src_packed[c * 32 + lane];
        v[2 * c]     = static_cast<float>(static_cast<int>(b & 0xFu) - 8) * scale;
        v[2 * c + 1] = static_cast<float>(static_cast<int>((b >> 4) & 0xFu) - 8) * scale;
    }
    warp_wht_inplace<D_CONST>(v, lane);
#pragma unroll
    for (int c = 0; c < C; ++c) {
        const int32_t d0 = c * 64 + 2 * lane;
        const float2 s = load_pair_f32<float>(signs + d0);
        const float x0 = v[2 * c] * s.x;
        const float x1 = v[2 * c + 1] * s.y;
        float m = fmaxf(fabsf(x0), fabsf(x1));
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float o = b_shfl_xor_32(m, off);
            if (isnan(o) || o > m) m = o;
        }
        const float d  = m / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst_c[d0]     = static_cast<int8_t>(fminf(fmaxf(rintf(x0 * id), -127.0f), 127.0f));
        dst_c[d0 + 1] = static_cast<int8_t>(fminf(fmaxf(rintf(x1 * id), -127.0f), 127.0f));
        if ((lane & 15) == 0) {
            dst_s[2 * c + (lane >> 4)] = __float2half(d);
        }
    }
}

template <int D_CONST>
__device__ __forceinline__ void seal_sphere_block_from_q8_warp(
    const int8_t* __restrict__ k_blk_c, const half* __restrict__ k_blk_s,
    int64_t tok_stride, int64_t sc_tok_stride,
    const float* __restrict__ signs, int32_t B, int32_t rope_dim,
    uint8_t* __restrict__ dst_packed, float* __restrict__ dst_scale, half* __restrict__ dst_radii,
    int lane
) {
    constexpr int C = D_CONST / 64;
    float mu[2 * C];
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) mu[i] = 0.0f;

    for (int32_t t = 0; t < B; ++t) {
        const int8_t* row_c = k_blk_c + static_cast<int64_t>(t) * tok_stride;
        const half*   row_s = k_blk_s + static_cast<int64_t>(t) * sc_tok_stride;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            int d0 = c * 64 + 2 * lane;
            float2 p = load_q8_pair_f32(row_c, row_s, d0);
            mu[2 * c]     += p.x;
            mu[2 * c + 1] += p.y;
        }
    }
    const float inv_B = 1.0f / static_cast<float>(B);
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) mu[i] *= inv_B;

    float max_sq_rope = 0.0f, max_sq_nope = 0.0f;
    if (B > 1) {
        for (int32_t t = 0; t < B; ++t) {
            const int8_t* row_c = k_blk_c + static_cast<int64_t>(t) * tok_stride;
            const half*   row_s = k_blk_s + static_cast<int64_t>(t) * sc_tok_stride;
            float sr = 0.0f, sn = 0.0f;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 p = load_q8_pair_f32(row_c, row_s, d0);
                float df0 = p.x - mu[2 * c];
                float df1 = p.y - mu[2 * c + 1];
                if (d0 < rope_dim) sr = fmaf(df0, df0, sr);
                else sn = fmaf(df0, df0, sn);
                if (d0 + 1 < rope_dim) sr = fmaf(df1, df1, sr);
                else sn = fmaf(df1, df1, sn);
            }
            sr = warp_sum_f32(sr);
            sn = warp_sum_f32(sn);
            if (lane == 0) {
                if (isnan(sr) || sr > max_sq_rope) max_sq_rope = sr;
                if (isnan(sn) || sn > max_sq_nope) max_sq_nope = sn;
            }
        }
    }
    if (lane == 0) {
        dst_radii[0] = __float2half(fminf(fmaxf(sqrtf(max_sq_rope), 0.0f), 65504.0f));
        dst_radii[1] = __float2half(fminf(fmaxf(sqrtf(max_sq_nope), 0.0f), 65504.0f));
    }

#pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 s = load_pair_f32<float>(signs + d0);
        mu[2 * c]     *= s.x;
        mu[2 * c + 1] *= s.y;
    }
    warp_wht_inplace<D_CONST>(mu, lane);
    float lm = 0.0f;
#pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(mu[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmaxf(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0) *dst_scale = scale;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int q0 = static_cast<int>(fminf(fmaxf(rintf(mu[2 * c] / scale), -7.0f), 7.0f));
        int q1 = static_cast<int>(fminf(fmaxf(rintf(mu[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + lane] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

template <typename IN_T, bool Decode = false, bool Tree = false>
__global__ void copy_to_q8_rows_kernel(
    const IN_T* __restrict__ k_in, const IN_T* __restrict__ v_in,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int64_t in_row0, int64_t dst_row0, int32_t count, int32_t row_elems,
    const long long* live = nullptr, int B = 0, int W = 0,
    half* preview_k = nullptr, half* preview_v = nullptr
) {
    if constexpr (Tree) {
        dst_row0 = *live;  // private physical rows, one per node, never a hot slot
    } else if constexpr (Decode) {
        const int pos = int(dst_row0) + (live ? int(*live) : 0);
        dst_row0 = min(pos / B, W - 1) * B + pos % B;
    }
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int64_t row_groups = static_cast<int64_t>(row_elems >> 5);
    const int64_t total_groups = static_cast<int64_t>(count) * row_groups;
    const int64_t g = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
    if (g >= total_groups) return;

    const int64_t src_g = in_row0 * row_groups + g;
    const int64_t dst_g = dst_row0 * row_groups + g;
    const int64_t src_i = (src_g << 5) + lane;
    const int64_t dst_i = (dst_g << 5) + lane;

    const float fk = to_f32(k_in[src_i]);
    const float fv = to_f32(v_in[src_i]);
    const float dk = warp_max_all_f32(fabsf(fk)) / 127.0f;
    const float dv = warp_max_all_f32(fabsf(fv)) / 127.0f;
    const float idk = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
    const float idv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;
    const int8_t k = static_cast<int8_t>(fminf(fmaxf(rintf(fk * idk), -127.0f), 127.0f));
    const int8_t v = static_cast<int8_t>(fminf(fmaxf(rintf(fv * idv), -127.0f), 127.0f));
    if constexpr (Tree) {
        // Match a linear Q8 write and read, including rounding both scales
        // to half. Siblings at the same logical depth must not alias.
        preview_k[dst_i] = __float2half(float(k) * __half2float(__float2half(dk)));
        preview_v[dst_i] = __float2half(float(v) * __half2float(__float2half(dv)));
    } else {
        hot_k_q8[dst_i] = k;
        hot_v_q8[dst_i] = v;
        if (lane == 0) {
            hot_k_scale[dst_g] = __float2half(dk);
            hot_v_scale[dst_g] = __float2half(dv);
        }
    }
}

__global__ void dequant_q8_to_f16_rows_kernel(
    const int8_t* __restrict__ hot_k_q8, const int8_t* __restrict__ hot_v_q8,
    const half* __restrict__ hot_k_scale, const half* __restrict__ hot_v_scale,
    half* __restrict__ dst_k, half* __restrict__ dst_v,
    int64_t src_row0, int64_t dst_row0, int32_t count, int32_t row_elems
) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t src_i = src_row0 * row_elems + idx;
    const int64_t dst_i = dst_row0 * row_elems + idx;
    const int64_t src_g = src_i >> 5;
    dst_k[dst_i] = __float2half(static_cast<float>(hot_k_q8[src_i]) * __half2float(hot_k_scale[src_g]));
    dst_v[dst_i] = __float2half(static_cast<float>(hot_v_q8[src_i]) * __half2float(hot_v_scale[src_g]));
}

__global__ void zero_q8_rows_kernel(
    int8_t* hot_k_q8, int8_t* hot_v_q8, half* hot_k_scale, half* hot_v_scale,
    int64_t dst_row0, int32_t count, int32_t row_elems
) {
    const int64_t total = static_cast<int64_t>(count) * row_elems;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t dst_i = dst_row0 * row_elems + idx;
    hot_k_q8[dst_i] = 0;
    hot_v_q8[dst_i] = 0;
    if ((idx & 31) == 0) {
        const int64_t dst_g = dst_i >> 5;
        hot_k_scale[dst_g] = __float2half(0.0f);
        hot_v_scale[dst_g] = __float2half(0.0f);
    }
}

__global__ void recompute_tail_extrema_q8_kernel(
    const int8_t* __restrict__ hot_k_q8, const half* __restrict__ hot_k_scale,
    float* __restrict__ tail_k_min, float* __restrict__ tail_k_max,
    int32_t H_kv, int32_t B, int32_t D, int32_t slot, int32_t valid_toks
) {
    const int64_t total = static_cast<int64_t>(H_kv) * D;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if (valid_toks <= 0) {
        tail_k_min[idx] = 0.0f;
        tail_k_max[idx] = 0.0f;
        return;
    }
    const int32_t h = static_cast<int32_t>(idx / D);
    const int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);
    const int32_t nb_head = D >> 5;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D + d;
    const int64_t sc_base = static_cast<int64_t>(slot) * B * sc_tok_stride + static_cast<int64_t>(h) * nb_head + (d >> 5);
    float mn = static_cast<float>(hot_k_q8[base]) * __half2float(hot_k_scale[sc_base]);
    float mx = mn;
    for (int32_t t = 1; t < valid_toks; ++t) {
        float f = static_cast<float>(hot_k_q8[base + static_cast<int64_t>(t) * tok_stride]) *
                  __half2float(hot_k_scale[sc_base + static_cast<int64_t>(t) * sc_tok_stride]);
        mn = fminf(mn, f);
        mx = fmaxf(mx, f);
    }
    tail_k_min[idx] = mn;
    tail_k_max[idx] = mx;
}

__global__ void append_decode_token_q8_kernel(
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    float* __restrict__ tail_k_min, float* __restrict__ tail_k_max,
    int32_t* __restrict__ gpu_to_cpu, int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    const float* __restrict__ k_new, const float* __restrict__ v_new,
    const long long* __restrict__ d_pos_ptr,
    int32_t* __restrict__ d_seq_len, const int64_t* __restrict__ d_step_ptr,
    long long* __restrict__ d_eff_pos,
    int32_t static_pos, int64_t static_step,
    int32_t H_kv, int32_t W, int32_t M, int32_t B, int32_t D, int32_t max_seq_len
) {
    int32_t pos = static_pos;
    if (d_pos_ptr != nullptr) pos = static_cast<int32_t>(*d_pos_ptr);
    else if (static_pos < 0 && d_seq_len != nullptr) pos = *d_seq_len;
    if (pos < 0 || pos >= max_seq_len) return;
    int64_t step = (d_step_ptr != nullptr) ? (*d_step_ptr) : static_step;

    const int32_t blk = pos / B;
    const int32_t off = pos - blk * B;
    const int32_t dst_slot = (blk < W) ? blk : (W - 1);
    const int32_t dst_row  = dst_slot * B + off;
    const int64_t total    = static_cast<int64_t>(H_kv) * D;
    const int32_t n_groups = static_cast<int32_t>(total >> 5);
    const int64_t row_off  = static_cast<int64_t>(dst_row) * total;
    const int64_t sc_off   = static_cast<int64_t>(dst_row) * n_groups;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    for (int32_t g = warp_id; g < n_groups; g += n_warps) {
        const int64_t idx = (static_cast<int64_t>(g) << 5) + lane;
        const float fk = k_new[idx];
        const float fv = v_new[idx];
        const float dk = warp_max_all_f32(fabsf(fk)) / 127.0f;
        const float dv = warp_max_all_f32(fabsf(fv)) / 127.0f;
        const half  sk = __float2half(dk);
        const half  sv = __float2half(dv);
        const float idk = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
        const float idv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;
        const int8_t ck = static_cast<int8_t>(fminf(fmaxf(rintf(fk * idk), -127.0f), 127.0f));
        const int8_t cv = static_cast<int8_t>(fminf(fmaxf(rintf(fv * idv), -127.0f), 127.0f));
        hot_k_q8[row_off + idx] = ck;
        hot_v_q8[row_off + idx] = cv;
        if (lane == 0) {
            hot_k_scale[sc_off + g] = sk;
            hot_v_scale[sc_off + g] = sv;
        }
        if (tail_k_min != nullptr) {
            const float f = static_cast<float>(ck) * __half2float(sk);
            if (off == 0) {
                tail_k_min[idx] = f;
                tail_k_max[idx] = f;
            } else {
                tail_k_min[idx] = fminf(tail_k_min[idx], f);
                tail_k_max[idx] = fmaxf(tail_k_max[idx], f);
            }
        }
    }
    if (off == 0) {
        for (int32_t h = threadIdx.x; h < H_kv; h += blockDim.x) {
            rebind_slot(gpu_to_cpu + static_cast<int64_t>(h) * W,
                        cpu_to_gpu + static_cast<int64_t>(h) * M, W, M, dst_slot, blk);
            last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (d_seq_len) *d_seq_len = pos + 1;
        if (d_eff_pos) *d_eff_pos = static_cast<long long>(dst_row);
    }
}

__global__ void uva_gather_int8_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    const int32_t* __restrict__ src_blks, const int32_t* __restrict__ dst_slots,
    const uint8_t* __restrict__ valid,
    int32_t H_kv, int32_t C, int32_t M, int32_t W, int32_t B, int32_t D
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !valid[task]) return;
    const int32_t h = task / C;
    const int32_t sb = src_blks[task], ds = dst_slots[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    const int64_t src_idx = static_cast<int64_t>(h) * M + sb;
    const int8_t* sk_src = cpu_k + src_idx * blk_elems;
    const int8_t* sv_src = cpu_v + src_idx * blk_elems;
    const float*  ks_ptr = cpu_sk + src_idx * B;
    const float*  vs_ptr = cpu_sv + src_idx * B;

    const int32_t nb_head = D >> 5;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D;
    const int64_t sc_dst_base = static_cast<int64_t>(ds) * B * sc_tok_stride + static_cast<int64_t>(h) * nb_head;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_token_int8_to_q8_warp(
            sk_src + static_cast<int64_t>(tok) * D, sv_src + static_cast<int64_t>(tok) * D,
            ks_ptr[tok], vs_ptr[tok],
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, D, lane);
    }
}

template <int D_CONST>
__global__ void uva_gather_wht4_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    const int32_t* __restrict__ src_blks, const int32_t* __restrict__ dst_slots,
    const uint8_t* __restrict__ valid,
    int32_t H_kv, int32_t C, int32_t M, int32_t W, int32_t B
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !valid[task]) return;
    const int32_t h = task / C;
    const int32_t sb = src_blks[task], ds = dst_slots[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    constexpr int32_t D_HALF  = D_CONST / 2;
    constexpr int32_t NB_HEAD = D_CONST / 32;
    const int64_t blk_bytes = static_cast<int64_t>(B) * D_HALF;
    const int64_t src_idx = static_cast<int64_t>(h) * M + sb;
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(cpu_k) + src_idx * blk_bytes;
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(cpu_v) + src_idx * blk_bytes;
    const float*   ks_ptr = cpu_sk + src_idx * B;
    const float*   vs_ptr = cpu_sv + src_idx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * NB_HEAD;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    const int64_t sc_dst_base = static_cast<int64_t>(ds) * B * sc_tok_stride + static_cast<int64_t>(h) * NB_HEAD;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sk_src + static_cast<int64_t>(tok) * D_HALF, ks_ptr[tok], signs,
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sv_src + static_cast<int64_t>(tok) * D_HALF, vs_ptr[tok], signs,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
    }
}

__global__ void staged_gather_int8_q8_kernel(
    const int8_t* __restrict__ st_k, const int8_t* __restrict__ st_v,
    const float* __restrict__ st_sk, const float* __restrict__ st_sv,
    const int32_t* __restrict__ th, const int32_t* __restrict__ ts,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int32_t n_valid, int32_t H_kv, int32_t W, int32_t B, int32_t D
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;
    const int32_t h = th[task], ds = ts[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    const int8_t* sk_src = st_k + static_cast<int64_t>(task) * blk_elems;
    const int8_t* sv_src = st_v + static_cast<int64_t>(task) * blk_elems;
    const float*  ks_ptr = st_sk + static_cast<int64_t>(task) * B;
    const float*  vs_ptr = st_sv + static_cast<int64_t>(task) * B;

    const int32_t nb_head = D >> 5;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D;
    const int64_t sc_dst_base = static_cast<int64_t>(ds) * B * sc_tok_stride + static_cast<int64_t>(h) * nb_head;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_token_int8_to_q8_warp(
            sk_src + static_cast<int64_t>(tok) * D, sv_src + static_cast<int64_t>(tok) * D,
            ks_ptr[tok], vs_ptr[tok],
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, D, lane);
    }
}

template <int D_CONST>
__global__ void staged_gather_wht4_q8_kernel(
    const int8_t* __restrict__ st_k, const int8_t* __restrict__ st_v,
    const float* __restrict__ st_sk, const float* __restrict__ st_sv,
    const float* __restrict__ signs,
    const int32_t* __restrict__ th, const int32_t* __restrict__ ts,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int32_t n_valid, int32_t H_kv, int32_t W, int32_t B
) {
    const int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;
    const int32_t h = th[task], ds = ts[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    constexpr int32_t D_HALF  = D_CONST / 2;
    constexpr int32_t NB_HEAD = D_CONST / 32;
    const int64_t blk_bytes = static_cast<int64_t>(B) * D_HALF;
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(st_k) + static_cast<int64_t>(task) * blk_bytes;
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(st_v) + static_cast<int64_t>(task) * blk_bytes;
    const float*   ks_ptr = st_sk + static_cast<int64_t>(task) * B;
    const float*   vs_ptr = st_sv + static_cast<int64_t>(task) * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * NB_HEAD;
    const int64_t dst_base = static_cast<int64_t>(ds) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    const int64_t sc_dst_base = static_cast<int64_t>(ds) * B * sc_tok_stride + static_cast<int64_t>(h) * NB_HEAD;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sk_src + static_cast<int64_t>(tok) * D_HALF, ks_ptr[tok], signs,
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sv_src + static_cast<int64_t>(tok) * D_HALF, vs_ptr[tok], signs,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
    }
}

template <int D_CONST, bool SPHERE, bool WHT4>
__global__ void flush_rotate_seal_q8_kernel(
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int8_t* __restrict__ cpu_k, int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_sk, float* __restrict__ cpu_sv,
    int32_t* __restrict__ gpu_to_cpu, int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    const float* __restrict__ tail_k_min, const float* __restrict__ tail_k_max,
    int8_t* __restrict__ idx_k_min, int8_t* __restrict__ idx_k_max,
    float* __restrict__ idx_smin, float* __restrict__ idx_smax,
    const float* __restrict__ wht_signs,
    uint8_t* __restrict__ sphere_packed, float* __restrict__ sphere_scale, half* __restrict__ sphere_radii,
    int32_t H_kv, int32_t W, int32_t M, int32_t B, int32_t D_runtime, int32_t rope_dim,
    int32_t max_seq_len, int32_t local_blocks, int32_t lstart,
    int32_t cpu_M, int32_t cpu_dst_blk,
    int32_t static_pos, int64_t step,
    const long long* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    int32_t pos = static_pos;
    if (d_pos_ptr != nullptr) pos = static_cast<int32_t>(*d_pos_ptr);
    else if (d_seq_len_ptr != nullptr) pos = *d_seq_len_ptr;
    if (pos <= 0 || pos >= max_seq_len) return;
    const int32_t new_blk = pos / B;
    if (pos != new_blk * B) return;
    if (d_step_ptr != nullptr) step = *d_step_ptr;

    const int32_t prev_blk  = new_blk - 1;
    const int32_t prev_slot = (new_blk < W) ? prev_blk : (W - 1);
    const int32_t new_slot  = (new_blk < W) ? new_blk  : (W - 1);
    const int32_t ring_slot = (new_blk < W) ? -1 : canonical_ring_slot(prev_blk, lstart, local_blocks);
    const int32_t host_blk  = (cpu_dst_blk >= 0) ? cpu_dst_blk : prev_blk;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int32_t D   = (D_CONST > 0) ? D_CONST : D_runtime;
    const int32_t nb_head     = D >> 5;
    const int64_t tok_stride  = static_cast<int64_t>(H_kv) * D;
    const int64_t slot_stride = static_cast<int64_t>(B) * tok_stride;
    const int64_t head_off    = static_cast<int64_t>(h) * D;
    const int64_t blk_elems   = static_cast<int64_t>(B) * D;
    const int64_t sc_tok_stride  = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t sc_slot_stride = static_cast<int64_t>(B) * sc_tok_stride;
    const int64_t sc_head_off    = static_cast<int64_t>(h) * nb_head;
    const int64_t blk_scales     = static_cast<int64_t>(B) * nb_head;

    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M && host_blk >= 0 && host_blk < cpu_M) {
        const int64_t dst_blk_idx = static_cast<int64_t>(h) * cpu_M + host_blk;
        const int64_t src_base    = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
        const int64_t sc_src_base = static_cast<int64_t>(prev_slot) * sc_slot_stride + sc_head_off;
        float* sk_ptr = cpu_sk + dst_blk_idx * B;
        float* sv_ptr = cpu_sv + dst_blk_idx * B;
        if constexpr (WHT4) {
            constexpr int32_t DH = D_CONST / 2;
            uint8_t* dk = reinterpret_cast<uint8_t*>(cpu_k) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            uint8_t* dv = reinterpret_cast<uint8_t*>(cpu_v) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
            for (int32_t t = warp_id; t < B; t += 8) {
                quantize_vec_wht4_from_q8_warp<D_CONST>(
                    hot_k_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_k_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    wht_signs, dk + static_cast<int64_t>(t) * DH, sk_ptr + t, lane);
                quantize_vec_wht4_from_q8_warp<D_CONST>(
                    hot_v_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_v_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    wht_signs, dv + static_cast<int64_t>(t) * DH, sv_ptr + t, lane);
            }
        } else {
            int8_t* dk = cpu_k + dst_blk_idx * blk_elems;
            int8_t* dv = cpu_v + dst_blk_idx * blk_elems;
            for (int32_t t = warp_id; t < B; t += 8) {
                quantize_token_int8_from_q8_warp(
                    hot_k_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_k_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    hot_v_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                    hot_v_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                    dk + static_cast<int64_t>(t) * D, dv + static_cast<int64_t>(t) * D,
                    sk_ptr + t, sv_ptr + t, D, lane);
            }
        }
    }

    if (ring_slot >= 0 && ring_slot < W && ring_slot != prev_slot) {
        const int64_t src_base    = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
        const int64_t dst_base    = static_cast<int64_t>(ring_slot) * slot_stride + head_off;
        const int64_t sc_src_base = static_cast<int64_t>(prev_slot) * sc_slot_stride + sc_head_off;
        const int64_t sc_dst_base = static_cast<int64_t>(ring_slot) * sc_slot_stride + sc_head_off;
        for (int64_t idx = tid; idx < blk_elems; idx += 256) {
            int64_t t = idx / D, d = idx - t * D;
            int64_t off = t * tok_stride + d;
            hot_k_q8[dst_base + off] = hot_k_q8[src_base + off];
            hot_v_q8[dst_base + off] = hot_v_q8[src_base + off];
        }
        for (int64_t idx = tid; idx < blk_scales; idx += 256) {
            int64_t t = idx / nb_head, g = idx - t * nb_head;
            int64_t off = t * sc_tok_stride + g;
            hot_k_scale[sc_dst_base + off] = hot_k_scale[sc_src_base + off];
            hot_v_scale[sc_dst_base + off] = hot_v_scale[sc_src_base + off];
        }
    }

    if constexpr (SPHERE) {
        if (sphere_packed != nullptr && warp_id == 0 && prev_slot >= 0 && prev_blk >= 0 && prev_blk < M) {
            const int64_t src_base    = static_cast<int64_t>(prev_slot) * slot_stride + head_off;
            const int64_t sc_src_base = static_cast<int64_t>(prev_slot) * sc_slot_stride + sc_head_off;
            const int64_t bidx = static_cast<int64_t>(h) * M + prev_blk;
            seal_sphere_block_from_q8_warp<D_CONST>(
                hot_k_q8 + src_base, hot_k_scale + sc_src_base, tok_stride, sc_tok_stride,
                wht_signs, B, rope_dim,
                sphere_packed + bidx * (D_CONST / 2), sphere_scale + bidx, sphere_radii + bidx * 2, lane);
        }
    } else {
        if (prev_blk >= 0 && prev_blk < M && tail_k_min != nullptr && idx_k_min != nullptr) {
            const int64_t bidx = static_cast<int64_t>(h) * M + prev_blk;
            seal_quest_int8_head(
                tail_k_min + static_cast<int64_t>(h) * D, tail_k_max + static_cast<int64_t>(h) * D,
                idx_k_min + bidx * D, idx_k_max + bidx * D,
                idx_smin + bidx, idx_smax + bidx, D, warp_id, lane);
        }
    }

    __syncthreads();

    if (new_slot >= 0 && new_slot < W) {
        const int64_t dst_base    = static_cast<int64_t>(new_slot) * slot_stride + head_off;
        const int64_t sc_dst_base = static_cast<int64_t>(new_slot) * sc_slot_stride + sc_head_off;
        for (int64_t idx = tid; idx < blk_elems; idx += 256) {
            int64_t t = idx / D, d = idx - t * D;
            int64_t off = t * tok_stride + d;
            hot_k_q8[dst_base + off] = 0;
            hot_v_q8[dst_base + off] = 0;
        }
        const half zh = __float2half(0.0f);
        for (int64_t idx = tid; idx < blk_scales; idx += 256) {
            int64_t t = idx / nb_head, g = idx - t * nb_head;
            int64_t off = t * sc_tok_stride + g;
            hot_k_scale[sc_dst_base + off] = zh;
            hot_v_scale[sc_dst_base + off] = zh;
        }
    }

    if (tid == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

template <int D_CONST, bool SPHERE, bool WHT4>
__global__ void seal_hot_slot_block_q8_kernel(
    const int8_t* __restrict__ hot_k_q8, const int8_t* __restrict__ hot_v_q8,
    const half* __restrict__ hot_k_scale, const half* __restrict__ hot_v_scale,
    int8_t* __restrict__ cpu_k, int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_sk, float* __restrict__ cpu_sv,
    int8_t* __restrict__ idx_k_min, int8_t* __restrict__ idx_k_max,
    float* __restrict__ idx_smin, float* __restrict__ idx_smax,
    const float* __restrict__ wht_signs,
    uint8_t* __restrict__ sphere_packed, float* __restrict__ sphere_scale, half* __restrict__ sphere_radii,
    int32_t H_kv, int32_t M, int32_t cpu_M, int32_t B, int32_t D_runtime, int32_t rope_dim,
    int32_t src_slot, int32_t blk, int32_t host_blk
) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int32_t D   = (D_CONST > 0) ? D_CONST : D_runtime;
    const int32_t nb_head = D >> 5;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t src_base = static_cast<int64_t>(src_slot) * B * tok_stride + static_cast<int64_t>(h) * D;
    const int64_t sc_src_base = static_cast<int64_t>(src_slot) * B * sc_tok_stride + static_cast<int64_t>(h) * nb_head;
    const int64_t dst_blk_idx = static_cast<int64_t>(h) * cpu_M + host_blk;

    float* sk_ptr = cpu_sk + dst_blk_idx * B;
    float* sv_ptr = cpu_sv + dst_blk_idx * B;
    if constexpr (WHT4) {
        constexpr int32_t DH = D_CONST / 2;
        uint8_t* dk = reinterpret_cast<uint8_t*>(cpu_k) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
        uint8_t* dv = reinterpret_cast<uint8_t*>(cpu_v) + dst_blk_idx * (static_cast<int64_t>(B) * DH);
        for (int32_t t = warp_id; t < B; t += 8) {
            quantize_vec_wht4_from_q8_warp<D_CONST>(
                hot_k_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                hot_k_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                wht_signs, dk + static_cast<int64_t>(t) * DH, sk_ptr + t, lane);
            quantize_vec_wht4_from_q8_warp<D_CONST>(
                hot_v_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                hot_v_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                wht_signs, dv + static_cast<int64_t>(t) * DH, sv_ptr + t, lane);
        }
    } else {
        int8_t* dk = cpu_k + dst_blk_idx * (static_cast<int64_t>(B) * D);
        int8_t* dv = cpu_v + dst_blk_idx * (static_cast<int64_t>(B) * D);
        for (int32_t t = warp_id; t < B; t += 8) {
            quantize_token_int8_from_q8_warp(
                hot_k_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                hot_k_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                hot_v_q8 + src_base + static_cast<int64_t>(t) * tok_stride,
                hot_v_scale + sc_src_base + static_cast<int64_t>(t) * sc_tok_stride,
                dk + static_cast<int64_t>(t) * D, dv + static_cast<int64_t>(t) * D,
                sk_ptr + t, sv_ptr + t, D, lane);
        }
    }

    const int64_t idx_blk = static_cast<int64_t>(h) * M + blk;
    if constexpr (SPHERE) {
        if (sphere_packed != nullptr && warp_id == 0) {
            seal_sphere_block_from_q8_warp<D_CONST>(
                hot_k_q8 + src_base, hot_k_scale + sc_src_base, tok_stride, sc_tok_stride,
                wht_signs, B, rope_dim,
                sphere_packed + idx_blk * (D_CONST / 2), sphere_scale + idx_blk, sphere_radii + idx_blk * 2, lane);
        }
    } else if (idx_k_min != nullptr) {
        extern __shared__ float smem_mm[];
        float* s_min = smem_mm;
        float* s_max = smem_mm + D;
        for (int32_t d = tid; d < D; d += 256) {
            const int32_t g = d >> 5;
            float mn = static_cast<float>(hot_k_q8[src_base + d]) * __half2float(hot_k_scale[sc_src_base + g]);
            float mx = mn;
            for (int32_t t = 1; t < B; ++t) {
                float f = static_cast<float>(hot_k_q8[src_base + static_cast<int64_t>(t) * tok_stride + d]) *
                          __half2float(hot_k_scale[sc_src_base + static_cast<int64_t>(t) * sc_tok_stride + g]);
                mn = fminf(mn, f);
                mx = fmaxf(mx, f);
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        __syncthreads();
        seal_quest_int8_head(s_min, s_max, idx_k_min + idx_blk * D, idx_k_max + idx_blk * D,
                             idx_smin + idx_blk, idx_smax + idx_blk, D, warp_id, lane);
    }
}

template<bool Decode = false, bool Tree = false>
__global__ void materialize_range_int8_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const int8_t* __restrict__ hot_k_q8, const int8_t* __restrict__ hot_v_q8,
    const half* __restrict__ hot_k_scale, const half* __restrict__ hot_v_scale,
    half* __restrict__ dst_k, half* __restrict__ dst_v,
    int32_t H_kv, int32_t M, int32_t B, int32_t D,
    int32_t row0, int32_t count, int32_t flushed_rows, int32_t tail_slot,
    const int32_t* selected = nullptr, int32_t limit = 0,
    const long long* live = nullptr, int slots = 0, QsaMirror mirror = {},
    const int* steps = nullptr, const int* owner = nullptr
) {
    if constexpr (Decode) {
        if (live) limit += int(*live);
        count = selected ? 2048 + limit % 4 : limit;
        flushed_rows = limit / B * B;
        tail_slot = min(limit / B, slots - 1);
    }
    if constexpr (Tree) {
        count = steps[4 * blockIdx.z + 3];
        selected += 2052 * blockIdx.z;
    }
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (r >= count || h >= H_kv) return;
    const int32_t log_row = selected ? selected[r] : row0 + r;
    if (selected && (log_row < 0 || log_row >= limit)) return;
    // Each historical group has a single writer. Rows at or beyond
    // the live base were already placed by the private tree preview.
    if constexpr (Tree) {
        if (owner[log_row / 4] != int(blockIdx.z)) return;
    }
    const int32_t dst_row = selected ? log_row : r;
    const int64_t dst_off = (static_cast<int64_t>(dst_row) * H_kv + h) * D;

    if (log_row < flushed_rows) {
        // Graph replay sees the current bound, including any intervening rewind.
        const bool cached = Decode && mirror.sealed && log_row < *mirror.sealed;
        const int pitch = cached ? mirror.capacity : M * B;
        const int64_t row = static_cast<int64_t>(h) * pitch + log_row;
        const auto* k = (cached ? mirror.k : cpu_k) + row * D;
        const auto* v = (cached ? mirror.v : cpu_v) + row * D;
        const float ks = (cached ? mirror.sk : cpu_sk)[row];
        const float vs = (cached ? mirror.sv : cpu_sv)[row];
        // A warp owns a whole 256-element head. Its eight-code loads
        // never cross a 32-code Q8 scale boundary or a sealed row.
        if constexpr (Decode) {
            if (blockDim.x == 32) {
                const int lane = threadIdx.x;
                reinterpret_cast<uint4*>(dst_k + dst_off)[lane] =
                    qsa_expand(reinterpret_cast<const int2*>(k)[lane], ks);
                reinterpret_cast<uint4*>(dst_v + dst_off)[lane] =
                    qsa_expand(reinterpret_cast<const int2*>(v)[lane], vs);
                return;
            }
        }
        for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
            dst_k[dst_off + d] = __float2half(static_cast<float>(k[d]) * ks);
            dst_v[dst_off + d] = __float2half(static_cast<float>(v[d]) * vs);
        }
    } else {
        const int32_t off = log_row - flushed_rows;
        const int32_t nb_head = D >> 5;
        const int64_t hot_row = static_cast<int64_t>(tail_slot) * B + off;
        const int64_t src_off = (hot_row * H_kv + h) * D;
        const int64_t sc_off  = (hot_row * H_kv + h) * nb_head;
        if constexpr (Decode) {
            if (blockDim.x == 32) {
                const int lane = threadIdx.x;
                const int64_t scale = sc_off + lane / 4;
                reinterpret_cast<uint4*>(dst_k + dst_off)[lane] =
                    qsa_expand(reinterpret_cast<const int2*>(hot_k_q8 + src_off)[lane], __half2float(hot_k_scale[scale]));
                reinterpret_cast<uint4*>(dst_v + dst_off)[lane] =
                    qsa_expand(reinterpret_cast<const int2*>(hot_v_q8 + src_off)[lane], __half2float(hot_v_scale[scale]));
                return;
            }
        }
        for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
            dst_k[dst_off + d] = __float2half(static_cast<float>(hot_k_q8[src_off + d]) * __half2float(hot_k_scale[sc_off + (d >> 5)]));
            dst_v[dst_off + d] = __float2half(static_cast<float>(hot_v_q8[src_off + d]) * __half2float(hot_v_scale[sc_off + (d >> 5)]));
        }
    }
}

template <int D_CONST>
__global__ void materialize_range_wht4_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs,
    const int8_t* __restrict__ hot_k_q8, const int8_t* __restrict__ hot_v_q8,
    const half* __restrict__ hot_k_scale, const half* __restrict__ hot_v_scale,
    half* __restrict__ dst_k, half* __restrict__ dst_v,
    int32_t H_kv, int32_t M, int32_t B,
    int32_t row0, int32_t count, int32_t flushed_rows, int32_t tail_slot
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int32_t item = static_cast<int32_t>(blockIdx.x) * 8 + warp_id;
    const int32_t total_items = count * H_kv;
    if (item >= total_items) return;
    const int32_t r = item / H_kv;
    const int32_t h = item - r * H_kv;
    const int32_t log_row = row0 + r;
    const int64_t dst_off = static_cast<int64_t>(item) * D_CONST;

    if (log_row < flushed_rows) {
        constexpr int32_t DH = D_CONST / 2;
        const int32_t blk = log_row / B;
        const int32_t off = log_row - blk * B;
        const int64_t bidx = static_cast<int64_t>(h) * M + blk;
        const int64_t src_base = (bidx * B + off) * DH;
        const uint8_t* sk = reinterpret_cast<const uint8_t*>(cpu_k) + src_base;
        const uint8_t* sv = reinterpret_cast<const uint8_t*>(cpu_v) + src_base;
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk, cpu_sk[bidx * B + off], signs, dst_k + dst_off, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv, cpu_sv[bidx * B + off], signs, dst_v + dst_off, lane);
    } else {
        constexpr int32_t NB_HEAD = D_CONST / 32;
        const int32_t off = log_row - flushed_rows;
        const int64_t hot_row = static_cast<int64_t>(tail_slot) * B + off;
        const int64_t src_off = (hot_row * H_kv + h) * D_CONST;
        const int64_t sc_off  = (hot_row * H_kv + h) * NB_HEAD;
        for (int32_t d = lane; d < D_CONST; d += 32) {
            dst_k[dst_off + d] = __float2half(static_cast<float>(hot_k_q8[src_off + d]) * __half2float(hot_k_scale[sc_off + (d >> 5)]));
            dst_v[dst_off + d] = __float2half(static_cast<float>(hot_v_q8[src_off + d]) * __half2float(hot_v_scale[sc_off + (d >> 5)]));
        }
    }
}

__global__ void reseed_hot_from_host_int8_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const int32_t* __restrict__ gpu_to_cpu, const uint8_t* __restrict__ reseed_dirty,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int32_t H_kv, int32_t M, int32_t W, int32_t B, int32_t D,
    int32_t flushed_blks
) {
    const int32_t slot = static_cast<int32_t>(blockIdx.x);
    const int32_t h    = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;
    const int64_t hw = static_cast<int64_t>(h) * W + slot;
    if (reseed_dirty != nullptr && reseed_dirty[hw] == 0u) return;
    const int32_t blk = gpu_to_cpu[hw];
    if (blk < 0 || blk >= flushed_blks) return;

    const int64_t blk_elems = static_cast<int64_t>(B) * D;
    const int64_t bidx = static_cast<int64_t>(h) * M + blk;
    const int8_t* sk_src = cpu_k + bidx * blk_elems;
    const int8_t* sv_src = cpu_v + bidx * blk_elems;
    const float*  ks_ptr = cpu_sk + bidx * B;
    const float*  vs_ptr = cpu_sv + bidx * B;

    const int32_t nb_head = D >> 5;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * nb_head;
    const int64_t dst_base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D;
    const int64_t sc_dst_base = static_cast<int64_t>(slot) * B * sc_tok_stride + static_cast<int64_t>(h) * nb_head;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_token_int8_to_q8_warp(
            sk_src + static_cast<int64_t>(tok) * D, sv_src + static_cast<int64_t>(tok) * D,
            ks_ptr[tok], vs_ptr[tok],
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, D, lane);
    }
}

template <int D_CONST>
__global__ void reseed_hot_from_host_wht4_q8_kernel(
    const int8_t* __restrict__ cpu_k, const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_sk, const float* __restrict__ cpu_sv,
    const float* __restrict__ signs, const int32_t* __restrict__ gpu_to_cpu,
    const uint8_t* __restrict__ reseed_dirty,
    int8_t* __restrict__ hot_k_q8, int8_t* __restrict__ hot_v_q8,
    half* __restrict__ hot_k_scale, half* __restrict__ hot_v_scale,
    int32_t H_kv, int32_t M, int32_t W, int32_t B, int32_t flushed_blks
) {
    const int32_t slot = static_cast<int32_t>(blockIdx.x);
    const int32_t h    = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;
    const int64_t hw = static_cast<int64_t>(h) * W + slot;
    if (reseed_dirty != nullptr && reseed_dirty[hw] == 0u) return;
    const int32_t blk = gpu_to_cpu[hw];
    if (blk < 0 || blk >= flushed_blks) return;

    constexpr int32_t DH      = D_CONST / 2;
    constexpr int32_t NB_HEAD = D_CONST / 32;
    const int64_t bidx = static_cast<int64_t>(h) * M + blk;
    const uint8_t* sk_src = reinterpret_cast<const uint8_t*>(cpu_k) + bidx * (static_cast<int64_t>(B) * DH);
    const uint8_t* sv_src = reinterpret_cast<const uint8_t*>(cpu_v) + bidx * (static_cast<int64_t>(B) * DH);
    const float*   ks_ptr = cpu_sk + bidx * B;
    const float*   vs_ptr = cpu_sv + bidx * B;

    const int64_t tok_stride = static_cast<int64_t>(H_kv) * D_CONST;
    const int64_t sc_tok_stride = static_cast<int64_t>(H_kv) * NB_HEAD;
    const int64_t dst_base = static_cast<int64_t>(slot) * B * tok_stride + static_cast<int64_t>(h) * D_CONST;
    const int64_t sc_dst_base = static_cast<int64_t>(slot) * B * sc_tok_stride + static_cast<int64_t>(h) * NB_HEAD;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sk_src + static_cast<int64_t>(tok) * DH, ks_ptr[tok], signs,
            hot_k_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_k_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
        dequantize_vec_wht4_to_q8_warp<D_CONST>(
            sv_src + static_cast<int64_t>(tok) * DH, vs_ptr[tok], signs,
            hot_v_q8 + dst_base + static_cast<int64_t>(tok) * tok_stride,
            hot_v_scale + sc_dst_base + static_cast<int64_t>(tok) * sc_tok_stride, lane);
    }
}

// ---- Template dispatchers ----

#define DISPATCH_WHT_DIM(D_VAR, FN, ...)                         \
    switch (D_VAR) {                                             \
        case 64:  FN<64>(__VA_ARGS__);  break;                   \
        case 128: FN<128>(__VA_ARGS__); break;                   \
        case 192: FN<192>(__VA_ARGS__); break;                   \
        case 256: FN<256>(__VA_ARGS__); break;                   \
        case 320: FN<320>(__VA_ARGS__); break;                   \
        case 512: FN<512>(__VA_ARGS__); break;                   \
        default: throw std::invalid_argument("BasinKV: unsupported WHT head_dim"); \
    }

struct FreePromptPage {
    void operator()(unsigned char* p) const noexcept { cudaFreeHost(p); }
};
using PromptPage = std::unique_ptr<unsigned char, FreePromptPage>;
constexpr int kQsaTagWords = 513;

struct LayerState {
    std::vector<PromptPage> prompt_pages[2];
    int prompt_rows = 0;
    int mirrored_rows = 0; // Only immutable, fully sealed blocks.
    int* d_mirrored_rows = nullptr; // Owned by the prefix allocation.
    void publish_mirror(int rows, cudaStream_t stream) {
        if (rows == mirrored_rows) return;
        fill_i32_kernel<<<1, 1, 0, stream>>>(d_mirrored_rows, 1, rows);
        bck(cudaGetLastError(), "publish sealed QSA prefix");
        mirrored_rows = rows;
    }
    LayerState() = default;
    LayerState(LayerState&&) noexcept = default;
    LayerState& operator=(LayerState&&) noexcept = default;
    // Fixed GPU hot slab: either FP16 NHD [W * B, H_kv, D] OR opt-in Q8_0 (codes + FP16 scales)
    half*   hot_k       = nullptr;
    half*   hot_v       = nullptr;
    int8_t* hot_k_q8    = nullptr;
    int8_t* hot_v_q8    = nullptr;
    half*   hot_k_scale = nullptr;
    half*   hot_v_scale = nullptr;

    // Pinned host KV tier + UVA mapped device pointers
    int8_t* host_k_i8     = nullptr;
    int8_t* host_v_i8     = nullptr;
    float*  host_k_scale  = nullptr;
    float*  host_v_scale  = nullptr;
    int8_t* dev_host_k_i8 = nullptr;
    int8_t* dev_host_v_i8 = nullptr;
    float*  dev_host_sk   = nullptr;
    float*  dev_host_sv   = nullptr;

    // GPU Quest INT8 index
    int8_t* idx_k_min  = nullptr;
    int8_t* idx_k_max  = nullptr;
    float*  idx_smin   = nullptr;
    float*  idx_smax   = nullptr;
    float*  tail_k_min = nullptr;
    float*  tail_k_max = nullptr;

    // GPU SphereIndex INT4
    uint8_t* sphere_packed = nullptr;
    float*   sphere_scale  = nullptr;
    half*    sphere_radii  = nullptr;

    // Device scalars for CUDA-graph-safe decode
    int32_t*   d_seq_len = nullptr;
    int32_t*   qsa_tags = nullptr; // Immutable prefix length followed by sorted group starts.
    int64_t*   d_step    = nullptr;
    long long* d_eff_pos = nullptr;

    // Page tables & transfer plan
    int32_t*  gpu_to_cpu         = nullptr; // [H_kv, W]
    int32_t*  cpu_to_gpu         = nullptr; // [H_kv, M]
    int64_t*  last_selected_step = nullptr; // [H_kv, W]
    uint8_t*  reseed_prefix     = nullptr; // per-head mask for sink and sparse slots only
    int32_t*  src_cpu_blocks     = nullptr; // [H_kv, C]
    int32_t*  dst_gpu_slots      = nullptr; // [H_kv, C]
    uint8_t*  admit_valid        = nullptr; // [H_kv, C]
    uint64_t* admitted_counter   = nullptr; // [1]
    float*    q_staging          = nullptr; // [H_q, D]

    cudaEvent_t q_ready_event = nullptr;
    cudaEvent_t ready_event   = nullptr;

    int32_t seq_len            = 0;
    int32_t flushed_blks       = 0;
    int64_t step               = 0;
    bool    lookahead_pending  = false;
    bool    device_state_dirty = false;
    bool    archive_prefix_valid = false; // hot prefix slots contain the archive's decoded bytes
    bool    sparse_reseed_needed = false; // lookahead may replace sparse, but never sink slots
};

// Native snapshot v1: fixed geometry, then one record per layer, then a
// checksum. Only sealed host planes are packed; active device slots and
// summaries are authoritative and must not go through quantization again.
using PackedHeader = std::array<uint64_t, 20>;
using PackedLayer = std::array<uint64_t, 4>; // length, sealed blocks, selection step, reseed flags

PackedHeader packed_header(const BasinKvConfig& c) {
    const auto bits = [](float f) {
        uint32_t v;
        std::memcpy(&v, &f, sizeof v);
        return uint64_t(v);
    };
    return {c.hot_is_q8() ? 0x32564b4e49534142ULL : 0x31564b4e49534142ULL, uint64_t(c.n_layers), uint64_t(c.n_head_q), uint64_t(c.n_head_kv),
            uint64_t(c.head_dim), uint64_t(c.effective_rope_dim()), uint64_t(c.block_size),
            uint64_t(c.sink_blocks), uint64_t(c.sparse_blocks), uint64_t(c.local_blocks), uint64_t(c.max_seq_len),
            uint64_t(c.transfer_cap), uint64_t(c.index_mode), uint64_t(c.host_quant), uint64_t(c.gqa_reduce),
            c.wht_seed, uint64_t(c.summary_first_layer), uint64_t(c.successor_cofetch),
            bits(c.effective_alpha()), bits(c.sphere_beta)};
}

template<class L, class Host, class Device>
bool packed_planes(const BasinKvConfig& c, L& st, Host&& host, Device&& gpu) {
    const size_t h = c.n_head_kv, d = c.head_dim, w = c.resident_blocks();
    const size_t hot = h * d * std::min(st.seq_len, c.resident_tokens()) * sizeof(half);
    const size_t sealed = st.flushed_blks, b = c.block_size;
    const size_t codes = b * c.host_kv_dim();
    if (c.hot_is_q8()) {
        if (!gpu(st.hot_k_q8, hot / 2) || !gpu(st.hot_v_q8, hot / 2) ||
            !gpu(st.hot_k_scale, hot / 32) || !gpu(st.hot_v_scale, hot / 32)) return false;
    } else if (!gpu(st.hot_k, hot) || !gpu(st.hot_v, hot)) return false;
    if (!gpu(st.last_selected_step, h * w * sizeof(int64_t)) || !gpu(st.admitted_counter, sizeof(uint64_t)))
        return false;
    if (st.tail_k_min && (!gpu(st.tail_k_min, h * d * sizeof(float)) || !gpu(st.tail_k_max, h * d * sizeof(float))))
        return false;
    if (!sealed) return true;
    for (size_t head = 0; head < h; ++head) {
        const size_t base = head * c.max_blocks();
        if (!host(st.host_k_i8 + base * codes, sealed * codes) ||
            !host(st.host_v_i8 + base * codes, sealed * codes) ||
            !host(st.host_k_scale + base * b, sealed * b * sizeof(float)) ||
            !host(st.host_v_scale + base * b, sealed * b * sizeof(float)))
            return false;
        if (st.sphere_packed) {
            if (!gpu(st.sphere_packed + base * (d / 2), sealed * (d / 2)) ||
                !gpu(st.sphere_scale + base, sealed * sizeof(float)) ||
                !gpu(st.sphere_radii + base * 2, sealed * 2 * sizeof(half)))
                return false;
        } else if (st.idx_k_min) {
            if (!gpu(st.idx_k_min + base * d, sealed * d) || !gpu(st.idx_k_max + base * d, sealed * d) ||
                !gpu(st.idx_smin + base, sealed * sizeof(float)) || !gpu(st.idx_smax + base, sealed * sizeof(float)))
                return false;
        }
    }
    return true;
}

}  // namespace

struct BasinKvPool::Impl {
    bool deferred = false, collecting = false;
    BasinKvConfig cfg{};
    bool initialized = false;
    bool use_uva     = false;
    bool differential_announced = false;
    static constexpr uintptr_t kNoCapture = ~static_cast<uintptr_t>(0);
    std::atomic<uintptr_t> bg_capture_stream{kNoCapture};

    cudaStream_t bg_stream          = nullptr;
    cudaEvent_t  capture_join_event = nullptr;
    float*       d_wht_signs        = nullptr; // [D]
    float*       shared_scores      = nullptr; // [H_kv, M]

    // Non-UVA staging buffers (only allocated when !use_uva)
    int8_t*  stage_k_dev  = nullptr;
    int8_t*  stage_v_dev  = nullptr;
    float*   stage_sk_dev = nullptr;
    float*   stage_sv_dev = nullptr;
    int32_t* stage_h_dev  = nullptr;
    int32_t* stage_s_dev  = nullptr;
    int32_t  stage_cap_blks = 0;

    // Export and import drain their caller stream before releasing this pool-
    // owned scratch, so sequential I/O can reuse it even on a different stream.
    void* io_scratch = nullptr;
    size_t io_scratch_bytes = 0;

    void* ensure_io_scratch(size_t bytes) {
        if (bytes > io_scratch_bytes) {
            if (io_scratch) {
                bck(cudaFree(io_scratch), "free BasinKV I/O scratch");
                io_scratch = nullptr;
                io_scratch_bytes = 0;
            }
            bck(cudaMalloc(&io_scratch, bytes), "allocate BasinKV I/O scratch");
            io_scratch_bytes = bytes;
        }
        return io_scratch;
    }

    void rebuild_device_page_tables(LayerState& st, int32_t len, bool preserve_sparse,
                                    cudaStream_t stream, uint8_t* reseed_prefix = nullptr) const {
        const int32_t B = cfg.block_size;
        const int32_t W = cfg.resident_blocks();
        rebuild_page_tables_kernel<<<static_cast<unsigned>(cfg.n_head_kv), 256, 0, stream>>>(
            st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step, W, cfg.max_blocks(),
            (len + B - 1) / B, cfg.sink_blocks, cfg.local_blocks, cfg.local_slot_start(),
            len <= W * B, preserve_sparse, st.step, reseed_prefix, st.sparse_reseed_needed);
        bck(cudaGetLastError(), "rebuild BasinKV page tables");
    }

    int8_t* prefix = nullptr;
    int prefix_rows = 0;
    size_t prefix_bytes = 0;
    std::vector<LayerState> layers;

    QsaMirror mirror(int layer) const {
        if (!prefix) return {};
        const size_t entries = size_t(prefix_rows) * cfg.n_head_kv;
        auto* k = prefix + size_t(layer) * entries * 2 * (cfg.head_dim + sizeof(float));
        auto* v = k + entries * cfg.head_dim;
        auto* sk = reinterpret_cast<float*>(v + entries * cfg.head_dim);
        return {k, v, sk, sk + entries, layers[layer].d_mirrored_rows, prefix_rows};
    }

    int refresh_prefix(int layer, cudaStream_t ms) {
        auto& st = layers[layer];
        const auto& c = cfg;
        const int cap = prefix_rows, B = c.block_size, H = c.n_head_kv, D = c.head_dim;
        const int sealed = std::min(cap, st.flushed_blks * B);
        const auto dst_prefix = mirror(layer);
        // The pinned archive is authoritative. Copy each newly sealed interval once,
        // preserving the exact codes and per-row scales, including after a rewind.
        const int first = st.mirrored_rows;
        if (sealed > first) {
            auto copy = [&](auto* dst, const auto* src, size_t width) {
                const size_t offset = size_t(first) * width;
                bck(cudaMemcpy2DAsync(reinterpret_cast<unsigned char*>(dst) + offset, size_t(cap) * width,
                                      reinterpret_cast<const unsigned char*>(src) + offset,
                                      size_t(c.max_blocks()) * B * width,
                                      size_t(sealed - first) * width, H, cudaMemcpyHostToDevice, ms),
                    "mirror sealed prefix");
            };
            copy(dst_prefix.k, st.host_k_i8, D);
            copy(dst_prefix.v, st.host_v_i8, D);
            copy(dst_prefix.sk, st.host_k_scale, sizeof(float));
            copy(dst_prefix.sv, st.host_v_scale, sizeof(float));
            st.publish_mirror(sealed, ms);
        }
        return sealed;
    }

    void validate_layer(int32_t l) const {
        if (!initialized) throw std::logic_error("BasinKV: pool not initialized");
        if (l < 0 || l >= cfg.n_layers) throw std::out_of_range("BasinKV: layer index out of range");
    }

    struct ReplayState {
        int64_t step;
        int32_t seq_len;
    };
    ReplayState* replay = nullptr;
    bool batch_sync = false;

    void commit_replay(LayerState& st) {
        if (st.seq_len <= 0) {
            st.flushed_blks = 0;
        } else {
            // Decode flushes block b-1 lazily when token b*B arrives, so after graph decode at seq_len,
            // blocks [0 .. (seq_len - 1) / B) are guaranteed flushed (while prefill may already have
            // flushed up to seq_len / B).
            const int32_t lazy_flushed = (st.seq_len - 1) / cfg.block_size;
            st.flushed_blks = std::min(st.seq_len / cfg.block_size, std::max(st.flushed_blks, lazy_flushed));
            // Unlike eager lookahead, a captured selector can replace sparse slots
            // without notifying the host. Refresh them on the next differential prefill.
            if (st.seq_len > cfg.resident_tokens() && cfg.sparse_blocks > 0) st.sparse_reseed_needed = true;
        }
        st.lookahead_pending = false;
        st.device_state_dirty = false;
    }

    void sync_layer_if_dirty(int32_t l, cudaStream_t stream) {
        LayerState& st = layers[static_cast<size_t>(l)];
        if (!st.device_state_dirty) return;
        st.publish_mirror(0, stream);
        if (stream) bck(cudaStreamSynchronize(stream), "sync_layer_if_dirty(main)");
        if (bg_stream) bck(cudaStreamSynchronize(bg_stream), "sync_layer_if_dirty(bg)");
        bck(cudaMemcpy(&st.seq_len, st.d_seq_len, sizeof(int32_t), cudaMemcpyDeviceToHost), "sync d_seq_len");
        bck(cudaMemcpy(&st.step, st.d_step, sizeof(int64_t), cudaMemcpyDeviceToHost), "sync d_step");
        commit_replay(st);
    }

    // Only an explicit whole-pool sync can batch layers. Layer-local callers
    // may still be updating the other layers, possibly on different streams.
    void sync_replay(cudaStream_t stream) {
        if (!replay) bck(cudaMallocHost(&replay, layers.size() * sizeof(ReplayState)), "replay counters");
        try {
            for (size_t i = 0; i < layers.size(); ++i) {
                auto& st = layers[i];
                if (!st.device_state_dirty) continue;
                if (st.lookahead_pending)
                    bck(cudaStreamWaitEvent(stream, st.ready_event, 0), "replay wait for lookahead");
                st.publish_mirror(0, stream);
                bck(cudaMemcpyAsync(&replay[i].seq_len, st.d_seq_len, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream), "replay length");
                bck(cudaMemcpyAsync(&replay[i].step, st.d_step, sizeof(int64_t),
                                    cudaMemcpyDeviceToHost, stream), "replay step");
            }
            bck(cudaStreamSynchronize(stream), "replay counters(main)");
            if (bg_stream) bck(cudaStreamSynchronize(bg_stream), "replay counters(bg)");
        } catch (...) {
            // Do not reuse the pinned buffer while a partial read is in flight.
            (void) cudaStreamSynchronize(stream);
            throw;
        }
        for (size_t i = 0; i < layers.size(); ++i) {
            auto& st = layers[i];
            if (!st.device_state_dirty) continue;
            st.seq_len = replay[i].seq_len;
            st.step = replay[i].step;
            commit_replay(st);
        }
    }

    // If single-token decode left a completed block at `seq_len % B == 0` unflushed in the hot slab,
    // flush & seal it now so `st.flushed_blks == st.seq_len / B` before prefill, truncate, or materialize.
    void ensure_completed_tail_flushed(LayerState& st, cudaStream_t stream) {
        const int32_t B = cfg.block_size;
        const int32_t W = cfg.resident_blocks();
        if (st.seq_len <= 0 || (st.seq_len % B) != 0) return;
        const int32_t full_blks = st.seq_len / B;
        if (st.flushed_blks >= full_blks) return;
        const int32_t blk = full_blks - 1;
        const int32_t slot = (st.seq_len <= W * B) ? blk : cfg.tail_slot();
        launch_seal_hot_slot(st, slot, blk, stream);
        st.flushed_blks = full_blks;
    }

    void launch_flush_rotate_seal(LayerState& st, int32_t cpu_M, int32_t cpu_dst_blk,
                                  int8_t* ck, int8_t* cv, float* csk, float* csv,
                                  int32_t static_pos, int64_t step,
                                  const long long* d_pos_ptr, const int32_t* d_seq_len_ptr,
                                  const int64_t* d_step_ptr, cudaStream_t stream) {
        const unsigned grid = static_cast<unsigned>(cfg.n_head_kv);
        const bool is_sphere = cfg.index_mode == BasinIndexMode::kSphereInt4;
        const bool is_wht4   = cfg.host_quant == BasinHostQuant::kWhtInt4;
        const bool is_q8_hot = cfg.hot_is_q8();
        auto call = [&](auto tag_d, auto tag_s, auto tag_w) {
            constexpr int DC = decltype(tag_d)::value;
            constexpr bool SP = decltype(tag_s)::value;
            constexpr bool W4 = decltype(tag_w)::value;
            if (is_q8_hot) {
                flush_rotate_seal_q8_kernel<DC, SP, W4><<<grid, 256, 0, stream>>>(
                    st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, ck, cv, csk, csv,
                    st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                    st.tail_k_min, st.tail_k_max, st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax,
                    d_wht_signs, st.sphere_packed, st.sphere_scale, st.sphere_radii,
                    cfg.n_head_kv, cfg.resident_blocks(), cfg.max_blocks(), cfg.block_size,
                    cfg.head_dim, cfg.effective_rope_dim(), cfg.max_seq_len,
                    cfg.local_blocks, cfg.local_slot_start(),
                    cpu_M, cpu_dst_blk, static_pos, step, d_pos_ptr, d_seq_len_ptr, d_step_ptr);
            } else {
                flush_rotate_seal_kernel<DC, SP, W4><<<grid, 256, 0, stream>>>(
                    st.hot_k, st.hot_v, ck, cv, csk, csv,
                    st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                    st.tail_k_min, st.tail_k_max, st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax,
                    d_wht_signs, st.sphere_packed, st.sphere_scale, st.sphere_radii,
                    cfg.n_head_kv, cfg.resident_blocks(), cfg.max_blocks(), cfg.block_size,
                    cfg.head_dim, cfg.effective_rope_dim(), cfg.max_seq_len,
                    cfg.local_blocks, cfg.local_slot_start(),
                    cpu_M, cpu_dst_blk, static_pos, step, d_pos_ptr, d_seq_len_ptr, d_step_ptr, cfg.fit_int8_scale);
            }
        };
        if (!is_sphere && !is_wht4) {
            call(std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{});
        } else {
            auto by_dim = [&](auto td) {
                if (is_sphere && is_wht4) call(td, std::true_type{}, std::true_type{});
                else if (is_sphere)       call(td, std::true_type{}, std::false_type{});
                else                      call(td, std::false_type{}, std::true_type{});
            };
            switch (cfg.head_dim) {
                case 64:  by_dim(std::integral_constant<int, 64>{});  break;
                case 128: by_dim(std::integral_constant<int, 128>{}); break;
                case 192: by_dim(std::integral_constant<int, 192>{}); break;
                case 256: by_dim(std::integral_constant<int, 256>{}); break;
                case 320: by_dim(std::integral_constant<int, 320>{}); break;
                case 512: by_dim(std::integral_constant<int, 512>{}); break;
                default: throw std::invalid_argument("BasinKV: unsupported WHT head_dim");
            }
        }
        bck(cudaGetLastError(), "flush_rotate_seal_kernel");
    }

    void launch_score(int32_t l, const float* q_dev, float* out_dev,
                      int32_t elig_start, int32_t elig_end, const int32_t* d_seq_len_ptr,
                      cudaStream_t stream) {
        if (!cfg.layer_has_summary(l))
            throw std::logic_error("BasinKV: scores must come from the external index for this layer");
        LayerState& st = layers[static_cast<size_t>(l)];
        const int32_t M = cfg.max_blocks();
        const int32_t G = cfg.gqa_group();
        const int32_t rm = static_cast<int32_t>(cfg.gqa_reduce);
        if (cfg.index_mode == BasinIndexMode::kSphereInt4) {
            const dim3 grid(static_cast<unsigned>((M + 63) / 64), static_cast<unsigned>(cfg.n_head_kv));
            auto run = [&](auto td) {
                constexpr int DC = decltype(td)::value;
                sphere_score_int4_kernel<DC><<<grid, 256, 0, stream>>>(
                    q_dev, st.sphere_packed, st.sphere_scale, st.sphere_radii, d_wht_signs, out_dev,
                    cfg.n_head_q, cfg.n_head_kv, M, cfg.block_size, cfg.local_blocks, cfg.effective_rope_dim(),
                    elig_start, elig_end, d_seq_len_ptr, cfg.sphere_beta, rm);
            };
            switch (cfg.head_dim) {
                case 64:  run(std::integral_constant<int, 64>{});  break;
                case 128: run(std::integral_constant<int, 128>{}); break;
                case 192: run(std::integral_constant<int, 192>{}); break;
                case 256: run(std::integral_constant<int, 256>{}); break;
                case 320: run(std::integral_constant<int, 320>{}); break;
                case 512: run(std::integral_constant<int, 512>{}); break;
                default: throw std::invalid_argument("BasinKV: unsupported SphereIndex head_dim");
            }
            bck(cudaGetLastError(), "sphere_score_int4_kernel");
        } else {
            const dim3 grid(static_cast<unsigned>((M + 31) / 32), static_cast<unsigned>(cfg.n_head_kv));
            const float alpha = cfg.effective_alpha();
            if (cfg.head_dim == 256 && G * 256 <= 2048) {
                quest_score_fast_kernel<256><<<grid, 256, 0, stream>>>(
                    q_dev, st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax, out_dev,
                    cfg.n_head_q, cfg.n_head_kv, M, cfg.block_size, cfg.local_blocks,
                    elig_start, elig_end, d_seq_len_ptr, alpha, rm);
            } else if (cfg.head_dim == 128 && G * 128 <= 2048) {
                quest_score_fast_kernel<128><<<grid, 256, 0, stream>>>(
                    q_dev, st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax, out_dev,
                    cfg.n_head_q, cfg.n_head_kv, M, cfg.block_size, cfg.local_blocks,
                    elig_start, elig_end, d_seq_len_ptr, alpha, rm);
            } else {
                quest_score_general_kernel<<<grid, 256, 0, stream>>>(
                    q_dev, st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax, out_dev,
                    cfg.n_head_q, cfg.n_head_kv, M, cfg.block_size, cfg.local_blocks, cfg.head_dim,
                    elig_start, elig_end, d_seq_len_ptr, alpha, rm);
            }
            bck(cudaGetLastError(), "quest_score_kernel");
        }
    }

    void launch_uva_gather(LayerState& st, int32_t eff_cap, cudaStream_t stream) {
        const unsigned grid = static_cast<unsigned>(cfg.n_head_kv * eff_cap);
        const bool is_q8_hot = cfg.hot_is_q8();
        if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
            auto run = [&](auto td) {
                constexpr int DC = decltype(td)::value;
                if (is_q8_hot) {
                    uva_gather_wht4_q8_kernel<DC><<<grid, 256, 0, stream>>>(
                        st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv, d_wht_signs,
                        st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                        st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid,
                        cfg.n_head_kv, eff_cap, cfg.max_blocks(), cfg.resident_blocks(), cfg.block_size);
                } else {
                    uva_gather_wht4_kernel<DC><<<grid, 256, 0, stream>>>(
                        st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv, d_wht_signs,
                        st.hot_k, st.hot_v, st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid,
                        cfg.n_head_kv, eff_cap, cfg.max_blocks(), cfg.resident_blocks(), cfg.block_size);
                }
            };
            switch (cfg.head_dim) {
                case 64:  run(std::integral_constant<int, 64>{});  break;
                case 128: run(std::integral_constant<int, 128>{}); break;
                case 192: run(std::integral_constant<int, 192>{}); break;
                case 256: run(std::integral_constant<int, 256>{}); break;
                case 320: run(std::integral_constant<int, 320>{}); break;
                case 512: run(std::integral_constant<int, 512>{}); break;
                default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
            }
        } else if (is_q8_hot) {
            uva_gather_int8_q8_kernel<<<grid, 256, 0, stream>>>(
                st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid,
                cfg.n_head_kv, eff_cap, cfg.max_blocks(), cfg.resident_blocks(), cfg.block_size, cfg.head_dim);
        } else {
            uva_gather_int8_kernel<<<grid, 256, 0, stream>>>(
                st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                st.hot_k, st.hot_v, st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid,
                cfg.n_head_kv, eff_cap, cfg.max_blocks(), cfg.resident_blocks(), cfg.block_size, cfg.head_dim);
        }
        bck(cudaGetLastError(), "uva_gather_kernel");
    }

    // Non-UVA synchronous fallback gather (copies transfer plan to host, packs admitted blocks, uploads & dequantizes)
    void run_non_uva_gather(LayerState& st, int32_t eff_cap, cudaStream_t stream) {
        const int32_t total_tasks = cfg.n_head_kv * eff_cap;
        std::vector<int32_t> h_src(static_cast<size_t>(total_tasks));
        std::vector<int32_t> h_dst(static_cast<size_t>(total_tasks));
        std::vector<uint8_t> h_val(static_cast<size_t>(total_tasks));
        bck(cudaMemcpyAsync(h_src.data(), st.src_cpu_blocks, h_src.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "non-uva src");
        bck(cudaMemcpyAsync(h_dst.data(), st.dst_gpu_slots,  h_dst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "non-uva dst");
        bck(cudaMemcpyAsync(h_val.data(), st.admit_valid,    h_val.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream), "non-uva val");
        bck(cudaStreamSynchronize(stream), "non-uva plan sync");

        const int32_t M  = cfg.max_blocks();
        const int32_t W  = cfg.resident_blocks();
        const int32_t B  = cfg.block_size;
        const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
        const size_t  be = static_cast<size_t>(B) * hd;

        std::vector<int8_t>  pk, pv;
        std::vector<float>   psk, psv;
        std::vector<int32_t> ph, ps;
        for (int32_t t = 0; t < total_tasks; ++t) {
            if (!h_val[static_cast<size_t>(t)]) continue;
            const int32_t h  = t / eff_cap;
            const int32_t sb = h_src[static_cast<size_t>(t)];
            const int32_t ds = h_dst[static_cast<size_t>(t)];
            if (h < 0 || h >= cfg.n_head_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) continue;
            const size_t idx = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(sb);
            const size_t cur = ph.size();
            pk.resize((cur + 1) * be);
            pv.resize((cur + 1) * be);
            psk.resize((cur + 1) * static_cast<size_t>(B));
            psv.resize((cur + 1) * static_cast<size_t>(B));
            std::memcpy(pk.data() + cur * be, st.host_k_i8 + idx * be, be);
            std::memcpy(pv.data() + cur * be, st.host_v_i8 + idx * be, be);
            std::memcpy(psk.data() + cur * static_cast<size_t>(B), st.host_k_scale + idx * static_cast<size_t>(B), static_cast<size_t>(B) * sizeof(float));
            std::memcpy(psv.data() + cur * static_cast<size_t>(B), st.host_v_scale + idx * static_cast<size_t>(B), static_cast<size_t>(B) * sizeof(float));
            ph.push_back(h);
            ps.push_back(ds);
        }
        const int32_t n_valid = static_cast<int32_t>(ph.size());
        if (n_valid <= 0) return;
        for (int32_t off = 0; off < n_valid; off += stage_cap_blks) {
            const int32_t m = std::min(n_valid - off, stage_cap_blks);
            bck(cudaMemcpyAsync(stage_k_dev,  pk.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, cudaMemcpyHostToDevice, stream), "non-uva h2d k");
            bck(cudaMemcpyAsync(stage_v_dev,  pv.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, cudaMemcpyHostToDevice, stream), "non-uva h2d v");
            bck(cudaMemcpyAsync(stage_sk_dev, psk.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), cudaMemcpyHostToDevice, stream), "non-uva h2d sk");
            bck(cudaMemcpyAsync(stage_sv_dev, psv.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), cudaMemcpyHostToDevice, stream), "non-uva h2d sv");
            bck(cudaMemcpyAsync(stage_h_dev,  ph.data() + off, static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "non-uva h2d h");
            bck(cudaMemcpyAsync(stage_s_dev,  ps.data() + off, static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "non-uva h2d s");
            const bool is_q8_hot = cfg.hot_is_q8();
            if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
                auto run = [&](auto td) {
                    constexpr int DC = decltype(td)::value;
                    if (is_q8_hot) {
                        staged_gather_wht4_q8_kernel<DC><<<static_cast<unsigned>(m), 256, 0, stream>>>(
                            stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, d_wht_signs,
                            stage_h_dev, stage_s_dev, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                            m, cfg.n_head_kv, W, B);
                    } else {
                        staged_gather_wht4_kernel<DC><<<static_cast<unsigned>(m), 256, 0, stream>>>(
                            stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, d_wht_signs,
                            stage_h_dev, stage_s_dev, st.hot_k, st.hot_v, m, cfg.n_head_kv, W, B);
                    }
                };
                switch (cfg.head_dim) {
                    case 64:  run(std::integral_constant<int, 64>{});  break;
                    case 128: run(std::integral_constant<int, 128>{}); break;
                    case 192: run(std::integral_constant<int, 192>{}); break;
                    case 256: run(std::integral_constant<int, 256>{}); break;
                    case 320: run(std::integral_constant<int, 320>{}); break;
                    case 512: run(std::integral_constant<int, 512>{}); break;
                    default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
                }
            } else if (is_q8_hot) {
                staged_gather_int8_q8_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
                    stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                    stage_h_dev, stage_s_dev, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    m, cfg.n_head_kv, W, B, cfg.head_dim);
            } else {
                staged_gather_int8_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
                    stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                    stage_h_dev, stage_s_dev, st.hot_k, st.hot_v, m, cfg.n_head_kv, W, B, cfg.head_dim);
            }
            bck(cudaGetLastError(), "staged_gather_kernel");
            bck(cudaStreamSynchronize(stream), "non-uva chunk sync");
        }
    }

    void launch_seal_prefill_blocks(LayerState& st, const float* k_f32, const float* v_f32,
                                    int32_t blk0, int32_t n_blks, int32_t in_tok_offset, cudaStream_t stream) {
        if (n_blks <= 0) return;
        const bool is_sphere = cfg.index_mode == BasinIndexMode::kSphereInt4;
        const bool is_wht4   = cfg.host_quant == BasinHostQuant::kWhtInt4;
        const size_t smem = is_sphere ? 0u : static_cast<size_t>(2 * cfg.head_dim) * sizeof(float);

        auto dispatch = [&](int8_t* ck, int8_t* cv, float* csk, float* csv, int32_t cpu_M, int32_t b0, int32_t cb0, int32_t nb, int32_t ito) {
            const dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(cfg.n_head_kv));
            auto call = [&](auto td, auto ts, auto tw) {
                constexpr int DC = decltype(td)::value;
                constexpr bool SP = decltype(ts)::value;
                constexpr bool W4 = decltype(tw)::value;
                prefill_seal_full_blocks_kernel<DC, SP, W4><<<grid, 256, smem, stream>>>(
                    k_f32, v_f32, ck, cv, csk, csv,
                    st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax,
                    d_wht_signs, st.sphere_packed, st.sphere_scale, st.sphere_radii,
                    cfg.n_head_kv, cfg.max_blocks(), cpu_M, cfg.block_size,
                    cfg.head_dim, cfg.effective_rope_dim(), b0, cb0, nb, ito, cfg.fit_int8_scale);
            };
            if (!is_sphere && !is_wht4) {
                call(std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{});
            } else {
                auto by_dim = [&](auto td) {
                    if (is_sphere && is_wht4) call(td, std::true_type{}, std::true_type{});
                    else if (is_sphere)       call(td, std::true_type{}, std::false_type{});
                    else                      call(td, std::false_type{}, std::true_type{});
                };
                switch (cfg.head_dim) {
                    case 64:  by_dim(std::integral_constant<int, 64>{});  break;
                    case 128: by_dim(std::integral_constant<int, 128>{}); break;
                    case 192: by_dim(std::integral_constant<int, 192>{}); break;
                    case 256: by_dim(std::integral_constant<int, 256>{}); break;
                    case 320: by_dim(std::integral_constant<int, 320>{}); break;
                    case 512: by_dim(std::integral_constant<int, 512>{}); break;
                    default: throw std::invalid_argument("BasinKV: unsupported WHT head_dim");
                }
            }
            bck(cudaGetLastError(), "prefill_seal_full_blocks_kernel");
        };

        if (use_uva) {
            dispatch(st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                     cfg.max_blocks(), blk0, blk0, n_blks, in_tok_offset);
        } else {
            const int32_t M = cfg.max_blocks();
            const int32_t B = cfg.block_size;
            const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            const int32_t max_tile = std::max<int32_t>(1, stage_cap_blks / cfg.n_head_kv);
            for (int32_t off = 0; off < n_blks; off += max_tile) {
                const int32_t nb = std::min(n_blks - off, max_tile);
                dispatch(stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                         nb, blk0 + off, 0, nb, in_tok_offset + off * B);
                for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
                    const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(blk0 + off);
                    const size_t src_off = static_cast<size_t>(h) * static_cast<size_t>(nb);
                    bck(cudaMemcpyAsync(st.host_k_i8 + dst_off * be, stage_k_dev + src_off * be, static_cast<size_t>(nb) * be, cudaMemcpyDeviceToHost, stream), "non-uva prefill d2h k");
                    bck(cudaMemcpyAsync(st.host_v_i8 + dst_off * be, stage_v_dev + src_off * be, static_cast<size_t>(nb) * be, cudaMemcpyDeviceToHost, stream), "non-uva prefill d2h v");
                    bck(cudaMemcpyAsync(st.host_k_scale + dst_off * B, stage_sk_dev + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyDeviceToHost, stream), "non-uva prefill d2h sk");
                    bck(cudaMemcpyAsync(st.host_v_scale + dst_off * B, stage_sv_dev + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyDeviceToHost, stream), "non-uva prefill d2h sv");
                }
                bck(cudaStreamSynchronize(stream), "non-uva prefill sync");
            }
        }
    }

    void seal_q8_archive(LayerState& a, int slot, int block, int valid, cudaStream_t stream) {
        qsa_seal_q8<<<cfg.n_head_kv, 256, 0, stream>>>(
            a.hot_k_q8, a.hot_v_q8, a.hot_k_scale, a.hot_v_scale,
            a.dev_host_k_i8, a.dev_host_v_i8, a.dev_host_sk, a.dev_host_sv,
            slot, block, valid, cfg.n_head_kv, cfg.max_blocks(), cfg.block_size, cfg.head_dim);
        bck(cudaGetLastError(), "seal Q8 QSA rows");
    }

    void launch_seal_hot_slot(LayerState& st, int32_t src_slot, int32_t blk, cudaStream_t stream) {
        if (cfg.hot_is_q8() && cfg.fit_int8_scale)
            return seal_q8_archive(st, src_slot, blk, cfg.block_size, stream);
        const bool is_sphere = cfg.index_mode == BasinIndexMode::kSphereInt4;
        const bool is_wht4   = cfg.host_quant == BasinHostQuant::kWhtInt4;
        const bool is_q8_hot = cfg.hot_is_q8();
        const size_t smem = is_sphere ? 0u : static_cast<size_t>(2 * cfg.head_dim) * sizeof(float);

        auto dispatch = [&](int8_t* ck, int8_t* cv, float* csk, float* csv, int32_t cpu_M, int32_t host_blk) {
            const unsigned grid = static_cast<unsigned>(cfg.n_head_kv);
            auto call = [&](auto td, auto ts, auto tw) {
                constexpr int DC = decltype(td)::value;
                constexpr bool SP = decltype(ts)::value;
                constexpr bool W4 = decltype(tw)::value;
                if (is_q8_hot) {
                    seal_hot_slot_block_q8_kernel<DC, SP, W4><<<grid, 256, smem, stream>>>(
                        st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, ck, cv, csk, csv,
                        st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax,
                        d_wht_signs, st.sphere_packed, st.sphere_scale, st.sphere_radii,
                        cfg.n_head_kv, cfg.max_blocks(), cpu_M, cfg.block_size,
                        cfg.head_dim, cfg.effective_rope_dim(), src_slot, blk, host_blk);
                } else {
                    seal_hot_slot_block_kernel<DC, SP, W4><<<grid, 256, smem, stream>>>(
                        st.hot_k, st.hot_v, ck, cv, csk, csv,
                        st.idx_k_min, st.idx_k_max, st.idx_smin, st.idx_smax,
                        d_wht_signs, st.sphere_packed, st.sphere_scale, st.sphere_radii,
                        cfg.n_head_kv, cfg.max_blocks(), cpu_M, cfg.block_size,
                        cfg.head_dim, cfg.effective_rope_dim(), src_slot, blk, host_blk, cfg.fit_int8_scale);
                }
            };
            if (!is_sphere && !is_wht4) {
                call(std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{});
            } else {
                auto by_dim = [&](auto td) {
                    if (is_sphere && is_wht4) call(td, std::true_type{}, std::true_type{});
                    else if (is_sphere)       call(td, std::true_type{}, std::false_type{});
                    else                      call(td, std::false_type{}, std::true_type{});
                };
                switch (cfg.head_dim) {
                    case 64:  by_dim(std::integral_constant<int, 64>{});  break;
                    case 128: by_dim(std::integral_constant<int, 128>{}); break;
                    case 192: by_dim(std::integral_constant<int, 192>{}); break;
                    case 256: by_dim(std::integral_constant<int, 256>{}); break;
                    case 320: by_dim(std::integral_constant<int, 320>{}); break;
                    case 512: by_dim(std::integral_constant<int, 512>{}); break;
                    default: throw std::invalid_argument("BasinKV: unsupported WHT head_dim");
                }
            }
            bck(cudaGetLastError(), "seal_hot_slot_block_kernel");
        };

        if (use_uva) {
            dispatch(st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv, cfg.max_blocks(), blk);
        } else {
            dispatch(stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, 1, 0);
            const int32_t M = cfg.max_blocks();
            const int32_t B = cfg.block_size;
            const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
                const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(blk);
                bck(cudaMemcpyAsync(st.host_k_i8 + dst_off * be, stage_k_dev + static_cast<size_t>(h) * be, be, cudaMemcpyDeviceToHost, stream), "non-uva slot d2h k");
                bck(cudaMemcpyAsync(st.host_v_i8 + dst_off * be, stage_v_dev + static_cast<size_t>(h) * be, be, cudaMemcpyDeviceToHost, stream), "non-uva slot d2h v");
                bck(cudaMemcpyAsync(st.host_k_scale + dst_off * B, stage_sk_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream), "non-uva slot d2h sk");
                bck(cudaMemcpyAsync(st.host_v_scale + dst_off * B, stage_sv_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream), "non-uva slot d2h sv");
            }
            bck(cudaStreamSynchronize(stream), "non-uva slot sync");
        }
    }

    // Re-seed hot slab & page tables from host KV for `new_seq_len` (maintains zero-hole invariant).
    // If `preserve_sparse` is true, keeps already-resident sparse blocks in `[sink, elig_end)` when valid.
    // `preserve_open_tail_from_slot`: if >= 0 and `new_seq_len % B != 0`, preserves open-tail tokens
    // `[0, new_seq_len % B)` already sitting in `hot_k/v[preserve_open_tail_from_slot]`.
    void rebuild_hot_slab_for_len(int32_t l, int32_t new_seq_len, bool preserve_sparse,
                                  int32_t preserve_open_tail_from_slot, cudaStream_t stream, bool differential = false) {
        LayerState& st = layers[static_cast<size_t>(l)];
        const int32_t H = cfg.n_head_kv;
        const int32_t W = cfg.resident_blocks();
        const int32_t M = cfg.max_blocks();
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        const int32_t sink   = cfg.sink_blocks;
        const int32_t local  = cfg.local_blocks;
        const int32_t lstart = cfg.local_slot_start();
        const int32_t tslot  = cfg.tail_slot();
        const int32_t row_elems = H * D;

        // Preserve unsealed open-tail tokens if they sit in a slot that might be overwritten.
        const int32_t full_blks  = new_seq_len / B;
        const int32_t open_valid = new_seq_len % B;
        const int32_t n_blks     = (new_seq_len + B - 1) / B;
        const int32_t last_blk   = (new_seq_len > 0) ? ((new_seq_len - 1) / B) : -1;
        const int32_t target_tail_slot = (new_seq_len <= W * B) ? last_blk : tslot;
        const bool    is_q8_hot  = cfg.hot_is_q8();
        const int32_t row_scales = row_elems >> 5;

        if (use_uva && open_valid > 0 && preserve_open_tail_from_slot >= 0 &&
            preserve_open_tail_from_slot != target_tail_slot) {
            const size_t slot_elems = static_cast<size_t>(B) * row_elems;
            const size_t bytes = static_cast<size_t>(open_valid) * row_elems * sizeof(half);
            const size_t src = slot_elems * preserve_open_tail_from_slot;
            const size_t dst = slot_elems * target_tail_slot;
            if (is_q8_hot) {
                bck(cudaMemcpyAsync(st.hot_k_q8 + dst, st.hot_k_q8 + src, bytes / 2, cudaMemcpyDeviceToDevice, stream), "move Q8 tail k");
                bck(cudaMemcpyAsync(st.hot_v_q8 + dst, st.hot_v_q8 + src, bytes / 2, cudaMemcpyDeviceToDevice, stream), "move Q8 tail v");
                bck(cudaMemcpyAsync(st.hot_k_scale + dst / 32, st.hot_k_scale + src / 32, bytes / 32, cudaMemcpyDeviceToDevice, stream), "move Q8 tail ks");
                bck(cudaMemcpyAsync(st.hot_v_scale + dst / 32, st.hot_v_scale + src / 32, bytes / 32, cudaMemcpyDeviceToDevice, stream), "move Q8 tail vs");
            } else {
                bck(cudaMemcpyAsync(st.hot_k + dst, st.hot_k + src, bytes, cudaMemcpyDeviceToDevice, stream), "move open tail k");
                bck(cudaMemcpyAsync(st.hot_v + dst, st.hot_v + src, bytes, cudaMemcpyDeviceToDevice, stream), "move open tail v");
            }
        }

        uint8_t* reseed_prefix = differential && !is_q8_hot ? st.reseed_prefix : nullptr;
        if (use_uva) rebuild_device_page_tables(st, new_seq_len, preserve_sparse, stream, reseed_prefix);

        std::vector<int32_t> g2c, c2g;
        std::vector<int64_t> lrs;
        std::vector<uint16_t> saved_tail_k, saved_tail_v;
        std::vector<int8_t>   saved_tail_k_q8, saved_tail_v_q8;
        std::vector<uint16_t> saved_tail_ks, saved_tail_vs;
        if (!use_uva && open_valid > 0 && preserve_open_tail_from_slot >= 0) {
            if (is_q8_hot) {
                const size_t n_c = static_cast<size_t>(open_valid) * static_cast<size_t>(row_elems);
                const size_t n_s = static_cast<size_t>(open_valid) * static_cast<size_t>(row_scales);
                saved_tail_k_q8.resize(n_c);
                saved_tail_v_q8.resize(n_c);
                saved_tail_ks.resize(n_s);
                saved_tail_vs.resize(n_s);
                const size_t src_off    = static_cast<size_t>(preserve_open_tail_from_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                const size_t sc_src_off = static_cast<size_t>(preserve_open_tail_from_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_scales);
                bck(cudaMemcpyAsync(saved_tail_k_q8.data(), st.hot_k_q8 + src_off, n_c, cudaMemcpyDeviceToHost, stream), "save open tail k_q8");
                bck(cudaMemcpyAsync(saved_tail_v_q8.data(), st.hot_v_q8 + src_off, n_c, cudaMemcpyDeviceToHost, stream), "save open tail v_q8");
                bck(cudaMemcpyAsync(saved_tail_ks.data(), st.hot_k_scale + sc_src_off, n_s * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "save open tail ks");
                bck(cudaMemcpyAsync(saved_tail_vs.data(), st.hot_v_scale + sc_src_off, n_s * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "save open tail vs");
                bck(cudaStreamSynchronize(stream), "save open tail q8 sync");
            } else {
                const size_t n_h = static_cast<size_t>(open_valid) * static_cast<size_t>(row_elems);
                saved_tail_k.resize(n_h);
                saved_tail_v.resize(n_h);
                const size_t src_off = static_cast<size_t>(preserve_open_tail_from_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                bck(cudaMemcpyAsync(saved_tail_k.data(), st.hot_k + src_off, n_h * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "save open tail k");
                bck(cudaMemcpyAsync(saved_tail_v.data(), st.hot_v + src_off, n_h * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "save open tail v");
                bck(cudaStreamSynchronize(stream), "save open tail sync");
            }
        }

        if (!use_uva) {
            std::vector<int32_t> old_g2c;
            if (preserve_sparse && new_seq_len > W * B) {
                old_g2c.resize(static_cast<size_t>(H) * W);
                bck(cudaMemcpyAsync(old_g2c.data(), st.gpu_to_cpu, old_g2c.size() * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream), "reseed read g2c");
                bck(cudaStreamSynchronize(stream), "reseed sync g2c");
            }
            g2c.assign(static_cast<size_t>(H) * W, -1);
            c2g.assign(static_cast<size_t>(H) * M, -1);
            lrs.assign(static_cast<size_t>(H) * W, st.step);

            if (new_seq_len > 0) {
                if (new_seq_len <= W * B) {
                    // Linear 1:1 mapping for short context (bit-identical to dense FP16!)
                    for (int32_t h = 0; h < H; ++h) {
                        for (int32_t b = 0; b < n_blks; ++b) {
                            g2c[static_cast<size_t>(h) * W + b] = b;
                            c2g[static_cast<size_t>(h) * M + b] = b;
                        }
                    }
                } else {
                    // Sparse steady state: zero-hole canonical slot map
                    //   [0, sink)          <- sink blocks 0..sink-1
                    //   [lstart, W-1)      <- local ring: [last_blk - (local - 1) .. last_blk - 1]
                    //   W - 1              <- last_blk (full if new_seq_len % B == 0, else open_valid rows)
                    //   [sink, lstart)     <- preserved eligible sparse blocks + backfilled most-recent eligible blocks
                    const int32_t ring_start_blk = last_blk - (local - 1);   // > sink + sparse - 1 >= sink
                    for (int32_t h = 0; h < H; ++h) {
                        int32_t* g_row = g2c.data() + static_cast<size_t>(h) * W;
                        int32_t* c_row = c2g.data() + static_cast<size_t>(h) * M;
                        for (int32_t b = 0; b < sink; ++b) {
                            g_row[b] = b;
                            c_row[b] = b;
                        }
                        for (int32_t b = ring_start_blk; b < last_blk; ++b) {
                            int32_t rs = canonical_ring_slot(b, lstart, local);
                            g_row[rs] = b;
                            c_row[b]  = rs;
                        }
                        g_row[tslot]    = last_blk;
                        c_row[last_blk] = tslot;

                        // Preserve valid sparse slots first
                        if (!old_g2c.empty()) {
                            const int32_t* og = old_g2c.data() + static_cast<size_t>(h) * W;
                            for (int32_t s = sink; s < lstart; ++s) {
                                int32_t b = og[s];
                                if (b >= sink && b < ring_start_blk && c_row[b] < 0) {
                                    g_row[s] = b;
                                    c_row[b] = s;
                                }
                            }
                        }
                        // Backfill any unfilled sparse slots with most recent non-resident eligible blocks
                        int32_t cand = ring_start_blk - 1;
                        for (int32_t s = sink; s < lstart; ++s) {
                            if (g_row[s] >= 0) continue;
                            while (cand >= sink && c_row[cand] >= 0) --cand;
                            if (cand >= sink) {
                                g_row[s] = cand;
                                c_row[cand] = s;
                                --cand;
                            }
                        }
                    }
                }
            }

            bck(cudaMemcpyAsync(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "reseed g2c");
            bck(cudaMemcpyAsync(st.cpu_to_gpu, c2g.data(), c2g.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "reseed c2g");
            bck(cudaMemcpyAsync(st.last_selected_step, lrs.data(), lrs.size() * sizeof(int64_t), cudaMemcpyHostToDevice, stream), "reseed lrs");
        }

        // A matching block ID does not imply matching bytes: decode can keep
        // exact FP16 in a slot whose archive copy has already been quantized.
        // Reseed all full blocks, retaining the existing archive semantics.
        // The open slot is excluded and remains exact FP16.
        if (full_blks > 0) {
            if (use_uva) {
                const dim3 grid(static_cast<unsigned>(W), static_cast<unsigned>(H));
                if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
                    auto run = [&](auto td) {
                        constexpr int DC = decltype(td)::value;
                        if (is_q8_hot) {
                            reseed_hot_from_host_wht4_q8_kernel<DC><<<grid, 256, 0, stream>>>(
                                st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                d_wht_signs, st.gpu_to_cpu, nullptr,
                                st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, H, M, W, B, full_blks);
                        } else {
                            reseed_hot_from_host_wht4_kernel<DC><<<grid, 256, 0, stream>>>(
                                st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                d_wht_signs, st.gpu_to_cpu, reseed_prefix, lstart, st.hot_k, st.hot_v, H, M, W, B, full_blks);
                        }
                    };
                    switch (D) {
                        case 64:  run(std::integral_constant<int, 64>{});  break;
                        case 128: run(std::integral_constant<int, 128>{}); break;
                        case 192: run(std::integral_constant<int, 192>{}); break;
                        case 256: run(std::integral_constant<int, 256>{}); break;
                        case 320: run(std::integral_constant<int, 320>{}); break;
                        case 512: run(std::integral_constant<int, 512>{}); break;
                        default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
                    }
                } else if (is_q8_hot) {
                    reseed_hot_from_host_int8_q8_kernel<<<grid, 256, 0, stream>>>(
                        st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                        st.gpu_to_cpu, nullptr,
                        st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, H, M, W, B, D, full_blks);
                } else {
                    reseed_hot_from_host_int8_kernel<<<grid, 256, 0, stream>>>(
                        st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                        st.gpu_to_cpu, reseed_prefix, lstart, st.hot_k, st.hot_v, H, M, W, B, D, full_blks);
                }
                bck(cudaGetLastError(), "reseed_hot_from_host_kernel");
                if (reseed_prefix && !differential_announced) {
                    std::fprintf(stderr, "BasinKV: differential UVA reseed (quant=%d, prefix slots=%d)\n",
                                 static_cast<int>(cfg.host_quant), lstart);
                    differential_announced = true;
                }
            } else {
                // Non-UVA: gather all resident full blocks via staging
                const size_t hd = static_cast<size_t>(cfg.host_kv_dim());
                const size_t be = static_cast<size_t>(B) * hd;
                std::vector<int8_t> pk, pv;
                std::vector<float> psk, psv;
                std::vector<int32_t> ph, ps;
                for (int32_t h = 0; h < H; ++h) {
                    for (int32_t s = 0; s < W; ++s) {
                        int32_t blk = g2c[static_cast<size_t>(h) * W + s];
                        if (blk < 0 || blk >= full_blks) continue;
                        const size_t idx = static_cast<size_t>(h) * M + static_cast<size_t>(blk);
                        const size_t cur = ph.size();
                        pk.resize((cur + 1) * be); pv.resize((cur + 1) * be);
                        psk.resize((cur + 1) * B); psv.resize((cur + 1) * B);
                        std::memcpy(pk.data() + cur * be, st.host_k_i8 + idx * be, be);
                        std::memcpy(pv.data() + cur * be, st.host_v_i8 + idx * be, be);
                        std::memcpy(psk.data() + cur * B, st.host_k_scale + idx * B, static_cast<size_t>(B) * sizeof(float));
                        std::memcpy(psv.data() + cur * B, st.host_v_scale + idx * B, static_cast<size_t>(B) * sizeof(float));
                        ph.push_back(h); ps.push_back(s);
                    }
                }
                const int32_t nv = static_cast<int32_t>(ph.size());
                for (int32_t off = 0; off < nv; off += stage_cap_blks) {
                    const int32_t m = std::min(nv - off, stage_cap_blks);
                    bck(cudaMemcpyAsync(stage_k_dev, pk.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, cudaMemcpyHostToDevice, stream), "reseed stage k");
                    bck(cudaMemcpyAsync(stage_v_dev, pv.data() + static_cast<size_t>(off) * be, static_cast<size_t>(m) * be, cudaMemcpyHostToDevice, stream), "reseed stage v");
                    bck(cudaMemcpyAsync(stage_sk_dev, psk.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), cudaMemcpyHostToDevice, stream), "reseed stage sk");
                    bck(cudaMemcpyAsync(stage_sv_dev, psv.data() + static_cast<size_t>(off) * B, static_cast<size_t>(m) * B * sizeof(float), cudaMemcpyHostToDevice, stream), "reseed stage sv");
                    bck(cudaMemcpyAsync(stage_h_dev, ph.data() + off, static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "reseed stage h");
                    bck(cudaMemcpyAsync(stage_s_dev, ps.data() + off, static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "reseed stage s");
                    if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
                        auto run = [&](auto td) {
                            constexpr int DC = decltype(td)::value;
                            if (is_q8_hot) {
                                staged_gather_wht4_q8_kernel<DC><<<static_cast<unsigned>(m), 256, 0, stream>>>(
                                    stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, d_wht_signs,
                                    stage_h_dev, stage_s_dev, st.hot_k_q8, st.hot_v_q8,
                                    st.hot_k_scale, st.hot_v_scale, m, H, W, B);
                            } else {
                                staged_gather_wht4_kernel<DC><<<static_cast<unsigned>(m), 256, 0, stream>>>(
                                    stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev, d_wht_signs,
                                    stage_h_dev, stage_s_dev, st.hot_k, st.hot_v, m, H, W, B);
                            }
                        };
                        switch (D) {
                            case 64:  run(std::integral_constant<int, 64>{});  break;
                            case 128: run(std::integral_constant<int, 128>{}); break;
                            case 192: run(std::integral_constant<int, 192>{}); break;
                            case 256: run(std::integral_constant<int, 256>{}); break;
                            case 320: run(std::integral_constant<int, 320>{}); break;
                            case 512: run(std::integral_constant<int, 512>{}); break;
                            default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
                        }
                    } else if (is_q8_hot) {
                        staged_gather_int8_q8_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
                            stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                            stage_h_dev, stage_s_dev, st.hot_k_q8, st.hot_v_q8,
                            st.hot_k_scale, st.hot_v_scale, m, H, W, B, D);
                    } else {
                        staged_gather_int8_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
                            stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                            stage_h_dev, stage_s_dev, st.hot_k, st.hot_v, m, H, W, B, D);
                    }
                    bck(cudaGetLastError(), "reseed staged_gather");
                    bck(cudaStreamSynchronize(stream), "reseed stage sync");
                }
            }
        }

        // Restore unsealed open-tail tokens & zero unused remainder of target_tail_slot
        if (open_valid > 0 && target_tail_slot >= 0) {
            if (is_q8_hot) {
                if (!saved_tail_k_q8.empty()) {
                    const size_t dst_off    = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                    const size_t sc_dst_off = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_scales);
                    bck(cudaMemcpyAsync(st.hot_k_q8 + dst_off, saved_tail_k_q8.data(), saved_tail_k_q8.size(), cudaMemcpyHostToDevice, stream), "restore tail k_q8");
                    bck(cudaMemcpyAsync(st.hot_v_q8 + dst_off, saved_tail_v_q8.data(), saved_tail_v_q8.size(), cudaMemcpyHostToDevice, stream), "restore tail v_q8");
                    bck(cudaMemcpyAsync(st.hot_k_scale + sc_dst_off, saved_tail_ks.data(), saved_tail_ks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "restore tail ks");
                    bck(cudaMemcpyAsync(st.hot_v_scale + sc_dst_off, saved_tail_vs.data(), saved_tail_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "restore tail vs");
                    bck(cudaStreamSynchronize(stream), "restore tail q8 sync");
                }
                const int32_t rem = B - open_valid;
                if (rem > 0) {
                    const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
                    zero_q8_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, stream>>>(
                        st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                        static_cast<int64_t>(target_tail_slot) * B + open_valid, rem, row_elems);
                    bck(cudaGetLastError(), "zero_q8_rows_kernel");
                }
            } else {
                if (!saved_tail_k.empty()) {
                    const size_t dst_off = static_cast<size_t>(target_tail_slot) * static_cast<size_t>(B) * static_cast<size_t>(row_elems);
                    bck(cudaMemcpyAsync(st.hot_k + dst_off, saved_tail_k.data(), saved_tail_k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "restore tail k");
                    bck(cudaMemcpyAsync(st.hot_v + dst_off, saved_tail_v.data(), saved_tail_v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "restore tail v");
                }
                const int32_t rem = B - open_valid;
                if (rem > 0) {
                    const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
                    zero_f16_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, stream>>>(
                        st.hot_k, st.hot_v, static_cast<int64_t>(target_tail_slot) * B + open_valid, rem, row_elems);
                    bck(cudaGetLastError(), "zero_f16_rows_kernel");
                }
            }
        }

        // Recompute exact FP32 tail_k_min/max for Quest mode on the active last slot
        if (st.tail_k_min != nullptr) {
            const int32_t valid_in_last = (new_seq_len == 0) ? 0 : (open_valid > 0 ? open_valid : B);
            const int32_t last_slot = (target_tail_slot >= 0) ? target_tail_slot : 0;
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, stream>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, last_slot, valid_in_last);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, stream>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, last_slot, valid_in_last);
            }
            bck(cudaGetLastError(), "recompute_tail_extrema_kernel");
        }

        st.seq_len = new_seq_len;
        st.flushed_blks = full_blks;
        const long long eff = new_seq_len > 0
            ? ((new_seq_len - 1 < W * B) ? static_cast<long long>(new_seq_len - 1)
                                         : static_cast<long long>((W - 1) * B + ((new_seq_len - 1) % B)))
            : 0LL;
        set_scalars_kernel<<<1, 1, 0, stream>>>(st.d_seq_len, st.seq_len, st.d_step, st.step, st.d_eff_pos, eff);
        bck(cudaGetLastError(), "set_scalars_kernel(reseed)");
        st.archive_prefix_valid = !is_q8_hot && st.reseed_prefix && use_uva && new_seq_len > W * B;
        st.sparse_reseed_needed = false;
    }

    void launch_materialize_raw(const int8_t* ck, const int8_t* cv, const float* csk, const float* csv,
                                const half* hot_k, const half* hot_v,
                                half* dst_k, half* dst_v,
                                int32_t M_stride, int32_t row0, int32_t count,
                                int32_t flushed_rows, int32_t tail_slot, cudaStream_t ms) {
        const int32_t H = cfg.n_head_kv;
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
            const int64_t items = static_cast<int64_t>(count) * H;
            const unsigned grid = static_cast<unsigned>((items + 7) / 8);
            auto run = [&](auto td) {
                constexpr int DC = decltype(td)::value;
                materialize_range_wht4_kernel<DC><<<grid, 256, 0, ms>>>(
                    ck, cv, csk, csv, d_wht_signs,
                    hot_k, hot_v, dst_k, dst_v,
                    H, M_stride, B, row0, count, flushed_rows, tail_slot);
            };
            switch (D) {
                case 64:  run(std::integral_constant<int, 64>{});  break;
                case 128: run(std::integral_constant<int, 128>{}); break;
                case 192: run(std::integral_constant<int, 192>{}); break;
                case 256: run(std::integral_constant<int, 256>{}); break;
                case 320: run(std::integral_constant<int, 320>{}); break;
                case 512: run(std::integral_constant<int, 512>{}); break;
                default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
            }
        } else {
            const dim3 grid(static_cast<unsigned>(count), static_cast<unsigned>(H));
            materialize_range_int8_kernel<<<grid, 128, 0, ms>>>(
                ck, cv, csk, csv,
                hot_k, hot_v, dst_k, dst_v,
                H, M_stride, B, D, row0, count, flushed_rows, tail_slot);
        }
        bck(cudaGetLastError(), "materialize_range_kernel");
    }

    void launch_materialize_raw_q8(const int8_t* ck, const int8_t* cv, const float* csk, const float* csv,
                                   const int8_t* hot_k_q8, const int8_t* hot_v_q8,
                                   const half* hot_k_scale, const half* hot_v_scale,
                                   half* dst_k, half* dst_v,
                                   int32_t M_stride, int32_t row0, int32_t count,
                                   int32_t flushed_rows, int32_t tail_slot, cudaStream_t ms) {
        const int32_t H = cfg.n_head_kv;
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        if (cfg.host_quant == BasinHostQuant::kWhtInt4) {
            const int64_t items = static_cast<int64_t>(count) * H;
            const unsigned grid = static_cast<unsigned>((items + 7) / 8);
            auto run = [&](auto td) {
                constexpr int DC = decltype(td)::value;
                materialize_range_wht4_q8_kernel<DC><<<grid, 256, 0, ms>>>(
                    ck, cv, csk, csv, d_wht_signs,
                    hot_k_q8, hot_v_q8, hot_k_scale, hot_v_scale, dst_k, dst_v,
                    H, M_stride, B, row0, count, flushed_rows, tail_slot);
            };
            switch (D) {
                case 64:  run(std::integral_constant<int, 64>{});  break;
                case 128: run(std::integral_constant<int, 128>{}); break;
                case 192: run(std::integral_constant<int, 192>{}); break;
                case 256: run(std::integral_constant<int, 256>{}); break;
                case 320: run(std::integral_constant<int, 320>{}); break;
                case 512: run(std::integral_constant<int, 512>{}); break;
                default: throw std::invalid_argument("BasinKV: unsupported WHT-INT4 head_dim");
            }
        } else {
            const dim3 grid(static_cast<unsigned>(count), static_cast<unsigned>(H));
            materialize_range_int8_q8_kernel<<<grid, 128, 0, ms>>>(
                ck, cv, csk, csv,
                hot_k_q8, hot_v_q8, hot_k_scale, hot_v_scale, dst_k, dst_v,
                H, M_stride, B, D, row0, count, flushed_rows, tail_slot);
        }
        bck(cudaGetLastError(), "materialize_range_q8_kernel");
    }

    void materialize_from_host_to_hot_q8(LayerState& st, int32_t row0, int32_t count,
                                         int64_t dst_hot_row0, cudaStream_t ms) {
        if (count <= 0) return;
        const int32_t row_elems = cfg.n_head_kv * cfg.head_dim;
        const size_t  row_bytes = static_cast<size_t>(row_elems) * sizeof(half);
        const int32_t chunk_cap = std::min<int32_t>(count, 2048);
        half *tmp_k = nullptr, *tmp_v = nullptr;
        try {
            bck(cudaMalloc(&tmp_k, static_cast<size_t>(chunk_cap) * row_bytes), "mat_host_q8 tmp_k");
            bck(cudaMalloc(&tmp_v, static_cast<size_t>(chunk_cap) * row_bytes), "mat_host_q8 tmp_v");
            for (int32_t off = 0; off < count; off += chunk_cap) {
                const int32_t m = std::min(count - off, chunk_cap);
                materialize_from_host_f16(st, row0 + off, m, tmp_k, tmp_v, ms);
                const int64_t total_groups = static_cast<int64_t>(m) * (row_elems >> 5);
                copy_to_q8_rows_kernel<half><<<static_cast<unsigned>((total_groups + 7) / 8), 256, 0, ms>>>(
                    tmp_k, tmp_v, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    0, dst_hot_row0 + off, m, row_elems);
                bck(cudaGetLastError(), "copy_to_q8_rows_kernel<half>");
                bck(cudaStreamSynchronize(ms), "mat_host_q8 sync");
            }
        } catch (...) {
            (void) cudaStreamSynchronize(ms);
            if (tmp_v) (void) cudaFree(tmp_v);
            if (tmp_k) (void) cudaFree(tmp_k);
            throw;
        }
        (void) cudaFree(tmp_v);
        (void) cudaFree(tmp_k);
    }

    // Dequantize [row0, row0 + count) unconditionally from st.host_* (never reads st.hot_*).
    void materialize_from_host_f16(const LayerState& st, int32_t row0, int32_t count,
                                   half* dst_k_f16, half* dst_v_f16, cudaStream_t ms) {
        if (count <= 0) return;
        const int32_t H = cfg.n_head_kv;
        const int32_t M = cfg.max_blocks();
        const int32_t B = cfg.block_size;
        const int32_t D = cfg.head_dim;
        if (use_uva) {
            launch_materialize_raw(st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                   nullptr, nullptr, dst_k_f16, dst_v_f16,
                                   M, row0, count, row0 + count, 0, ms);
        } else {
            const int32_t row_end = row0 + count;
            const int32_t b0 = row0 / B;
            const int32_t b1 = (row_end + B - 1) / B;
            const size_t  hd = static_cast<size_t>(cfg.host_kv_dim());
            const size_t  be = static_cast<size_t>(B) * hd;
            const int32_t max_tile = std::max<int32_t>(1, stage_cap_blks / H);
            for (int32_t blk = b0; blk < b1; blk += max_tile) {
                const int32_t nb = std::min(b1 - blk, max_tile);
                for (int32_t h = 0; h < H; ++h) {
                    const size_t src_off = static_cast<size_t>(h) * static_cast<size_t>(M) + static_cast<size_t>(blk);
                    const size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(nb);
                    bck(cudaMemcpyAsync(stage_k_dev + dst_off * be, st.host_k_i8 + src_off * be,
                                        static_cast<size_t>(nb) * be, cudaMemcpyHostToDevice, ms), "non-uva mat_host k");
                    bck(cudaMemcpyAsync(stage_v_dev + dst_off * be, st.host_v_i8 + src_off * be,
                                        static_cast<size_t>(nb) * be, cudaMemcpyHostToDevice, ms), "non-uva mat_host v");
                    bck(cudaMemcpyAsync(stage_sk_dev + dst_off * B, st.host_k_scale + src_off * B,
                                        static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva mat_host sk");
                    bck(cudaMemcpyAsync(stage_sv_dev + dst_off * B, st.host_v_scale + src_off * B,
                                        static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva mat_host sv");
                }
                const int32_t tr0 = std::max(row0, blk * B);
                const int32_t tr1 = std::min(row_end, (blk + nb) * B);
                const int32_t tc  = tr1 - tr0;
                const int32_t local_row0  = tr0 - blk * B;
                const int64_t dst_row_off = static_cast<int64_t>(tr0 - row0) * H * D;
                launch_materialize_raw(stage_k_dev, stage_v_dev, stage_sk_dev, stage_sv_dev,
                                       nullptr, nullptr,
                                       dst_k_f16 + dst_row_off, dst_v_f16 + dst_row_off,
                                       nb, local_row0, tc, nb * B, 0, ms);
                bck(cudaStreamSynchronize(ms), "non-uva mat_host sync");
            }
        }
    }
};

bool basinkv_gpu_available() noexcept { return true; }

BasinKvPool::BasinKvPool() : impl_(std::make_unique<Impl>()) {}
BasinKvPool::~BasinKvPool() {
    try { destroy(); } catch (...) {}
}

void BasinKvPool::init(const BasinKvConfig& cfg) {
    destroy();
    basinkv_validate_config(cfg);
    ScopedDevice dev(cfg.device_id);

    impl_->cfg = cfg;
    const int32_t L  = cfg.n_layers;
    const int32_t Hq = cfg.n_head_q;
    const int32_t Hk = cfg.n_head_kv;
    const int32_t D  = cfg.head_dim;
    const int32_t B  = cfg.block_size;
    const int32_t W  = cfg.resident_blocks();
    const int32_t M  = cfg.max_blocks();
    const int32_t C  = cfg.transfer_cap;
    const int32_t plan_cap = std::max<int32_t>(C, kMaxTransferCap);
    const int32_t hd = cfg.host_kv_dim();

    // Probe UVA capability
    cudaDeviceProp prop{};
    bck(cudaGetDeviceProperties(&prop, cfg.device_id), "cudaGetDeviceProperties");
    impl_->use_uva = (!cfg.disable_uva) && (prop.canMapHostMemory != 0);
    if (cfg.fit_int8_scale && cfg.hot_is_q8() && !impl_->use_uva)
        throw std::invalid_argument("BasinKV: Q8_0 QSA requires UVA");
    const char* batch = std::getenv("STRATA_BASINKV_BATCH_SYNC");
    impl_->batch_sync = batch && std::strcmp(batch, "1") == 0 && !cfg.fit_int8_scale;
    const char* differential = std::getenv("STRATA_BASINKV_DIFFERENTIAL_RESEED");
    // Qwen4 QSA uses its own live FP16 window; do not infer archive provenance for it.
    const bool request_differential = differential && std::strcmp(differential, "1") == 0 &&
                                      !cfg.fit_int8_scale && cfg.local_slot_start() > 0;

    try {
        bck(cudaStreamCreateWithFlags(&impl_->bg_stream, cudaStreamNonBlocking), "bg_stream");
        bck(cudaEventCreateWithFlags(&impl_->capture_join_event, cudaEventDisableTiming), "capture_join_event");
        bck(cudaMalloc(&impl_->shared_scores, static_cast<size_t>(Hk) * M * sizeof(float)), "shared_scores");

        if (cfg.index_mode == BasinIndexMode::kSphereInt4 || cfg.host_quant == BasinHostQuant::kWhtInt4) {
            std::vector<float> signs;
            basinkv_generate_wht_signs(D, cfg.wht_seed, signs);
            bck(cudaMalloc(&impl_->d_wht_signs, static_cast<size_t>(D) * sizeof(float)), "d_wht_signs");
            bck(cudaMemcpy(impl_->d_wht_signs, signs.data(), static_cast<size_t>(D) * sizeof(float),
                           cudaMemcpyHostToDevice), "upload d_wht_signs");
        }

        impl_->layers.resize(static_cast<size_t>(L));
        const bool   is_q8_hot    = cfg.hot_is_q8();
        const size_t hot_bytes    = static_cast<size_t>(W) * B * Hk * D * sizeof(half);
        const size_t hot_q8_bytes = static_cast<size_t>(W) * B * Hk * D * sizeof(int8_t);
        const size_t hot_sc_bytes = static_cast<size_t>(W) * B * Hk * (D / 32) * sizeof(half);
        const size_t host_kv_bytes = static_cast<size_t>(Hk) * M * B * static_cast<size_t>(hd);
        const size_t host_sc_bytes = static_cast<size_t>(Hk) * M * B * sizeof(float);

        for (int32_t l = 0; l < L; ++l) {
            LayerState& st = impl_->layers[static_cast<size_t>(l)];
            if (is_q8_hot) {
                bck(cudaMalloc(&st.hot_k_q8, hot_q8_bytes), "hot_k_q8");
                bck(cudaMalloc(&st.hot_v_q8, hot_q8_bytes), "hot_v_q8");
                bck(cudaMalloc(&st.hot_k_scale, hot_sc_bytes), "hot_k_scale");
                bck(cudaMalloc(&st.hot_v_scale, hot_sc_bytes), "hot_v_scale");
                bck(cudaMemset(st.hot_k_q8, 0, hot_q8_bytes), "zero hot_k_q8");
                bck(cudaMemset(st.hot_v_q8, 0, hot_q8_bytes), "zero hot_v_q8");
                bck(cudaMemset(st.hot_k_scale, 0, hot_sc_bytes), "zero hot_k_scale");
                bck(cudaMemset(st.hot_v_scale, 0, hot_sc_bytes), "zero hot_v_scale");
            } else {
                bck(cudaMalloc(&st.hot_k, hot_bytes), "hot_k");
                bck(cudaMalloc(&st.hot_v, hot_bytes), "hot_v");
                bck(cudaMemset(st.hot_k, 0, hot_bytes), "zero hot_k");
                bck(cudaMemset(st.hot_v, 0, hot_bytes), "zero hot_v");
            }

            // Allocate pinned host KV tier; fall back cleanly to non-UVA if mapped host alloc fails
            if (impl_->use_uva) {
                const unsigned flags = cudaHostAllocMapped | cudaHostAllocPortable;
                cudaError_t ek = cudaHostAlloc(&st.host_k_i8, host_kv_bytes, flags);
                cudaError_t ev = (ek == cudaSuccess) ? cudaHostAlloc(&st.host_v_i8, host_kv_bytes, flags) : ek;
                cudaError_t esk = (ev == cudaSuccess) ? cudaHostAlloc(&st.host_k_scale, host_sc_bytes, flags) : ev;
                cudaError_t esv = (esk == cudaSuccess) ? cudaHostAlloc(&st.host_v_scale, host_sc_bytes, flags) : esk;
                if (esv == cudaSuccess) {
                    void *pk = nullptr, *pv = nullptr, *psk = nullptr, *psv = nullptr;
                    ek  = cudaHostGetDevicePointer(&pk, st.host_k_i8, 0);
                    ev  = (ek == cudaSuccess) ? cudaHostGetDevicePointer(&pv, st.host_v_i8, 0) : ek;
                    esk = (ev == cudaSuccess) ? cudaHostGetDevicePointer(&psk, st.host_k_scale, 0) : ev;
                    esv = (esk == cudaSuccess) ? cudaHostGetDevicePointer(&psv, st.host_v_scale, 0) : esk;
                    if (esv == cudaSuccess) {
                        st.dev_host_k_i8 = static_cast<decltype(st.dev_host_k_i8)>(pk);
                        st.dev_host_v_i8 = static_cast<decltype(st.dev_host_v_i8)>(pv);
                        st.dev_host_sk   = static_cast<decltype(st.dev_host_sk)>(psk);
                        st.dev_host_sv   = static_cast<decltype(st.dev_host_sv)>(psv);
                    }
                }
                if (esv != cudaSuccess) {
                    cudaGetLastError();
                    // Fall back to non-UVA across all layers
                    if (st.host_k_i8) { cudaFreeHost(st.host_k_i8); st.host_k_i8 = nullptr; }
                    if (st.host_v_i8) { cudaFreeHost(st.host_v_i8); st.host_v_i8 = nullptr; }
                    if (st.host_k_scale) { cudaFreeHost(st.host_k_scale); st.host_k_scale = nullptr; }
                    if (st.host_v_scale) { cudaFreeHost(st.host_v_scale); st.host_v_scale = nullptr; }
                    st.dev_host_k_i8 = st.dev_host_v_i8 = nullptr;
                    st.dev_host_sk = st.dev_host_sv = nullptr;
                    impl_->use_uva = false;
                }
            }
            if (!st.host_k_i8) {
                bck(cudaMallocHost(&st.host_k_i8, host_kv_bytes), "host_k_i8");
                bck(cudaMallocHost(&st.host_v_i8, host_kv_bytes), "host_v_i8");
                bck(cudaMallocHost(&st.host_k_scale, host_sc_bytes), "host_k_scale");
                bck(cudaMallocHost(&st.host_v_scale, host_sc_bytes), "host_v_scale");
            }

            if (cfg.layer_has_summary(l)) {
                if (cfg.index_mode == BasinIndexMode::kSphereInt4) {
                    bck(cudaMalloc(&st.sphere_packed, static_cast<size_t>(Hk) * M * (D / 2)), "sphere_packed");
                    bck(cudaMalloc(&st.sphere_scale,  static_cast<size_t>(Hk) * M * sizeof(float)), "sphere_scale");
                    bck(cudaMalloc(&st.sphere_radii,  static_cast<size_t>(Hk) * M * 2 * sizeof(half)), "sphere_radii");
                } else {
                    bck(cudaMalloc(&st.idx_k_min,  static_cast<size_t>(Hk) * M * D), "idx_k_min");
                    bck(cudaMalloc(&st.idx_k_max,  static_cast<size_t>(Hk) * M * D), "idx_k_max");
                    bck(cudaMalloc(&st.idx_smin,   static_cast<size_t>(Hk) * M * sizeof(float)), "idx_smin");
                    bck(cudaMalloc(&st.idx_smax,   static_cast<size_t>(Hk) * M * sizeof(float)), "idx_smax");
                    bck(cudaMalloc(&st.tail_k_min, static_cast<size_t>(Hk) * D * sizeof(float)), "tail_k_min");
                    bck(cudaMalloc(&st.tail_k_max, static_cast<size_t>(Hk) * D * sizeof(float)), "tail_k_max");
                }
            }

            const char* cache = std::getenv("STRATA_BASINKV_REUSE");
            if (cfg.fit_int8_scale && !cfg.hot_is_q8() && (!cache || !std::strcmp(cache, "1")) && W > 1) {
                bck(cudaMalloc(&st.qsa_tags, kQsaTagWords * sizeof(int)), "QSA tags");
                bck(cudaMemset(st.qsa_tags, 0, sizeof(int)), "QSA empty cache");
            }
            bck(cudaMalloc(&st.d_seq_len, sizeof(int32_t)), "d_seq_len");
            bck(cudaMalloc(&st.d_step,    sizeof(int64_t)), "d_step");
            bck(cudaMalloc(&st.d_eff_pos, sizeof(long long)), "d_eff_pos");

            bck(cudaMalloc(&st.gpu_to_cpu,         static_cast<size_t>(Hk) * W * sizeof(int32_t)), "gpu_to_cpu");
            bck(cudaMalloc(&st.cpu_to_gpu,         static_cast<size_t>(Hk) * M * sizeof(int32_t)), "cpu_to_gpu");
            bck(cudaMalloc(&st.last_selected_step, static_cast<size_t>(Hk) * W * sizeof(int64_t)), "last_selected_step");
            if (impl_->use_uva && request_differential)
                bck(cudaMalloc(&st.reseed_prefix, static_cast<size_t>(Hk) * cfg.local_slot_start()), "reseed prefix mask");
            bck(cudaMalloc(&st.src_cpu_blocks,     static_cast<size_t>(Hk) * plan_cap * sizeof(int32_t)), "src_cpu_blocks");
            bck(cudaMalloc(&st.dst_gpu_slots,      static_cast<size_t>(Hk) * plan_cap * sizeof(int32_t)), "dst_gpu_slots");
            bck(cudaMalloc(&st.admit_valid,        static_cast<size_t>(Hk) * plan_cap * sizeof(uint8_t)), "admit_valid");
            bck(cudaMalloc(&st.admitted_counter,   sizeof(uint64_t)), "admitted_counter");
            bck(cudaMalloc(&st.q_staging,          static_cast<size_t>(Hq) * D * sizeof(float)), "q_staging");

            bck(cudaEventCreateWithFlags(&st.q_ready_event, cudaEventDisableTiming), "q_ready_event");
            bck(cudaEventCreateWithFlags(&st.ready_event,   cudaEventDisableTiming), "ready_event");
        }

        if (!impl_->use_uva) {
            impl_->stage_cap_blks = std::max<int32_t>(Hk * plan_cap, Hk * std::min<int32_t>(kPrefillTile, M));
            const size_t cap = static_cast<size_t>(impl_->stage_cap_blks);
            bck(cudaMalloc(&impl_->stage_k_dev,  cap * B * static_cast<size_t>(hd)), "stage_k_dev");
            bck(cudaMalloc(&impl_->stage_v_dev,  cap * B * static_cast<size_t>(hd)), "stage_v_dev");
            bck(cudaMalloc(&impl_->stage_sk_dev, cap * B * sizeof(float)), "stage_sk_dev");
            bck(cudaMalloc(&impl_->stage_sv_dev, cap * B * sizeof(float)), "stage_sv_dev");
            bck(cudaMalloc(&impl_->stage_h_dev,  cap * sizeof(int32_t)), "stage_h_dev");
            bck(cudaMalloc(&impl_->stage_s_dev,  cap * sizeof(int32_t)), "stage_s_dev");
        }

        impl_->initialized = true;
        reset_all(nullptr);
        bck(cudaDeviceSynchronize(), "BasinKV init sync");
    } catch (...) {
        destroy();
        throw;
    }
}

void BasinKvPool::destroy() {
    if (!impl_) return;
    if (impl_->bg_stream) (void) cudaStreamSynchronize(impl_->bg_stream);
    for (auto& st : impl_->layers) {
        if (st.hot_k) cudaFree(st.hot_k);
        if (st.hot_v) cudaFree(st.hot_v);
        if (st.hot_k_q8) cudaFree(st.hot_k_q8);
        if (st.hot_v_q8) cudaFree(st.hot_v_q8);
        if (st.hot_k_scale) cudaFree(st.hot_k_scale);
        if (st.hot_v_scale) cudaFree(st.hot_v_scale);
        if (st.host_k_i8) cudaFreeHost(st.host_k_i8);
        if (st.host_v_i8) cudaFreeHost(st.host_v_i8);
        if (st.host_k_scale) cudaFreeHost(st.host_k_scale);
        if (st.host_v_scale) cudaFreeHost(st.host_v_scale);
        if (st.idx_k_min) cudaFree(st.idx_k_min);
        if (st.idx_k_max) cudaFree(st.idx_k_max);
        if (st.idx_smin) cudaFree(st.idx_smin);
        if (st.idx_smax) cudaFree(st.idx_smax);
        if (st.tail_k_min) cudaFree(st.tail_k_min);
        if (st.tail_k_max) cudaFree(st.tail_k_max);
        if (st.sphere_packed) cudaFree(st.sphere_packed);
        if (st.sphere_scale) cudaFree(st.sphere_scale);
        if (st.sphere_radii) cudaFree(st.sphere_radii);
        if (st.qsa_tags) cudaFree(st.qsa_tags);
        if (st.d_seq_len) cudaFree(st.d_seq_len);
        if (st.d_step) cudaFree(st.d_step);
        if (st.d_eff_pos) cudaFree(st.d_eff_pos);
        if (st.gpu_to_cpu) cudaFree(st.gpu_to_cpu);
        if (st.cpu_to_gpu) cudaFree(st.cpu_to_gpu);
        if (st.last_selected_step) cudaFree(st.last_selected_step);
        if (st.reseed_prefix) cudaFree(st.reseed_prefix);
        if (st.src_cpu_blocks) cudaFree(st.src_cpu_blocks);
        if (st.dst_gpu_slots) cudaFree(st.dst_gpu_slots);
        if (st.admit_valid) cudaFree(st.admit_valid);
        if (st.admitted_counter) cudaFree(st.admitted_counter);
        if (st.q_staging) cudaFree(st.q_staging);
        if (st.q_ready_event) cudaEventDestroy(st.q_ready_event);
        if (st.ready_event) cudaEventDestroy(st.ready_event);
    }
    if (impl_->prefix) cudaFree(impl_->prefix);
    impl_->prefix = nullptr;
    impl_->prefix_bytes = impl_->prefix_rows = 0;
    impl_->layers.clear();
    impl_->deferred = impl_->collecting = false;
    if (impl_->stage_k_dev) { cudaFree(impl_->stage_k_dev); impl_->stage_k_dev = nullptr; }
    if (impl_->stage_v_dev) { cudaFree(impl_->stage_v_dev); impl_->stage_v_dev = nullptr; }
    if (impl_->stage_sk_dev) { cudaFree(impl_->stage_sk_dev); impl_->stage_sk_dev = nullptr; }
    if (impl_->stage_sv_dev) { cudaFree(impl_->stage_sv_dev); impl_->stage_sv_dev = nullptr; }
    if (impl_->stage_h_dev) { cudaFree(impl_->stage_h_dev); impl_->stage_h_dev = nullptr; }
    if (impl_->stage_s_dev) { cudaFree(impl_->stage_s_dev); impl_->stage_s_dev = nullptr; }
    if (impl_->replay) { cudaFreeHost(impl_->replay); impl_->replay = nullptr; }
    if (impl_->io_scratch) cudaFree(impl_->io_scratch);
    impl_->io_scratch = nullptr;
    impl_->io_scratch_bytes = 0;
    if (impl_->shared_scores) { cudaFree(impl_->shared_scores); impl_->shared_scores = nullptr; }
    if (impl_->d_wht_signs) { cudaFree(impl_->d_wht_signs); impl_->d_wht_signs = nullptr; }
    if (impl_->capture_join_event) { cudaEventDestroy(impl_->capture_join_event); impl_->capture_join_event = nullptr; }
    if (impl_->bg_stream) { cudaStreamDestroy(impl_->bg_stream); impl_->bg_stream = nullptr; }
    impl_->bg_capture_stream.store(Impl::kNoCapture, std::memory_order_release);
    impl_->initialized = false;
    impl_->use_uva = false;
}

bool BasinKvPool::is_initialized() const noexcept { return impl_ && impl_->initialized; }
bool BasinKvPool::is_using_uva() const noexcept { return impl_ && impl_->use_uva; }
const BasinKvConfig& BasinKvPool::config() const noexcept { return impl_->cfg; }
BasinKvFootprint BasinKvPool::footprint() const noexcept {
    auto fp = basinkv_estimate_footprint(impl_->cfg);
    fp.gpu_hot_kv_bytes += impl_->prefix_bytes;
    fp.gpu_total_bytes += impl_->prefix_bytes;
    fp.gpu_total_bytes += impl_->io_scratch_bytes;
    if (impl_->replay) fp.host_pinned_bytes += impl_->layers.size() * sizeof(Impl::ReplayState);
    for (const auto& layer : impl_->layers)
        if (layer.reseed_prefix) {
            const size_t bytes = static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.local_slot_start();
            fp.gpu_meta_bytes += bytes;
            fp.gpu_total_bytes += bytes;
        }
    return fp;
}

BasinHotQuant BasinKvPool::hot_quant() const noexcept {
    return impl_ ? impl_->cfg.hot_quant : BasinHotQuant::kF16;
}
uint16_t* BasinKvPool::hot_k(int32_t layer) const noexcept {
    return reinterpret_cast<uint16_t*>(impl_->layers[static_cast<size_t>(layer)].hot_k);
}
uint16_t* BasinKvPool::hot_v(int32_t layer) const noexcept {
    return reinterpret_cast<uint16_t*>(impl_->layers[static_cast<size_t>(layer)].hot_v);
}
int8_t* BasinKvPool::hot_k_q8(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].hot_k_q8;
}
int8_t* BasinKvPool::hot_v_q8(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].hot_v_q8;
}
uint16_t* BasinKvPool::hot_k_scale(int32_t layer) const noexcept {
    return reinterpret_cast<uint16_t*>(impl_->layers[static_cast<size_t>(layer)].hot_k_scale);
}
uint16_t* BasinKvPool::hot_v_scale(int32_t layer) const noexcept {
    return reinterpret_cast<uint16_t*>(impl_->layers[static_cast<size_t>(layer)].hot_v_scale);
}
const long long* BasinKvPool::d_eff_pos(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].d_eff_pos;
}
const int32_t* BasinKvPool::d_gpu_to_cpu(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].gpu_to_cpu;
}
int64_t BasinKvPool::effective_pos(int64_t pos) const noexcept {
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t B = impl_->cfg.block_size;
    const int64_t res = static_cast<int64_t>(W) * B;
    return (pos < res) ? pos : (static_cast<int64_t>(W - 1) * B + (pos % B));
}
int32_t BasinKvPool::seq_len(int32_t layer) const noexcept {
    return impl_->layers[static_cast<size_t>(layer)].seq_len;
}
int32_t BasinKvPool::resident_tokens() const noexcept { return impl_->cfg.resident_tokens(); }

void BasinKvPool::wait_layer_ready(int32_t layer, void* main_stream) {
    impl_->validate_layer(layer);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    if (!st.lookahead_pending) return;
    ScopedDevice dev(impl_->cfg.device_id);
    bck(cudaStreamWaitEvent(to_stream(main_stream), st.ready_event, 0), "wait_layer_ready");
    st.lookahead_pending = false;
}

void BasinKvPool::join_all_pending(void* main_stream) {
    if (!impl_->initialized) return;
    ScopedDevice dev(impl_->cfg.device_id);
    for (int32_t l = 0; l < impl_->cfg.n_layers; ++l) {
        if (impl_->layers[static_cast<size_t>(l)].lookahead_pending) {
            bck(cudaStreamWaitEvent(to_stream(main_stream), impl_->layers[static_cast<size_t>(l)].ready_event, 0),
                "join_all_pending");
            impl_->layers[static_cast<size_t>(l)].lookahead_pending = false;
        }
    }
}

void BasinKvPool::join_bg_in_capture(void* main_stream) {
    if (!impl_->initialized) return;
    const uintptr_t cur = impl_->bg_capture_stream.load(std::memory_order_acquire);
    if (cur == Impl::kNoCapture) return;
    ScopedDevice dev(impl_->cfg.device_id);
    bck(cudaEventRecord(impl_->capture_join_event, impl_->bg_stream), "join_bg_in_capture record");
    bck(cudaStreamWaitEvent(to_stream(main_stream), impl_->capture_join_event, 0), "join_bg_in_capture wait");
    impl_->bg_capture_stream.store(Impl::kNoCapture, std::memory_order_release);
}

void BasinKvPool::mark_device_state_dirty() noexcept {
    if (!impl_) return;
    for (auto& st : impl_->layers) {
        st.device_state_dirty = true;
        st.archive_prefix_valid = false;
    }
}

void BasinKvPool::sync_host_state(void* main_stream) {
    if (!impl_->initialized) return;
    ScopedDevice dev(impl_->cfg.device_id);
    if (impl_->batch_sync && std::count_if(impl_->layers.begin(), impl_->layers.end(),
            [](const LayerState& st) { return st.device_state_dirty; }) > 1) {
        impl_->sync_replay(to_stream(main_stream));
        return;
    }
    for (int32_t l = 0; l < impl_->cfg.n_layers; ++l) impl_->sync_layer_if_dirty(l, to_stream(main_stream));
}

void BasinKvPool::sync_background() {
    if (!impl_->initialized || !impl_->bg_stream) return;
    ScopedDevice dev(impl_->cfg.device_id);
    bck(cudaStreamSynchronize(impl_->bg_stream), "sync_background");
    for (auto& st : impl_->layers) st.lookahead_pending = false;
}

void BasinKvPool::reset_layer(int32_t layer, void* main_stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    st.archive_prefix_valid = false;

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t B = impl_->cfg.block_size;
    const int32_t D = impl_->cfg.head_dim;

    const int64_t g2c_n = static_cast<int64_t>(H) * W;
    const int64_t c2g_n = static_cast<int64_t>(H) * M;
    fill_i32_kernel<<<static_cast<unsigned>((g2c_n + 255) / 256), 256, 0, ms>>>(st.gpu_to_cpu, g2c_n, -1);
    fill_i32_kernel<<<static_cast<unsigned>((c2g_n + 255) / 256), 256, 0, ms>>>(st.cpu_to_gpu, c2g_n, -1);
    bck(cudaMemsetAsync(st.last_selected_step, 0, static_cast<size_t>(g2c_n) * sizeof(int64_t), ms), "reset lrs");
    bck(cudaMemsetAsync(st.admitted_counter, 0, sizeof(uint64_t), ms), "reset admitted");
    if (st.tail_k_min) {
        bck(cudaMemsetAsync(st.tail_k_min, 0, static_cast<size_t>(H) * D * sizeof(float), ms), "reset tail_min");
        bck(cudaMemsetAsync(st.tail_k_max, 0, static_cast<size_t>(H) * D * sizeof(float), ms), "reset tail_max");
    }
    if (impl_->cfg.hot_is_q8()) {
        const size_t q8_bytes = static_cast<size_t>(W) * B * H * D;
        const size_t sc_bytes = static_cast<size_t>(W) * B * H * (D / 32) * sizeof(half);
        bck(cudaMemsetAsync(st.hot_k_q8, 0, q8_bytes, ms), "reset hot_k_q8");
        bck(cudaMemsetAsync(st.hot_v_q8, 0, q8_bytes, ms), "reset hot_v_q8");
        bck(cudaMemsetAsync(st.hot_k_scale, 0, sc_bytes, ms), "reset hot_k_scale");
        bck(cudaMemsetAsync(st.hot_v_scale, 0, sc_bytes, ms), "reset hot_v_scale");
    } else {
        bck(cudaMemsetAsync(st.hot_k, 0, static_cast<size_t>(W) * B * H * D * sizeof(half), ms), "reset hot_k");
        bck(cudaMemsetAsync(st.hot_v, 0, static_cast<size_t>(W) * B * H * D * sizeof(half), ms), "reset hot_v");
    }
    set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, 0, st.d_step, 0, st.d_eff_pos, 0);
    bck(cudaGetLastError(), "reset_layer kernels");

    if (st.qsa_tags) bck(cudaMemsetAsync(st.qsa_tags, 0, sizeof(int), ms), "reset QSA tags");
    st.publish_mirror(0, ms);
    st.seq_len = 0;
    st.flushed_blks = 0;
    st.step = 0;
    st.lookahead_pending = false;
    st.device_state_dirty = false;
}

void BasinKvPool::reset_all(void* main_stream) {
    if (!impl_->initialized) return;
    for (int32_t l = 0; l < impl_->cfg.n_layers; ++l) reset_layer(l, main_stream);
}

void BasinKvPool::truncate_layer(int32_t layer, int32_t new_seq_len, void* main_stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->sync_layer_if_dirty(layer, ms);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    impl_->ensure_completed_tail_flushed(st, ms);

    if (new_seq_len <= 0) {
        reset_layer(layer, main_stream);
        return;
    }
    if (new_seq_len >= st.seq_len) return;
    st.archive_prefix_valid = false;

    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t row_elems = H * D;
    const int32_t new_full_blks = new_seq_len / B;
    const int32_t new_open      = new_seq_len % B;
    // A partially retained block will be quantized again when it fills.
    st.publish_mirror(std::min(st.mirrored_rows, new_full_blks * B), ms);
    const int32_t old_full_blks = st.flushed_blks;

    // Fast path A: lossless short-context rollback (`st.seq_len <= W * B`).
    // All rows `[0 .. new_seq_len)` already reside untouched in the hot slab -- never
    // overwrite them from quantized host KV, preserving 100% bit-identicality!
    const bool is_q8_hot = impl_->cfg.hot_is_q8();
    if (st.seq_len <= W * B) {
        if (new_open > 0) {
            const int32_t rem = B - new_open;
            const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
            if (is_q8_hot) {
                zero_q8_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    static_cast<int64_t>(new_full_blks) * B + new_open, rem, row_elems);
            } else {
                zero_f16_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.hot_v, static_cast<int64_t>(new_full_blks) * B + new_open, rem, row_elems);
            }
            bck(cudaGetLastError(), "truncate(short) zero tail");
        }
        if (impl_->use_uva) {
            impl_->rebuild_device_page_tables(st, new_seq_len, false, ms);
        } else {
            const int32_t n_blks = (new_seq_len + B - 1) / B;
            std::vector<int32_t> g2c(static_cast<size_t>(H) * W, -1);
            std::vector<int32_t> c2g(static_cast<size_t>(H) * M, -1);
            std::vector<int64_t> lrs(static_cast<size_t>(H) * W, st.step);
            for (int32_t h = 0; h < H; ++h) {
                for (int32_t b = 0; b < n_blks; ++b) {
                    g2c[static_cast<size_t>(h) * W + b] = b;
                    c2g[static_cast<size_t>(h) * M + b] = b;
                }
            }
            bck(cudaMemcpyAsync(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "trunc short g2c");
            bck(cudaMemcpyAsync(st.cpu_to_gpu, c2g.data(), c2g.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "trunc short c2g");
            bck(cudaMemcpyAsync(st.last_selected_step, lrs.data(), lrs.size() * sizeof(int64_t), cudaMemcpyHostToDevice, ms), "trunc short lrs");
        }
        if (st.tail_k_min != nullptr) {
            const int32_t last_blk = (new_seq_len - 1) / B;
            const int32_t valid_in_last = new_open > 0 ? new_open : B;
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            }
            bck(cudaGetLastError(), "truncate(short) tail extrema");
        }
        st.seq_len = new_seq_len;
        st.flushed_blks = new_full_blks;
        set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, st.seq_len, st.d_step, st.step,
                                            st.d_eff_pos, static_cast<long long>(new_seq_len - 1));
        bck(cudaGetLastError(), "truncate(short) scalars");
        return;
    }

    // Fast path B: long-context intra-tail rollback (same open block, e.g. speculative decode rejection).
    // Sink, sparse, and local ring slots + page tables are already 100% valid -- zero host sync or reseed needed!
    if (new_seq_len > W * B && new_full_blks == old_full_blks && new_open > 0) {
        const int32_t tslot = impl_->cfg.tail_slot();
        const int32_t rem = B - new_open;
        const int64_t ztot = static_cast<int64_t>(rem) * row_elems;
        if (is_q8_hot) {
            zero_q8_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                static_cast<int64_t>(tslot) * B + new_open, rem, row_elems);
        } else {
            zero_f16_rows_kernel<<<static_cast<unsigned>((ztot + 255) / 256), 256, 0, ms>>>(
                st.hot_k, st.hot_v, static_cast<int64_t>(tslot) * B + new_open, rem, row_elems);
        }
        if (st.tail_k_min != nullptr) {
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, tslot, new_open);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, tslot, new_open);
            }
        }
        st.seq_len = new_seq_len;
        const long long eff = static_cast<long long>(W - 1) * B + (new_open - 1);
        set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, st.seq_len, st.d_step, st.step, st.d_eff_pos, eff);
        bck(cudaGetLastError(), "truncate(intra-tail)");
        return;
    }

    // Where do the `new_open` rows of block `new_full_blks` live right now?
    // Case A: `new_full_blks < old_full_blks` => block `new_full_blks` is ALREADY flushed in host KV!
    //         Decompress it via materialize into hot_k/hot_v[target_tail_slot], then re-seed!
    // Case B: `new_full_blks == old_full_blks` => block `new_full_blks` is still the current unsealed open tail!
    int32_t tail_from_slot = -1;
    if (new_open > 0) {
        if (new_full_blks == old_full_blks) {
            tail_from_slot = (st.seq_len <= W * B) ? new_full_blks : impl_->cfg.tail_slot();
        } else {
            // Reconstruct the truncated partial block `[new_full_blks * B .. new_seq_len)` from host KV into tail_slot
            const int32_t dst_slot = (new_seq_len <= W * B) ? new_full_blks : impl_->cfg.tail_slot();
            if (is_q8_hot) {
                impl_->materialize_from_host_to_hot_q8(st, new_full_blks * B, new_open,
                                                       static_cast<int64_t>(dst_slot) * B, ms);
            } else {
                const int64_t dst_off = static_cast<int64_t>(dst_slot) * B * row_elems;
                materialize_range_f16(layer, new_full_blks * B, new_open,
                                      reinterpret_cast<uint16_t*>(st.hot_k + dst_off),
                                      reinterpret_cast<uint16_t*>(st.hot_v + dst_off), main_stream);
            }
            tail_from_slot = dst_slot;
        }
    }
    impl_->rebuild_hot_slab_for_len(layer, new_seq_len, /*preserve_sparse=*/true, tail_from_slot, ms);
}

void BasinKvPool::truncate_all(int32_t new_seq_len, void* main_stream) {
    if (!impl_->initialized) return;
    for (int32_t l = 0; l < impl_->cfg.n_layers; ++l) truncate_layer(l, new_seq_len, main_stream);
}

void BasinKvPool::append_prefill_chunk_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                           int32_t start_pos, int32_t n_tokens, void* main_stream) {
    impl_->validate_layer(layer);
    if (n_tokens <= 0) return;
    if (!k_f32 || !v_f32) throw std::invalid_argument("BasinKV: null prefill k/v pointer");
    if (start_pos < 0 || start_pos + n_tokens > impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: prefill chunk exceeds max_seq_len");

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    // A prior long reseed proves archive equality. Never infer it from block IDs alone.
    const bool differential = start_pos == st.seq_len && st.archive_prefix_valid;
    if (start_pos < st.seq_len) {
        truncate_layer(layer, start_pos, main_stream);
    } else if (start_pos > st.seq_len) {
        throw std::invalid_argument("BasinKV: non-contiguous prefill chunk (start_pos > seq_len)");
    } else {
        impl_->ensure_completed_tail_flushed(st, ms);
    }
    st.archive_prefix_valid = false;

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t B = impl_->cfg.block_size;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t row_elems = H * D;
    const int32_t end_pos = start_pos + n_tokens;

    int32_t cur_pos = start_pos;
    int32_t in_off  = 0;

    const bool is_q8_hot = impl_->cfg.hot_is_q8();

    // 1) If starting mid-block (`cur_pos % B != 0`), finish (or extend) the open tail block in hot slab
    if (cur_pos % B != 0) {
        const int32_t blk = cur_pos / B;
        const int32_t off = cur_pos - blk * B;
        const int32_t take = std::min(n_tokens, B - off);
        const int32_t slot = (blk < W) ? blk : impl_->cfg.tail_slot();
        if (is_q8_hot) {
            const int64_t tg = static_cast<int64_t>(take) * (row_elems >> 5);
            copy_to_q8_rows_kernel<float><<<static_cast<unsigned>((tg + 7) / 8), 256, 0, ms>>>(
                k_f32, v_f32, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                in_off, static_cast<int64_t>(slot) * B + off, take, row_elems);
            bck(cudaGetLastError(), "copy_to_q8_rows(mid-block)");
        } else {
            const int64_t tot = static_cast<int64_t>(take) * row_elems;
            copy_f32_to_f16_rows_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                k_f32, v_f32, st.hot_k, st.hot_v, in_off, static_cast<int64_t>(slot) * B + off, take, row_elems);
            bck(cudaGetLastError(), "copy_f32_to_f16_rows(mid-block)");
        }
        cur_pos += take;
        in_off  += take;
        if (cur_pos % B == 0) {
            // That open block just completed -> flush to host & seal index!
            impl_->launch_seal_hot_slot(st, slot, blk, ms);
            st.flushed_blks = blk + 1;
        }
    }

    // 2) Bulk-quantize & seal all complete blocks wholly inside the remaining chunk
    const int32_t rem_full_blks = (end_pos - cur_pos) / B;
    if (rem_full_blks > 0) {
        const int32_t blk0 = cur_pos / B;
        impl_->launch_seal_prefill_blocks(st, k_f32, v_f32, blk0, rem_full_blks, in_off, ms);
        // Fast path when still wholly inside short context (`end_pos <= W * B`): copy FP32 -> hot slab
        // DIRECTLY (no host-tier roundtrip!) so short-context hot slab is bit-identical to dense KV!
        if (end_pos <= W * B) {
            const int32_t copy_rows = rem_full_blks * B;
            if (is_q8_hot) {
                const int64_t tg = static_cast<int64_t>(copy_rows) * (row_elems >> 5);
                copy_to_q8_rows_kernel<float><<<static_cast<unsigned>((tg + 7) / 8), 256, 0, ms>>>(
                    k_f32, v_f32, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    in_off, cur_pos, copy_rows, row_elems);
                bck(cudaGetLastError(), "copy_to_q8_rows(short)");
            } else {
                const int64_t tot = static_cast<int64_t>(copy_rows) * row_elems;
                copy_f32_to_f16_rows_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    k_f32, v_f32, st.hot_k, st.hot_v, in_off, cur_pos, copy_rows, row_elems);
                bck(cudaGetLastError(), "copy_f32_to_f16_rows(short)");
            }
        }
        cur_pos += rem_full_blks * B;
        in_off  += rem_full_blks * B;
        st.flushed_blks = blk0 + rem_full_blks;
    }

    // 3) Trailing partial open block `[cur_pos .. end_pos)`
    const int32_t tail_rem = end_pos - cur_pos;
    int32_t open_slot = -1;
    if (tail_rem > 0) {
        const int32_t blk = cur_pos / B;
        open_slot = (end_pos <= W * B) ? blk : impl_->cfg.tail_slot();
        if (is_q8_hot) {
            const int64_t tg = static_cast<int64_t>(tail_rem) * (row_elems >> 5);
            copy_to_q8_rows_kernel<float><<<static_cast<unsigned>((tg + 7) / 8), 256, 0, ms>>>(
                k_f32, v_f32, st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                in_off, static_cast<int64_t>(open_slot) * B, tail_rem, row_elems);
            bck(cudaGetLastError(), "copy_to_q8_rows(tail)");
        } else {
            const int64_t tot = static_cast<int64_t>(tail_rem) * row_elems;
            copy_f32_to_f16_rows_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                k_f32, v_f32, st.hot_k, st.hot_v, in_off, static_cast<int64_t>(open_slot) * B, tail_rem, row_elems);
            bck(cudaGetLastError(), "copy_f32_to_f16_rows(tail)");
        }
    }

    // 4) Maintain page tables & hot slab cleanly
    if (end_pos <= W * B) {
        // Short context: hot slab already has direct rows `[0 .. end_pos)` without any host-tier roundtrip!
        // Just update page tables, tail extrema, and device scalars.
        if (impl_->use_uva) {
            impl_->rebuild_device_page_tables(st, end_pos, false, ms);
        } else {
            const int32_t n_blks = (end_pos + B - 1) / B;
            const int32_t M = impl_->cfg.max_blocks();
            std::vector<int32_t> g2c(static_cast<size_t>(H) * W, -1);
            std::vector<int32_t> c2g(static_cast<size_t>(H) * M, -1);
            std::vector<int64_t> lrs(static_cast<size_t>(H) * W, st.step);
            for (int32_t h = 0; h < H; ++h) {
                for (int32_t b = 0; b < n_blks; ++b) {
                    g2c[static_cast<size_t>(h) * W + b] = b;
                    c2g[static_cast<size_t>(h) * M + b] = b;
                }
            }
            bck(cudaMemcpyAsync(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "short g2c");
            bck(cudaMemcpyAsync(st.cpu_to_gpu, c2g.data(), c2g.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ms), "short c2g");
            bck(cudaMemcpyAsync(st.last_selected_step, lrs.data(), lrs.size() * sizeof(int64_t), cudaMemcpyHostToDevice, ms), "short lrs");
        }
        if (st.tail_k_min != nullptr) {
            const int32_t last_blk = (end_pos - 1) / B;
            const int32_t valid_in_last = (end_pos % B == 0) ? B : (end_pos % B);
            const int64_t tot = static_cast<int64_t>(H) * D;
            if (is_q8_hot) {
                recompute_tail_extrema_q8_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_k_scale, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            } else {
                recompute_tail_extrema_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k, st.tail_k_min, st.tail_k_max, H, B, D, last_blk, valid_in_last);
            }
            bck(cudaGetLastError(), "recompute_tail_extrema(short)");
        }
        st.seq_len = end_pos;
        set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, st.seq_len, st.d_step, st.step,
                                            st.d_eff_pos, static_cast<long long>(end_pos - 1));
        bck(cudaGetLastError(), "set_scalars(short)");
    } else {
        // Long context (> W * B): rebuild canonical zero-hole hot slab (sink + preserved/backfilled sparse + ring + tail)
        impl_->rebuild_hot_slab_for_len(layer, end_pos, /*preserve_sparse=*/true,
                                        (tail_rem > 0) ? open_slot : -1, ms, differential);
    }
}

void BasinKvPool::qsa_tree(int layer, const long long* at, const int* rows, const int* steps, const int* owner,
                           int n, uint16_t* keys, uint16_t* values, void* stream,
                           const float* k, const float* v) {
    const auto& c = impl_->cfg;
    auto& a = impl_->layers.at(layer);
    if (c.hot_is_q8()) {
        if (!k || !v || !at || !steps || !owner || !rows || !impl_->use_uva || !c.fit_int8_scale ||
            c.host_quant != BasinHostQuant::kInt8 || c.head_dim != 256 || c.n_head_kv != 2 || c.block_size != 16)
            throw std::logic_error("incompatible Q8_0 QSA tree");
        const int width = c.n_head_kv * c.head_dim;
        const auto ms = to_stream(stream);
        copy_to_q8_rows_kernel<float, false, true><<<n * width / 256, 256, 0, ms>>>(
            k, v, nullptr, nullptr, nullptr, nullptr, 0, 0, n, width, at, 0, 0,
            reinterpret_cast<half*>(keys), reinterpret_cast<half*>(values));
        bck(cudaGetLastError(), "preview Q8_0 QSA branches");
        materialize_range_int8_q8_kernel<true, true><<<dim3(2052, c.n_head_kv, n), 128, 0, ms>>>(
            a.dev_host_k_i8, a.dev_host_v_i8, a.dev_host_sk, a.dev_host_sv,
            a.hot_k_q8, a.hot_v_q8, a.hot_k_scale, a.hot_v_scale,
            reinterpret_cast<half*>(keys), reinterpret_cast<half*>(values), c.n_head_kv, c.max_blocks(),
            c.block_size, c.head_dim, 0, 0, 0, 0, rows, 0, at, c.resident_blocks(), impl_->mirror(layer), steps, owner);
        bck(cudaGetLastError(), "stage Q8_0 QSA tree history");
        return;
    }
    materialize_range_int8_kernel<true, true><<<dim3(513, c.n_head_kv, n), 128, 0, to_stream(stream)>>>(
        a.dev_host_k_i8, a.dev_host_v_i8, a.dev_host_sk, a.dev_host_sv, a.hot_k, a.hot_v,
        reinterpret_cast<half*>(keys), reinterpret_cast<half*>(values), c.n_head_kv, c.max_blocks(),
        c.block_size, c.head_dim, 0, 0, 0, 0, rows, 0, at, c.resident_blocks(), a.qsa_tags,
        impl_->mirror(layer), steps, owner);
    bck(cudaGetLastError(), "stage QSA tree union");
}

void BasinKvPool::qsa_window(int layer, const long long* at, const int* ids, const int* steps,
                             int* owner, int pools, int n, const float* k, const float* v,
                             uint16_t* keys, uint16_t* vals, void* stream) {
    if (impl_->cfg.hot_is_q8()) throw std::logic_error("BasinKV device QSA requires FP16 hot rows");
    const auto& c = impl_->cfg;
    auto& a = impl_->layers.at(layer);
    auto st = to_stream(stream);
    bck(cudaMemsetAsync(owner, 0x7f, pools * sizeof(int), st), "clear QSA owners");
    qsa_window_rows<<<n, 256, 0, st>>>(at, ids, steps, owner, k, v, a.hot_k, a.hot_v,
        reinterpret_cast<half*>(keys), reinterpret_cast<half*>(vals), c.n_head_kv * c.head_dim,
        c.block_size, c.resident_blocks());
    qsa_tree(layer, at, ids, steps, owner, n, keys, vals, stream);
}

void BasinKvPool::qsa_finish_window(int layer, const long long* at, int n, const int* last_ids,
                                    uint16_t* keys, uint16_t* vals, void* stream) {
    if (impl_->cfg.hot_is_q8()) throw std::logic_error("BasinKV device QSA requires FP16 hot rows");
    const auto& c = impl_->cfg;
    auto& a = impl_->layers.at(layer);
    a.archive_prefix_valid = false;
    auto st = to_stream(stream);
    const int H = c.n_head_kv, M = c.max_blocks(), B = c.block_size, W = c.resident_blocks();
    auto* dk = reinterpret_cast<half*>(keys);
    auto* dv = reinterpret_cast<half*>(vals);
    qsa_seal<<<H, 256, 0, st>>>(a.hot_k, a.hot_v, a.dev_host_k_i8, a.dev_host_v_i8,
        a.dev_host_sk, a.dev_host_sv, n - 1, at, H, M, B, W, 256, c.fit_int8_scale, B);
    qsa_refresh_sealed<<<dim3(B, H), 32, 0, st>>>(at, n, a.dev_host_k_i8, a.dev_host_v_i8,
        a.dev_host_sk, a.dev_host_sv, dk, dv, H, M, B);
    if (a.qsa_tags)
        remember_qsa<<<std::min(512, (W - 1) * B / 4), 256, 0, st>>>(
            last_ids, a.qsa_tags, dk, dv, a.hot_k, a.hot_v, H * 256, n - 1, at, B, W);
    bck(cudaGetLastError(), "finish QSA window");
}

void BasinKvPool::qsa_open_row(int layer, const float* k, const float* v, int pos, void* stream) {
    const auto& c = impl_->cfg;
    if ((pos + 1) % c.block_size == 0) throw std::logic_error("tree cannot seal QSA block");
    auto& a = impl_->layers.at(layer);
    a.archive_prefix_valid = false;
    if (c.hot_is_q8()) {
        const int width = c.n_head_kv * c.head_dim;
        copy_to_q8_rows_kernel<float, true><<<(width + 255) / 256, 256, 0, to_stream(stream)>>>(
            k, v, a.hot_k_q8, a.hot_v_q8, a.hot_k_scale, a.hot_v_scale, 0, pos, 1, width,
            nullptr, c.block_size, c.resident_blocks());
        bck(cudaGetLastError(), "publish Q8_0 QSA tree row");
        return;
    }
    qsa_write<<<1, 256, 0, to_stream(stream)>>>(a.hot_k, a.hot_v, k, v, pos, nullptr,
        c.n_head_kv * c.head_dim, c.block_size, c.resident_blocks());
    bck(cudaGetLastError(), "publish QSA tree row");
}

void BasinKvPool::qsa_row(int layer, const float* k, const float* v, int pos, const long long* live,
                          const int* rows, uint16_t* keys, uint16_t* values, void* stream, QsaQ8View* direct) {
    const auto& c = impl_->cfg;
    if (!impl_->use_uva || c.host_quant != BasinHostQuant::kInt8 || (live && !rows))
        throw std::logic_error("QSA device decode requires UVA INT8 and live sparse IDs during replay");
    auto& a = impl_->layers.at(layer);
    a.archive_prefix_valid = false;
    auto ms = to_stream(stream);
    const int H = c.n_head_kv, M = c.max_blocks(), B = c.block_size, W = c.resident_blocks(), D = c.head_dim;
    if (direct && (!c.hot_is_q8() || H != 2 || D != 256 || B != 16 || !live || !rows))
        throw std::logic_error("incompatible QSA direct verification view");
    if (c.hot_is_q8()) {
        // A captured graph reads its position at launch. Never reuse the
        // FP16 group cache here: the active slab contains codes and scales.
        if (!c.fit_int8_scale) throw std::logic_error("Q8_0 QSA requires fitted scales");
        copy_to_q8_rows_kernel<float, true><<<(H * D + 255) / 256, 256, 0, ms>>>(
            k, v, a.hot_k_q8, a.hot_v_q8, a.hot_k_scale, a.hot_v_scale, 0, pos, 1, H * D, live, B, W);
        qsa_seal_q8<<<H, 256, 0, ms>>>(a.hot_k_q8, a.hot_v_q8, a.hot_k_scale, a.hot_v_scale,
            a.dev_host_k_i8, a.dev_host_v_i8, a.dev_host_sk, a.dev_host_sv, 0, 0, B, H, M, B, D, pos, live, W);
        if (direct) {
            bck(cudaGetLastError(), "BasinKV direct Q8_0 QSA row");
            const auto mirror = impl_->mirror(layer);
            *direct = {{a.dev_host_k_i8, a.dev_host_v_i8, a.dev_host_sk, a.dev_host_sv, M * B},
                       {mirror.k, mirror.v, mirror.sk, mirror.sv, mirror.capacity}, mirror.sealed,
                       a.hot_k_q8, a.hot_v_q8, reinterpret_cast<const uint16_t*>(a.hot_k_scale),
                       reinterpret_cast<const uint16_t*>(a.hot_v_scale), live, pos, W};
            return;
        }
        if (rows || pos >= W * B) {
            static const bool warp_q8 = [] {
                const char* v = std::getenv("STRATA_BASINKV_Q8_WARP");
                return v && !std::strcmp(v, "1");
            }();
            // The archive and hot slab are allocation bases. Only caller-owned
            // staging buffers can start at an unaligned offset.
            const bool packed = warp_q8 && D == 256 && !((uintptr_t(keys) | uintptr_t(values)) & 15u);
            if (packed) {
                static const int logged = std::fprintf(stderr, "BasinKV CUDA: Q8 warp gather active\n");
                (void) logged;
            }
            materialize_range_int8_q8_kernel<true><<<dim3(rows ? 2051 : pos + 1, H), packed ? 32 : 128, 0, ms>>>(
                a.dev_host_k_i8, a.dev_host_v_i8, a.dev_host_sk, a.dev_host_sv,
                a.hot_k_q8, a.hot_v_q8, a.hot_k_scale, a.hot_v_scale,
                reinterpret_cast<half*>(keys), reinterpret_cast<half*>(values), H, M, B, D,
                0, 0, 0, 0, rows, pos + 1, live, W, impl_->mirror(layer));
        }
        bck(cudaGetLastError(), "BasinKV Q8_0 QSA row");
        return;
    }
    // Speculation only touches rows after the sealed prompt prefix.
    // Restoring an older checkpoint invalidates the mirror in load_qsa_state.
    qsa_write<<<1, 256, 0, ms>>>(a.hot_k, a.hot_v, k, v, pos, live, H * D, B, W);
    qsa_seal<<<H, 256, 0, ms>>>(a.hot_k, a.hot_v, a.dev_host_k_i8, a.dev_host_v_i8,
        a.dev_host_sk, a.dev_host_sv, pos, live, H, M, B, W, D, c.fit_int8_scale, B);
    bck(cudaGetLastError(), "BasinKV QSA append");
    if (!rows && pos < W * B) return; // Dense attention reads the resident FP16 rows directly.
    materialize_range_int8_kernel<true><<<dim3(rows ? 2051 : pos + 1, H), D == 256 ? 32 : 128, 0, ms>>>(
        a.dev_host_k_i8, a.dev_host_v_i8, a.dev_host_sk, a.dev_host_sv, a.hot_k, a.hot_v,
        reinterpret_cast<half*>(keys), reinterpret_cast<half*>(values), H, M, B, D,
        0, 0, 0, 0, rows, pos + 1, live, W, rows ? a.qsa_tags : nullptr, impl_->mirror(layer));
    if (rows && a.qsa_tags)
        remember_qsa<<<std::min(512, (W - 1) * B / 4), 256, 0, ms>>>(
            rows, a.qsa_tags, reinterpret_cast<half*>(keys), reinterpret_cast<half*>(values),
            a.hot_k, a.hot_v, H * D, pos, live, B, W);
    bck(cudaGetLastError(), "BasinKV QSA row");
}

// A single prompt row must seal immediately too. Device decode can start
// on the next row without running the host decoder's lazy flush.
void BasinKvPool::append_qsa_token(int layer, const float* k, const float* v, int pos, void* stream) {
    auto& a = impl_->layers.at(layer);
    const auto& c = impl_->cfg;
    if (!c.fit_int8_scale || !impl_->use_uva || pos != a.seq_len || pos >= c.max_seq_len)
        throw std::logic_error("non-contiguous QSA append");
    a.archive_prefix_valid = false;
    const int H = c.n_head_kv, D = c.head_dim, B = c.block_size, W = c.resident_blocks();
    auto ms = to_stream(stream);
    if (c.hot_is_q8()) {
        const int slot = std::min(pos / B, W - 1);
        copy_to_q8_rows_kernel<float><<<(H * D + 255) / 256, 256, 0, ms>>>(
            k, v, a.hot_k_q8, a.hot_v_q8, a.hot_k_scale, a.hot_v_scale, 0, slot * B + pos % B, 1, H * D);
        if ((pos + 1) % B == 0) impl_->seal_q8_archive(a, slot, pos / B, B, ms);
    } else {
        qsa_write<<<1, 256, 0, ms>>>(a.hot_k, a.hot_v, k, v, pos, nullptr, H * D, B, W);
        if ((pos + 1) % B == 0)
            qsa_seal<<<H, 256, 0, ms>>>(a.hot_k, a.hot_v, a.dev_host_k_i8, a.dev_host_v_i8,
                a.dev_host_sk, a.dev_host_sv, pos, nullptr, H, c.max_blocks(), B, W, D, true, B);
    }
    bck(cudaGetLastError(), "append QSA prompt row");
    a.seq_len = pos + 1;
    a.flushed_blks = a.seq_len / B;
}

// A verification pair can write one row beyond the accepted end. Only
// complete blocks before pos are immutable. The next append replaces the
// speculative tail and reseals it if necessary.
void BasinKvPool::resume_qsa(int pos, void* stream) {
    const auto& c = impl_->cfg;
    if (!c.fit_int8_scale || pos < 0 || pos > c.max_seq_len)
        throw std::invalid_argument("invalid QSA resume position");
    for (auto& a : impl_->layers) {
        a.archive_prefix_valid = false;
        a.seq_len = pos;
        a.flushed_blks = pos / c.block_size;
        a.publish_mirror(std::min(a.mirrored_rows, a.flushed_blks * c.block_size), to_stream(stream));
        a.device_state_dirty = false;
        if (a.qsa_tags) bck(cudaMemsetAsync(a.qsa_tags, 0, sizeof(int), to_stream(stream)), "forget QSA tags");
    }
}

size_t BasinKvPool::qsa_state_bytes() const {
    const auto& c = impl_->cfg;
    const size_t elements = size_t(c.resident_tokens()) * c.n_head_kv * c.head_dim;
    return 2 * (c.hot_is_q8() ? elements + elements / 32 * sizeof(half) : elements * sizeof(half));
}

void BasinKvPool::save_qsa_state(int layer, int pos, uint8_t* dst, void* stream) {
    auto& a = impl_->layers.at(layer);
    const auto& c = impl_->cfg;
    const int B = c.block_size, W = c.resident_blocks(), H = c.n_head_kv, D = c.head_dim;
    const size_t width = size_t(H) * D * sizeof(half);
    const bool dense = pos <= W * B;
    const size_t offset = dense ? 0 : size_t(W - 1) * B * width;
    const size_t bytes = size_t(dense ? pos : pos % B) * width;
    auto ms = to_stream(stream);
    // Never persist stale selections from a different conversation.
    std::memset(dst, 0, qsa_state_bytes());
    if (c.hot_is_q8()) {
        // K codes, K scales, V codes, V scales. Preserve the active tail
        // exactly even when the checkpoint falls inside a 16-row block.
        const size_t plane = size_t(c.resident_tokens()) * H * D;
        const size_t first = offset / sizeof(half), count = bytes / sizeof(half);
        auto save = [&](const int8_t* codes, const half* scales, uint8_t* out) {
            if (!count) return;
            bck(cudaMemcpyAsync(out + first, codes + first, count, cudaMemcpyDeviceToHost, ms), "save QSA codes");
            bck(cudaMemcpyAsync(out + plane + first / 32 * sizeof(half), scales + first / 32,
                                count / 32 * sizeof(half), cudaMemcpyDeviceToHost, ms), "save QSA scales");
        };
        save(a.hot_k_q8, a.hot_k_scale, dst);
        save(a.hot_v_q8, a.hot_v_scale, dst + qsa_state_bytes() / 2);
        if (pos % B) impl_->seal_q8_archive(a, std::min(pos / B, W - 1), pos / B, pos % B, ms);
        return;
    }
    if (bytes) {
        bck(cudaMemcpyAsync(dst + offset, (uint8_t*)a.hot_k + offset, bytes, cudaMemcpyDeviceToHost, ms), "save QSA keys");
        bck(cudaMemcpyAsync(dst + qsa_state_bytes() / 2 + offset, (uint8_t*)a.hot_v + offset, bytes,
                            cudaMemcpyDeviceToHost, ms), "save QSA values");
    }
    // A parked prefix can later share rows with a longer conversation.
    // Give its partial block canonical per-token codes too. The checkpoint
    // retains the exact FP16 tail until the block really closes.
    if (pos % B) {
        qsa_seal<<<H, 256, 0, ms>>>(a.hot_k, a.hot_v, a.dev_host_k_i8, a.dev_host_v_i8,
            a.dev_host_sk, a.dev_host_sv, pos + B - pos % B - 1, nullptr, H, c.max_blocks(), B, W, D, true, pos % B);
        bck(cudaGetLastError(), "snapshot QSA tail");
    }
}

void BasinKvPool::load_qsa_state(int layer, const uint8_t* src, void* stream) {
    auto& a = impl_->layers.at(layer);
    a.archive_prefix_valid = false;
    a.publish_mirror(0, to_stream(stream));
    const size_t bytes = qsa_state_bytes() / 2;
    const auto& c = impl_->cfg;
    if (c.hot_is_q8()) {
        const size_t plane = size_t(c.resident_tokens()) * c.n_head_kv * c.head_dim;
        auto load = [&](int8_t* codes, half* scales, const uint8_t* in) {
            bck(cudaMemcpyAsync(codes, in, plane, cudaMemcpyHostToDevice, to_stream(stream)), "restore QSA codes");
            bck(cudaMemcpyAsync(scales, in + plane, bytes - plane, cudaMemcpyHostToDevice, to_stream(stream)),
                "restore QSA scales");
        };
        load(a.hot_k_q8, a.hot_k_scale, src);
        load(a.hot_v_q8, a.hot_v_scale, src + bytes);
        return;
    }
    bck(cudaMemcpyAsync(a.hot_k, src, bytes, cudaMemcpyHostToDevice, to_stream(stream)), "restore QSA keys");
    bck(cudaMemcpyAsync(a.hot_v, src + bytes, bytes, cudaMemcpyHostToDevice, to_stream(stream)), "restore QSA values");
}

// Files and parked conversations use the original per-head INT8 planes.
// A restore may take just a subrange of a saved piece.
void BasinKvPool::qsa_session_rows(int layer, int from, int count, int first, int n,
                                   uint8_t* out, const uint8_t* in) {
    const auto& c = impl_->cfg;
    if (!c.fit_int8_scale || !impl_->use_uva || from < 0 || first < from || n < 0 ||
        first + int64_t(n) > from + int64_t(count) || first + int64_t(n) > c.max_seq_len ||
        (out && (first != from || count != n)) || bool(out) == bool(in))
        throw std::invalid_argument("invalid QSA session rows");
    auto& a = impl_->layers.at(layer);
    if (in) a.archive_prefix_valid = false;
    for (int h = 0; h < c.n_head_kv; ++h) {
        const size_t row = size_t(h) * c.max_blocks() * c.block_size + first;
        auto plane = [&](void* base, size_t width) {
            auto* p = static_cast<uint8_t*>(base) + row * width;
            if (out) {
                std::memcpy(out, p, n * width);
                out += count * width;
            } else {
                std::memcpy(p, in + (first - from) * width, n * width);
                in += count * width;
            }
        };
        plane(a.host_k_i8, c.head_dim);
        plane(a.host_v_i8, c.head_dim);
        plane(a.host_k_scale, sizeof(float));
        plane(a.host_v_scale, sizeof(float));
    }
}

size_t BasinKvPool::enable_prefill_prefix(int32_t rows, bool optional) {
    if (impl_->cfg.hot_is_q8() && rows && !impl_->cfg.fit_int8_scale)
        throw std::invalid_argument("BasinKV: Q8_0 prefix mirror requires fitted QSA scales");
    impl_->validate_layer(0);
    const auto& c = impl_->cfg;
    if (impl_->prefix || !impl_->use_uva || c.host_quant != BasinHostQuant::kInt8)
        throw std::logic_error("prefill prefix requires a fresh UVA INT8 pool");
    if (rows < 0 || rows % c.block_size)
        throw std::invalid_argument("prefill prefix must be a nonnegative multiple of the block size");
    rows = std::min(rows, c.max_seq_len / c.block_size * c.block_size);
    if (!rows) return 0;
    ScopedDevice dev(c.device_id);
    const size_t planes = size_t(rows) * c.n_layers * c.n_head_kv * 2 * (c.head_dim + sizeof(float));
    const size_t bytes = planes + c.n_layers * sizeof(int);
    const auto status = cudaMalloc(&impl_->prefix, bytes);
    if (optional && status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return 0;
    }
    bck(status, "prefill prefix");
    auto* bounds = reinterpret_cast<int*>(impl_->prefix + planes);
    bck(cudaMemset(bounds, 0, c.n_layers * sizeof(int)), "empty QSA prefix bounds");
    for (int l = 0; l < c.n_layers; ++l) impl_->layers[l].d_mirrored_rows = bounds + l;
    impl_->prefix_rows = rows;
    impl_->prefix_bytes = bytes;
    return bytes;
}

void BasinKvPool::stage_prefill_map_f16(int32_t layer, const int32_t* map, int32_t count,
                                       uint16_t* keys, uint16_t* values, void* stream) {
    if (!impl_->prefix) return stage_selected_f16(layer, map, count, keys, values, stream);
    impl_->validate_layer(layer);
    if (!map || !keys || !values || count <= 0) throw std::invalid_argument("invalid prefill map");
    const auto& c = impl_->cfg;
    ScopedDevice dev(c.device_id);
    auto ms = to_stream(stream);
    wait_layer_ready(layer, stream);
    impl_->sync_layer_if_dirty(layer, ms);
    auto& st = impl_->layers[layer];
    impl_->ensure_completed_tail_flushed(st, ms);
    const int cap = impl_->prefix_rows, B = c.block_size, H = c.n_head_kv, D = c.head_dim;
    const int sealed = impl_->refresh_prefix(layer, ms);
    const auto mirror = impl_->mirror(layer);
    // Both launches keep logical offsets. Only the map pointer advances.
    const int cached = std::min(count, sealed);
    if (cached) {
        materialize_range_int8_kernel<<<dim3(cached, H), 128, 0, ms>>>(
            mirror.k, mirror.v, mirror.sk, mirror.sv, st.hot_k, st.hot_v, reinterpret_cast<half*>(keys),
            reinterpret_cast<half*>(values), H, cap / B, B, D, 0, cached, sealed, 0, map, sealed);
        bck(cudaGetLastError(), "stage mirrored prefix");
    }
    if (cached < count)
        stage_selected_f16(layer, map + cached, count - cached, keys, values, stream);
}

void BasinKvPool::stage_selected_f16(int32_t layer, const int32_t* rows, int32_t count,
                                     uint16_t* keys, uint16_t* values, void* stream) {
    impl_->validate_layer(layer);
    const auto& cfg = impl_->cfg;
    if (!impl_->use_uva || cfg.host_quant != BasinHostQuant::kInt8)
        throw std::logic_error("selected staging requires UVA INT8");
    if (!rows || !keys || !values || count <= 0) throw std::invalid_argument("invalid selected staging");
    ScopedDevice dev(cfg.device_id);
    cudaStream_t ms = to_stream(stream);
    wait_layer_ready(layer, stream);
    impl_->sync_layer_if_dirty(layer, ms);
    auto& st = impl_->layers[layer];
    impl_->ensure_completed_tail_flushed(st, ms);
    const int tail = st.seq_len <= cfg.resident_tokens() ? st.flushed_blks : cfg.tail_slot();
    const dim3 grid(count, cfg.n_head_kv);
    if (cfg.hot_is_q8()) {
        materialize_range_int8_q8_kernel<<<grid, 128, 0, ms>>>(
            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
            st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
            reinterpret_cast<half*>(keys), reinterpret_cast<half*>(values), cfg.n_head_kv, cfg.max_blocks(),
            cfg.block_size, cfg.head_dim, 0, count, st.flushed_blks * cfg.block_size, tail, rows, st.seq_len);
    } else {
        materialize_range_int8_kernel<<<grid, 128, 0, ms>>>(
            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv, st.hot_k, st.hot_v,
            reinterpret_cast<half*>(keys), reinterpret_cast<half*>(values), cfg.n_head_kv, cfg.max_blocks(),
            cfg.block_size, cfg.head_dim, 0, count, st.flushed_blks * cfg.block_size, tail, rows, st.seq_len);
    }
    bck(cudaGetLastError(), "BasinKV selected staging");
}

void BasinKvPool::materialize_range_f16(int32_t layer, int32_t row0, int32_t count,
                                        uint16_t* dst_k_f16, uint16_t* dst_v_f16, void* main_stream) {
    impl_->validate_layer(layer);
    if (count <= 0) return;
    if (!dst_k_f16 || !dst_v_f16) throw std::invalid_argument("BasinKV: null materialize destination");

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    impl_->ensure_completed_tail_flushed(st, ms);
    if (row0 < 0 || row0 + count > st.seq_len)
        throw std::out_of_range("BasinKV: materialize_range_f16 out of seq_len bounds");

    const int32_t H = impl_->cfg.n_head_kv;
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t B = impl_->cfg.block_size;
    const int32_t D = impl_->cfg.head_dim;
    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t flushed_rows = st.flushed_blks * B;
    const int32_t tail_slot = (st.seq_len <= W * B) ? st.flushed_blks : impl_->cfg.tail_slot();

    const bool is_q8_hot = impl_->cfg.hot_is_q8();
    if (impl_->use_uva) {
        if (is_q8_hot) {
            // PolyStrata #653. The archive and the device prefix have
            // different head pitches. Only sealed rows can use the copy
            // published on this stream. Keep the open Q8 block on its
            // normal path and advance the output by local rows only.
            const int sealed = impl_->prefix ? impl_->refresh_prefix(layer, ms) : 0;
            static const bool read_prefix = [] {
                const char* v = std::getenv("STRATA_BASINKV_Q8_PREFIX_READ");
                return v && !std::strcmp(v, "1");
            }();
            const int cached = read_prefix ? std::clamp(sealed - row0, 0, count) : 0;
            if (cached) {
                const auto prefix = impl_->mirror(layer);
                impl_->launch_materialize_raw_q8(prefix.k, prefix.v, prefix.sk, prefix.sv,
                                                 st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                                                 reinterpret_cast<half*>(dst_k_f16), reinterpret_cast<half*>(dst_v_f16),
                                                 prefix.capacity / B, row0, cached, sealed, tail_slot, ms);
                if (layer == 0 && std::getenv("STRATA_POLY_QWEN4_TRACE"))
                    std::fprintf(stderr, "QSA dense Q8 mirror start=%d rows=%d remaining=%d\n",
                                 row0, cached, count - cached);
            }
            if (cached < count) {
                const size_t offset = size_t(cached) * H * D;
                impl_->launch_materialize_raw_q8(st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                                 st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                                                 reinterpret_cast<half*>(dst_k_f16) + offset,
                                                 reinterpret_cast<half*>(dst_v_f16) + offset,
                                                 M, row0 + cached, count - cached, flushed_rows, tail_slot, ms);
            }
        } else {
            impl_->launch_materialize_raw(st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                          st.hot_k, st.hot_v, reinterpret_cast<half*>(dst_k_f16),
                                          reinterpret_cast<half*>(dst_v_f16),
                                          M, row0, count, flushed_rows, tail_slot, ms);
        }
    } else {
        // Non-UVA fallback: upload needed blocks into staging & dequantize tile-by-tile
        const int32_t row_end = row0 + count;
        const int32_t host_end = std::min(row_end, flushed_rows);
        if (row0 < host_end) {
            const int32_t b0 = row0 / B;
            const int32_t b1 = (host_end + B - 1) / B;
            const size_t hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
            const size_t be = static_cast<size_t>(B) * hd;
            const int32_t max_tile = std::max<int32_t>(1, impl_->stage_cap_blks / H);
            for (int32_t blk = b0; blk < b1; blk += max_tile) {
                const int32_t nb = std::min(b1 - blk, max_tile);
                for (int32_t h = 0; h < H; ++h) {
                    const size_t src_off = static_cast<size_t>(h) * M + static_cast<size_t>(blk);
                    const size_t dst_off = static_cast<size_t>(h) * nb;
                    bck(cudaMemcpyAsync(impl_->stage_k_dev + dst_off * be, st.host_k_i8 + src_off * be, static_cast<size_t>(nb) * be, cudaMemcpyHostToDevice, ms), "non-uva mat k");
                    bck(cudaMemcpyAsync(impl_->stage_v_dev + dst_off * be, st.host_v_i8 + src_off * be, static_cast<size_t>(nb) * be, cudaMemcpyHostToDevice, ms), "non-uva mat v");
                    bck(cudaMemcpyAsync(impl_->stage_sk_dev + dst_off * B, st.host_k_scale + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva mat sk");
                    bck(cudaMemcpyAsync(impl_->stage_sv_dev + dst_off * B, st.host_v_scale + src_off * B, static_cast<size_t>(nb) * B * sizeof(float), cudaMemcpyHostToDevice, ms), "non-uva mat sv");
                }
                const int32_t tr0 = std::max(row0, blk * B);
                const int32_t tr1 = std::min(host_end, (blk + nb) * B);
                const int32_t tc  = tr1 - tr0;
                const int32_t local_row0 = tr0 - blk * B;
                const int64_t dst_row_off = static_cast<int64_t>(tr0 - row0) * H * D;
                impl_->launch_materialize_raw(impl_->stage_k_dev, impl_->stage_v_dev,
                                              impl_->stage_sk_dev, impl_->stage_sv_dev,
                                              nullptr, nullptr,
                                              reinterpret_cast<half*>(dst_k_f16) + dst_row_off,
                                              reinterpret_cast<half*>(dst_v_f16) + dst_row_off,
                                              nb, local_row0, tc, nb * B, tail_slot, ms);
                bck(cudaStreamSynchronize(ms), "non-uva mat sync");
            }
        }
        // Any open-tail rows past flushed_rows come directly from the hot slab
        if (row_end > flushed_rows) {
            const int32_t tr0 = std::max(row0, flushed_rows);
            const int32_t tc  = row_end - tr0;
            const int64_t src_row0 = static_cast<int64_t>(tail_slot) * B + (tr0 - flushed_rows);
            const int64_t dst_row0 = static_cast<int64_t>(tr0 - row0);
            if (is_q8_hot) {
                const int64_t tot = static_cast<int64_t>(tc) * H * D;
                dequant_q8_to_f16_rows_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, ms>>>(
                    st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale,
                    reinterpret_cast<half*>(dst_k_f16), reinterpret_cast<half*>(dst_v_f16),
                    src_row0, dst_row0, tc, H * D);
                bck(cudaGetLastError(), "dequant_q8_to_f16_rows_kernel");
            } else {
                const size_t row_bytes = static_cast<size_t>(H) * D * sizeof(half);
                const size_t src_off = static_cast<size_t>(src_row0) * H * D;
                const size_t dst_off = static_cast<size_t>(dst_row0) * H * D;
                bck(cudaMemcpyAsync(reinterpret_cast<half*>(dst_k_f16) + dst_off, st.hot_k + src_off, static_cast<size_t>(tc) * row_bytes, cudaMemcpyDeviceToDevice, ms), "mat tail k");
                bck(cudaMemcpyAsync(reinterpret_cast<half*>(dst_v_f16) + dst_off, st.hot_v + src_off, static_cast<size_t>(tc) * row_bytes, cudaMemcpyDeviceToDevice, ms), "mat tail v");
            }
        }
    }
}

void BasinKvPool::append_decode_token_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                          int32_t pos, void* main_stream) {
    impl_->validate_layer(layer);
    if (!k_f32 || !v_f32) throw std::invalid_argument("BasinKV: null decode k/v pointer");
    if (pos < 0 || pos >= impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV: decode pos out of bounds");

    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    if (pos < st.seq_len) {
        truncate_layer(layer, pos, main_stream);
    } else if (pos > st.seq_len) {
        throw std::invalid_argument("BasinKV: non-contiguous decode append (pos > seq_len)");
    }
    st.archive_prefix_valid = false;

    const int32_t B = impl_->cfg.block_size;
    if (pos > 0 && (pos % B) == 0) {
        const int32_t prev_blk = (pos / B) - 1;
        if (impl_->use_uva) {
            impl_->launch_flush_rotate_seal(st, impl_->cfg.max_blocks(), prev_blk,
                                            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                            pos, st.step, nullptr, nullptr, nullptr, ms);
        } else {
            impl_->launch_flush_rotate_seal(st, 1, 0,
                                            impl_->stage_k_dev, impl_->stage_v_dev, impl_->stage_sk_dev, impl_->stage_sv_dev,
                                            pos, st.step, nullptr, nullptr, nullptr, ms);
            const int32_t M = impl_->cfg.max_blocks();
            const size_t hd = static_cast<size_t>(impl_->cfg.host_kv_dim());
            const size_t be = static_cast<size_t>(B) * hd;
            for (int32_t h = 0; h < impl_->cfg.n_head_kv; ++h) {
                const size_t dst_off = static_cast<size_t>(h) * M + static_cast<size_t>(prev_blk);
                bck(cudaMemcpyAsync(st.host_k_i8 + dst_off * be, impl_->stage_k_dev + static_cast<size_t>(h) * be, be, cudaMemcpyDeviceToHost, ms), "non-uva flush k");
                bck(cudaMemcpyAsync(st.host_v_i8 + dst_off * be, impl_->stage_v_dev + static_cast<size_t>(h) * be, be, cudaMemcpyDeviceToHost, ms), "non-uva flush v");
                bck(cudaMemcpyAsync(st.host_k_scale + dst_off * B, impl_->stage_sk_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, ms), "non-uva flush sk");
                bck(cudaMemcpyAsync(st.host_v_scale + dst_off * B, impl_->stage_sv_dev + static_cast<size_t>(h) * B, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, ms), "non-uva flush sv");
            }
            bck(cudaStreamSynchronize(ms), "non-uva flush sync");
        }
        st.flushed_blks = prev_blk + 1;
    }

    if (impl_->cfg.hot_is_q8()) {
        append_decode_token_q8_kernel<<<1, 256, 0, ms>>>(
            st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, st.tail_k_min, st.tail_k_max,
            st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
            k_f32, v_f32, nullptr, st.d_seq_len, nullptr, st.d_eff_pos,
            pos, st.step, impl_->cfg.n_head_kv, impl_->cfg.resident_blocks(),
            impl_->cfg.max_blocks(), B, impl_->cfg.head_dim, impl_->cfg.max_seq_len);
    } else {
        append_decode_token_kernel<<<1, 256, 0, ms>>>(
            st.hot_k, st.hot_v, st.tail_k_min, st.tail_k_max,
            st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
            k_f32, v_f32, nullptr, st.d_seq_len, nullptr, st.d_eff_pos,
            pos, st.step, impl_->cfg.n_head_kv, impl_->cfg.resident_blocks(),
            impl_->cfg.max_blocks(), B, impl_->cfg.head_dim, impl_->cfg.max_seq_len);
    }
    bck(cudaGetLastError(), "append_decode_token_kernel");
    st.seq_len = pos + 1;
}

void BasinKvPool::submit_lookahead_f32(int32_t layer, const float* q_f32, void* main_stream, int32_t cap_override) {
    impl_->validate_layer(layer);
    if (!q_f32) throw std::invalid_argument("BasinKV: null lookahead q pointer");
    if (!impl_->cfg.layer_has_summary(layer)) return;
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : std::min<int32_t>(impl_->cfg.transfer_cap, kMaxTransferCap);
    const int32_t q_elems = impl_->cfg.n_head_q * impl_->cfg.head_dim;
    stage_q_and_inc_step_kernel<<<1, 256, 0, ms>>>(st.q_staging, q_f32, q_elems, st.d_step);
    bck(cudaGetLastError(), "stage_q_and_inc_step_kernel");
    ++st.step;

    const int32_t W = impl_->cfg.resident_blocks();
    const int32_t B = impl_->cfg.block_size;
    // Short context (<= W * B): all blocks are already resident linearly -> zero evictions/gathers needed!
    if (st.seq_len <= W * B || impl_->cfg.sparse_blocks <= 0 || eff_cap <= 0) return;

    const int32_t nb = (st.seq_len + B - 1) / B;
    const int32_t elig_start = impl_->cfg.sink_blocks;
    const int32_t elig_end = std::min<int32_t>(impl_->cfg.max_blocks(), std::max<int32_t>(0, nb - impl_->cfg.local_blocks));
    if (elig_end <= elig_start) return;
    st.sparse_reseed_needed = true;

    bck(cudaEventRecord(st.q_ready_event, ms), "q_ready_event record");
    bck(cudaStreamWaitEvent(impl_->bg_stream, st.q_ready_event, 0), "bg wait q_ready");

    impl_->launch_score(layer, st.q_staging, impl_->shared_scores, elig_start, elig_end, nullptr, impl_->bg_stream);

    topk_evict_rebind_kernel<<<static_cast<unsigned>(impl_->cfg.n_head_kv), 256, 0, impl_->bg_stream>>>(
        impl_->shared_scores, st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
        st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid, st.admitted_counter,
        impl_->cfg.n_head_kv, impl_->cfg.max_blocks(), W, B, impl_->cfg.local_blocks,
        impl_->cfg.sink_blocks, impl_->cfg.local_slot_start(), elig_start, elig_end,
        nullptr, nullptr, eff_cap, st.step, impl_->cfg.successor_cofetch);
    bck(cudaGetLastError(), "topk_evict_rebind_kernel");

    if (impl_->use_uva) {
        impl_->launch_uva_gather(st, eff_cap, impl_->bg_stream);
    } else {
        impl_->run_non_uva_gather(st, eff_cap, impl_->bg_stream);
    }
    bck(cudaEventRecord(st.ready_event, impl_->bg_stream), "ready_event record");
    st.lookahead_pending = true;
}

void BasinKvPool::append_decode_token_graph_f32(int32_t layer, const float* k_f32, const float* v_f32,
                                                const long long* d_pos_ptr, void* main_stream) {
    impl_->validate_layer(layer);
    if (!impl_->use_uva) throw std::logic_error("BasinKV: CUDA-graph decode requires UVA");
    if (!k_f32 || !v_f32) throw std::invalid_argument("BasinKV: null graph decode k/v pointer");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];

    // 1) Fixed-topology block-boundary flush+rotate+seal+zero+rebind (no-op unless pos > 0 && pos % B == 0)
    impl_->launch_flush_rotate_seal(st, impl_->cfg.max_blocks(), -1,
                                    st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_sk, st.dev_host_sv,
                                    -1, 0, d_pos_ptr, st.d_seq_len, st.d_step, ms);

    // 2) Single-CTA dynamic append + updates *d_seq_len and *d_eff_pos
    if (impl_->cfg.hot_is_q8()) {
        append_decode_token_q8_kernel<<<1, 256, 0, ms>>>(
            st.hot_k_q8, st.hot_v_q8, st.hot_k_scale, st.hot_v_scale, st.tail_k_min, st.tail_k_max,
            st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
            k_f32, v_f32, d_pos_ptr, st.d_seq_len, st.d_step, st.d_eff_pos,
            -1, 0, impl_->cfg.n_head_kv, impl_->cfg.resident_blocks(),
            impl_->cfg.max_blocks(), impl_->cfg.block_size, impl_->cfg.head_dim, impl_->cfg.max_seq_len);
    } else {
        append_decode_token_kernel<<<1, 256, 0, ms>>>(
            st.hot_k, st.hot_v, st.tail_k_min, st.tail_k_max,
            st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
            k_f32, v_f32, d_pos_ptr, st.d_seq_len, st.d_step, st.d_eff_pos,
            -1, 0, impl_->cfg.n_head_kv, impl_->cfg.resident_blocks(),
            impl_->cfg.max_blocks(), impl_->cfg.block_size, impl_->cfg.head_dim, impl_->cfg.max_seq_len);
    }
    bck(cudaGetLastError(), "append_decode_token_kernel(graph)");
    st.device_state_dirty = true;
}

void BasinKvPool::submit_lookahead_graph_f32(int32_t layer, const float* q_f32, void* main_stream, int32_t cap_override) {
    impl_->validate_layer(layer);
    if (!impl_->cfg.layer_has_summary(layer)) return;
    if (!impl_->use_uva) throw std::logic_error("BasinKV: CUDA-graph lookahead requires UVA");
    if (!q_f32) throw std::invalid_argument("BasinKV: null graph lookahead q pointer");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];

    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : std::min<int32_t>(impl_->cfg.transfer_cap, kMaxTransferCap);
    const int32_t q_elems = impl_->cfg.n_head_q * impl_->cfg.head_dim;
    stage_q_and_inc_step_kernel<<<1, 256, 0, ms>>>(st.q_staging, q_f32, q_elems, st.d_step);
    bck(cudaGetLastError(), "stage_q_and_inc_step_kernel(graph)");
    st.device_state_dirty = true;

    if (impl_->cfg.sparse_blocks <= 0 || eff_cap <= 0) return;

    // Fork bg_stream inside the CUDA graph capture
    bck(cudaEventRecord(st.q_ready_event, ms), "q_ready_event(graph)");
    bck(cudaStreamWaitEvent(impl_->bg_stream, st.q_ready_event, 0), "bg wait(graph)");
    impl_->bg_capture_stream.store(reinterpret_cast<uintptr_t>(ms), std::memory_order_release);

    impl_->launch_score(layer, st.q_staging, impl_->shared_scores,
                        impl_->cfg.sink_blocks, 0, st.d_seq_len, impl_->bg_stream);

    topk_evict_rebind_kernel<<<static_cast<unsigned>(impl_->cfg.n_head_kv), 256, 0, impl_->bg_stream>>>(
        impl_->shared_scores, st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
        st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid, st.admitted_counter,
        impl_->cfg.n_head_kv, impl_->cfg.max_blocks(), impl_->cfg.resident_blocks(),
        impl_->cfg.block_size, impl_->cfg.local_blocks, impl_->cfg.sink_blocks,
        impl_->cfg.local_slot_start(), impl_->cfg.sink_blocks, 0,
        st.d_seq_len, st.d_step, eff_cap, 0, impl_->cfg.successor_cofetch);
    bck(cudaGetLastError(), "topk_evict_rebind_kernel(graph)");

    impl_->launch_uva_gather(st, eff_cap, impl_->bg_stream);
}

void BasinKvPool::export_rows_f16(int32_t layer, int32_t first, int32_t count,
                                  uint16_t* dst_k_host, uint16_t* dst_v_host, void* main_stream) {
    impl_->validate_layer(layer);
    if (count <= 0) return;
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    const int32_t row_elems = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    const size_t row_bytes = static_cast<size_t>(row_elems) * sizeof(uint16_t);
    const int32_t chunk_cap = std::min<int32_t>(count, 2048);

    const size_t bytes = static_cast<size_t>(chunk_cap) * row_bytes;
    auto* raw = static_cast<unsigned char*>(impl_->ensure_io_scratch(2 * bytes));
    auto* tmp_k = reinterpret_cast<uint16_t*>(raw);
    auto* tmp_v = reinterpret_cast<uint16_t*>(raw + bytes);
    try {
        for (int32_t off = 0; off < count; off += chunk_cap) {
            const int32_t m = std::min(count - off, chunk_cap);
            materialize_range_f16(layer, first + off, m, tmp_k, tmp_v, main_stream);
            bck(cudaMemcpyAsync(dst_k_host + static_cast<size_t>(off) * row_elems, tmp_k,
                                static_cast<size_t>(m) * row_bytes, cudaMemcpyDeviceToHost, ms), "export d2h k");
            bck(cudaMemcpyAsync(dst_v_host + static_cast<size_t>(off) * row_elems, tmp_v,
                                static_cast<size_t>(m) * row_bytes, cudaMemcpyDeviceToHost, ms), "export d2h v");
            bck(cudaStreamSynchronize(ms), "export sync");
        }
    } catch (...) {
        (void) cudaStreamSynchronize(ms);
        throw;
    }
}

// During prompt evaluation the unused INT8 arrays are byte storage. Only
// allocate pages for the suffix that does not fit in the codes and scales.
// The shared GPU stage holds a complete layer before any byte is overwritten.
namespace {
constexpr size_t prompt_page = 256 * 1024;
void transfer_prompt(LayerState& layer, const BasinKvConfig& cfg, int side, uint16_t* stage,
                     int first, int count, bool save, cudaStream_t stream) {
    const size_t vectors = size_t(cfg.n_head_kv) * cfg.max_blocks() * cfg.block_size;
    const size_t codes = vectors * cfg.head_dim, scales = vectors * sizeof(float);
    const size_t row = size_t(cfg.n_head_kv) * cfg.head_dim * sizeof(uint16_t);
    auto& pages = layer.prompt_pages[side];
    for (size_t off = size_t(first) * row, end = off + size_t(count) * row; off < end;) {
        unsigned char* host;
        size_t available;
        if (off < codes) {
            host = reinterpret_cast<unsigned char*>(side ? layer.host_v_i8 : layer.host_k_i8) + off;
            available = codes - off;
        } else if (off < codes + scales) {
            host = reinterpret_cast<unsigned char*>(side ? layer.host_v_scale : layer.host_k_scale) + off - codes;
            available = codes + scales - off;
        } else {
            const size_t extra = off - codes - scales, page = extra / prompt_page;
            if (save && page == pages.size()) {
                void* ptr = nullptr;
                bck(cudaMallocHost(&ptr, prompt_page), "BasinKV temporary prompt page");
                PromptPage owned(static_cast<unsigned char*>(ptr));
                pages.push_back(std::move(owned));
            }
            host = pages.at(page).get() + extra % prompt_page;
            available = prompt_page - extra % prompt_page;
        }
        auto* device = reinterpret_cast<unsigned char*>(stage) + off;
        const size_t bytes = std::min(available, end - off);
        if (save)
            bck(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream), "save prompt");
        else
            bck(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream), "restore prompt");
        off += bytes;
    }
}
}

void BasinKvPool::defer_prompt() {
    if (impl_->cfg.hot_is_q8()) throw std::invalid_argument("BasinKV: QSA requires FP16 hot rows");
    if (!impl_->use_uva || impl_->cfg.host_quant != BasinHostQuant::kInt8)
        throw std::invalid_argument("deferred prompt requires UVA INT8");
    for (const auto& layer : impl_->layers)
        if (layer.seq_len) throw std::logic_error("defer requires an empty archive");
    impl_->deferred = impl_->collecting = true;
}

bool BasinKvPool::deferred() const { return impl_->deferred; }
bool BasinKvPool::collecting() const { return impl_->collecting; }

void BasinKvPool::stage_prompt(int layer, int pos, int n, uint16_t* k, uint16_t* v, void* stream) {
    impl_->validate_layer(layer);
    auto& state = impl_->layers[layer];
    if (!collecting() || pos != state.prompt_rows || n <= 0 || n > impl_->cfg.max_seq_len - pos)
        throw std::logic_error("BasinKV deferred prompt must be contiguous");
    for (int side = 0; side < 2; ++side) {
        auto* stage = side ? v : k;
        transfer_prompt(state, impl_->cfg, side, stage, 0, pos, false, to_stream(stream));
        transfer_prompt(state, impl_->cfg, side, stage, pos, n, true, to_stream(stream));
    }
    state.prompt_rows += n;
}

void BasinKvPool::finish_prompt(uint16_t* k, uint16_t* v, float* fk, float* fv, int batch, void* stream) {
    if (!collecting() || batch <= 0) throw std::logic_error("invalid deferred prompt transition");
    const auto ms = to_stream(stream);
    const int rows = impl_->layers.front().prompt_rows;
    const int width = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    size_t extra = 0;
    for (const auto& state : impl_->layers) {
        if (!rows || state.prompt_rows != rows) throw std::logic_error("incomplete deferred prompt");
        for (const auto& pages : state.prompt_pages) extra += pages.size() * prompt_page;
    }
    for (int i = 0; i < impl_->cfg.n_layers; ++i) {
        auto& state = impl_->layers[i];
        transfer_prompt(state, impl_->cfg, 0, k, 0, rows, false, ms);
        transfer_prompt(state, impl_->cfg, 1, v, 0, rows, false, ms);
        bck(cudaStreamSynchronize(ms), "protect prompt before archive overwrite");
        for (auto& pages : state.prompt_pages) {
            for (auto& page : pages) {
                bck(cudaFreeHost(page.get()), "release prompt page");
                page.release();
            }
            pages.clear();
        }
        for (int first = 0; first < rows; first += batch) {
            const int n = std::min(batch, rows - first);
            const size_t off = size_t(first) * width, count = size_t(n) * width;
            const unsigned blocks = unsigned((count + 255) / 256);
            f16_to_f32_kernel<<<blocks,256,0,ms>>>(reinterpret_cast<half*>(k + off), fk, count);
            f16_to_f32_kernel<<<blocks,256,0,ms>>>(reinterpret_cast<half*>(v + off), fv, count);
            bck(cudaGetLastError(), "convert deferred prompt");
            append_prefill_chunk_f32(i, fk, fv, first, n, stream);
        }
        state.prompt_rows = 0;
    }
    bck(cudaStreamSynchronize(ms), "finish deferred prompt");
    impl_->collecting = false;
    std::fprintf(stderr, "BasinKV deferred: rows=%d layers=%d peak_extra_bytes=%zu live_extra_bytes=0\n",
                 rows, impl_->cfg.n_layers, extra);
}

void BasinKvPool::import_rows_f16(int32_t layer, const uint16_t* src_k_host, const uint16_t* src_v_host,
                                  int32_t first, int32_t count, void* main_stream) {
    impl_->validate_layer(layer);
    if (count <= 0) return;
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->sync_layer_if_dirty(layer, ms);

    const int32_t row_elems = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    const size_t row_f16_bytes = static_cast<size_t>(row_elems) * sizeof(uint16_t);
    const size_t row_f32_bytes = static_cast<size_t>(row_elems) * sizeof(float);
    const int32_t chunk_cap = std::min<int32_t>(count, 2048);

    const size_t half_bytes = static_cast<size_t>(chunk_cap) * row_f16_bytes;
    const size_t float_bytes = static_cast<size_t>(chunk_cap) * row_f32_bytes;
    auto* raw = static_cast<unsigned char*>(impl_->ensure_io_scratch(2 * (float_bytes + half_bytes)));
    auto* fk = reinterpret_cast<float*>(raw);
    auto* fv = reinterpret_cast<float*>(raw + float_bytes);
    auto* hk = reinterpret_cast<half*>(raw + 2 * float_bytes);
    auto* hv = reinterpret_cast<half*>(raw + 2 * float_bytes + half_bytes);
    try {
        for (int32_t off = 0; off < count; off += chunk_cap) {
            const int32_t m = std::min(count - off, chunk_cap);
            const int64_t elems = static_cast<int64_t>(m) * row_elems;
            bck(cudaMemcpyAsync(hk, src_k_host + static_cast<size_t>(off) * row_elems,
                                static_cast<size_t>(m) * row_f16_bytes, cudaMemcpyHostToDevice, ms), "import h2d k");
            bck(cudaMemcpyAsync(hv, src_v_host + static_cast<size_t>(off) * row_elems,
                                static_cast<size_t>(m) * row_f16_bytes, cudaMemcpyHostToDevice, ms), "import h2d v");
            f16_to_f32_kernel<<<static_cast<unsigned>((elems + 255) / 256), 256, 0, ms>>>(hk, fk, elems);
            f16_to_f32_kernel<<<static_cast<unsigned>((elems + 255) / 256), 256, 0, ms>>>(hv, fv, elems);
            bck(cudaGetLastError(), "f16_to_f32_kernel");
            append_prefill_chunk_f32(layer, fk, fv, first + off, m, main_stream);
            bck(cudaStreamSynchronize(ms), "import sync");
        }
    } catch (...) {
        (void) cudaStreamSynchronize(ms);
        throw;
    }
}

void BasinKvPool::copy_from(BasinKvPool& source, void* main_stream) {
    if (&source == this) return;
    if (!is_initialized() || !source.is_initialized() || collecting() || source.collecting())
        throw std::logic_error("BasinKV clone requires two initialized pools outside deferred prompt collection");
    const auto& c = impl_->cfg;
    const auto& s = source.impl_->cfg;
    if (c.n_layers != s.n_layers || c.n_head_q != s.n_head_q || c.n_head_kv != s.n_head_kv ||
        c.head_dim != s.head_dim || c.effective_rope_dim() != s.effective_rope_dim() ||
        c.block_size != s.block_size || c.sink_blocks != s.sink_blocks ||
        c.sparse_blocks != s.sparse_blocks || c.local_blocks != s.local_blocks ||
        c.max_seq_len != s.max_seq_len || c.summary_first_layer != s.summary_first_layer ||
        c.index_mode != s.index_mode || c.host_quant != s.host_quant || c.wht_seed != s.wht_seed ||
        c.hot_quant != s.hot_quant || c.fit_int8_scale != s.fit_int8_scale || c.device_id != s.device_id)
        throw std::invalid_argument("BasinKV clone geometry or format mismatch");
    if (c.fit_int8_scale && std::any_of(source.impl_->layers.begin(), source.impl_->layers.end(),
                                       [](const LayerState& layer) { return layer.device_state_dirty; }))
        throw std::logic_error("BasinKV clone needs a committed QSA position");

    ScopedDevice dev(c.device_id);
    auto ms = to_stream(main_stream);
    source.join_all_pending(main_stream);
    join_all_pending(main_stream);
    source.sync_host_state(main_stream);
    // Archive planes are written by the device through UVA as well as by the host.
    bck(cudaStreamSynchronize(ms), "BasinKV clone wait for archive");

    const size_t h = c.n_head_kv, d = c.head_dim, b = c.block_size, m = c.max_blocks();
    const size_t slots = h * c.resident_blocks();
    const auto device_copy = [ms](auto* dst, const auto* src, size_t count) {
        if (count) bck(cudaMemcpyAsync(dst, src, count * sizeof(*dst), cudaMemcpyDeviceToDevice, ms),
                       "BasinKV clone device state");
    };
    for (int l = 0; l < c.n_layers; ++l) {
        const auto& from = source.impl_->layers[l];
        auto& to = impl_->layers[l];
        if (!from.seq_len) {
            reset_layer(l, main_stream);
            continue;
        }
        to.publish_mirror(0, ms);
        const size_t hot = h * d * std::min(from.seq_len, c.resident_tokens());
        if (c.hot_is_q8()) {
            device_copy(to.hot_k_q8, from.hot_k_q8, hot);
            device_copy(to.hot_v_q8, from.hot_v_q8, hot);
            device_copy(to.hot_k_scale, from.hot_k_scale, hot / 32);
            device_copy(to.hot_v_scale, from.hot_v_scale, hot / 32);
        } else {
            device_copy(to.hot_k, from.hot_k, hot);
            device_copy(to.hot_v, from.hot_v, hot);
        }
        device_copy(to.gpu_to_cpu, from.gpu_to_cpu, slots);
        device_copy(to.cpu_to_gpu, from.cpu_to_gpu, h * m);
        device_copy(to.last_selected_step, from.last_selected_step, slots);
        device_copy(to.d_seq_len, from.d_seq_len, 1);
        device_copy(to.d_step, from.d_step, 1);
        device_copy(to.d_eff_pos, from.d_eff_pos, 1);
        device_copy(to.admitted_counter, from.admitted_counter, 1);
        if (to.qsa_tags) {
            if (from.qsa_tags) device_copy(to.qsa_tags, from.qsa_tags, kQsaTagWords);
            else bck(cudaMemsetAsync(to.qsa_tags, 0, sizeof(int), ms), "BasinKV clone clear QSA tags");
        }
        const size_t blocks = from.flushed_blks;
        const size_t width = b * c.host_kv_dim();
        const auto host_copy = [blocks](auto* dst, const auto* src, size_t base, size_t stride) {
            if (blocks) std::memcpy(dst + base * stride, src + base * stride, blocks * stride * sizeof(*dst));
        };
        for (size_t head = 0; head < h; ++head) {
            const size_t base = head * m;
            host_copy(to.host_k_i8, from.host_k_i8, base, width);
            host_copy(to.host_v_i8, from.host_v_i8, base, width);
            host_copy(to.host_k_scale, from.host_k_scale, base, b);
            host_copy(to.host_v_scale, from.host_v_scale, base, b);
            if (!c.layer_has_summary(l) || !blocks) continue;
            if (c.index_mode == BasinIndexMode::kSphereInt4) {
                device_copy(to.sphere_packed + base * d / 2, from.sphere_packed + base * d / 2, blocks * d / 2);
                device_copy(to.sphere_scale + base, from.sphere_scale + base, blocks);
                device_copy(to.sphere_radii + base * 2, from.sphere_radii + base * 2, blocks * 2);
            } else {
                device_copy(to.idx_k_min + base * d, from.idx_k_min + base * d, blocks * d);
                device_copy(to.idx_k_max + base * d, from.idx_k_max + base * d, blocks * d);
                device_copy(to.idx_smin + base, from.idx_smin + base, blocks);
                device_copy(to.idx_smax + base, from.idx_smax + base, blocks);
            }
        }
        if (to.tail_k_min) {
            device_copy(to.tail_k_min, from.tail_k_min, h * d);
            device_copy(to.tail_k_max, from.tail_k_max, h * d);
        }
    }
    bck(cudaStreamSynchronize(ms), "BasinKV clone commit");
    for (int l = 0; l < c.n_layers; ++l) {
        const auto& from = source.impl_->layers[l];
        auto& to = impl_->layers[l];
        to.seq_len = from.seq_len;
        to.flushed_blks = from.flushed_blks;
        to.step = from.step;
        to.device_state_dirty = false;
        to.archive_prefix_valid = false;
    }
}

size_t BasinKvPool::packed_bytes(int32_t pos) const {
    if (!is_initialized() || impl_->cfg.fit_int8_scale || impl_->deferred ||
        impl_->bg_capture_stream.load() != Impl::kNoCapture)
        return 0;
    const auto& c = impl_->cfg;
    size_t bytes = sizeof(PackedHeader) + sizeof(uint64_t);
    const auto account = [&](const void*, size_t n) { bytes += n; return true; };
    for (const auto& st : impl_->layers) {
        if (st.device_state_dirty || st.seq_len != pos) return 0;
        bytes += sizeof(PackedLayer);
        if (st.seq_len) {
            bytes += size_t(c.n_head_kv) * c.resident_blocks() * sizeof(int32_t);
            packed_planes(c, st, account, account);
        }
    }
    return bytes;
}

bool BasinKvPool::save_packed(const PackedWrite& put, void* main_stream) {
    if (!is_initialized() || impl_->cfg.fit_int8_scale || impl_->deferred ||
        impl_->bg_capture_stream.load() != Impl::kNoCapture ||
        std::any_of(impl_->layers.begin(), impl_->layers.end(), [](const LayerState& st) { return st.device_state_dirty; }))
        return false;
    const auto& c = impl_->cfg;
    ScopedDevice dev(c.device_id);
    const auto ms = to_stream(main_stream);
    join_all_pending(main_stream);
    bck(cudaStreamSynchronize(ms), "packed snapshot wait");
    core::SessionHasher hash;
    std::vector<uint8_t> scratch;
    const auto host = [&](const void* src, size_t n) {
        hash.update(src, n);
        return put(src, n);
    };
    const auto gpu = [&](const void* src, size_t n) {
        if (scratch.size() < n) scratch.resize(n);
        bck(cudaMemcpy(scratch.data(), src, n, cudaMemcpyDeviceToHost), "packed snapshot download");
        return host(scratch.data(), n);
    };
    const PackedHeader header = packed_header(c);
    if (!host(header.data(), sizeof header)) return false;
    const size_t map_bytes = size_t(c.n_head_kv) * c.resident_blocks() * sizeof(int32_t);
    for (const auto& st : impl_->layers) {
        const PackedLayer record{uint64_t(st.seq_len), uint64_t(st.flushed_blks), uint64_t(st.step),
                                 uint64_t(st.archive_prefix_valid) | uint64_t(st.sparse_reseed_needed) << 1};
        if (!host(record.data(), sizeof record)) return false;
        if (st.seq_len && (!gpu(st.gpu_to_cpu, map_bytes) || !packed_planes(c, st, host, gpu))) return false;
    }
    const uint64_t check = hash.digest();
    return put(&check, sizeof check);
}

bool BasinKvPool::restore_packed(size_t bytes, const PackedRead& get, void* main_stream, int32_t pos) {
    if (!is_initialized() || impl_->cfg.fit_int8_scale || impl_->deferred ||
        impl_->bg_capture_stream.load() != Impl::kNoCapture ||
        std::any_of(impl_->layers.begin(), impl_->layers.end(), [](const LayerState& st) { return st.device_state_dirty; }))
        return false;
    const auto& c = impl_->cfg;
    if (bytes < sizeof(PackedHeader) + sizeof(PackedLayer) * size_t(c.n_layers) + sizeof(uint64_t)) return false;
    core::SessionHasher hash;
    const auto host = [&](void* dst, size_t n) {
        if (n > bytes - sizeof(uint64_t) || !get(dst, n)) return false;
        hash.update(dst, n);
        bytes -= n;
        return true;
    };
    PackedHeader header;
    if (!host(header.data(), sizeof header) || header != packed_header(c)) return false;

    ScopedDevice dev(c.device_id);
    const auto ms = to_stream(main_stream);
    BasinKvPool staged;
    staged.init(c);
    std::vector<uint8_t> scratch;
    const auto gpu = [&](void* dst, size_t n) {
        if (scratch.size() < n) scratch.resize(n);
        if (!host(scratch.data(), n)) return false;
        bck(cudaMemcpy(dst, scratch.data(), n, cudaMemcpyHostToDevice), "packed snapshot upload");
        return true;
    };
    const size_t heads = c.n_head_kv, slots = c.resident_blocks();
    std::vector<int32_t> g2c(heads * slots), c2g;
    for (auto& st : staged.impl_->layers) {
        PackedLayer r;
        if (!host(r.data(), sizeof r) || r[0] > uint64_t(c.max_seq_len) ||
            (pos >= 0 && r[0] != uint64_t(pos)) ||
            r[1] > r[0] / c.block_size || (r[0] && r[1] < (r[0] - 1) / c.block_size) ||
            r[2] > uint64_t(INT64_MAX) || r[3] > 3)
            return false;
        st.seq_len = int32_t(r[0]);
        st.flushed_blks = int32_t(r[1]);
        st.step = int64_t(r[2]);
        st.archive_prefix_valid = (r[3] & 1) && st.reseed_prefix;
        st.sparse_reseed_needed = (r[3] & 2) != 0;
        if (!st.seq_len) continue;

        const size_t active_blocks = size_t((st.seq_len - 1) / c.block_size + 1);
        if (!host(g2c.data(), g2c.size() * sizeof(int32_t))) return false;
        c2g.assign(heads * active_blocks, -1);
        for (size_t h = 0; h < heads; ++h) {
            for (size_t s = 0; s < slots; ++s) {
                const int32_t block = g2c[h * slots + s];
                if (block == -1) continue;
                if (block < 0 || size_t(block) >= active_blocks) return false;
                auto& inverse = c2g[h * active_blocks + block];
                if (inverse != -1) return false;
                inverse = int32_t(s);
            }
        }
        if (!packed_planes(c, st, host, gpu)) return false;
        bck(cudaMemcpy(st.gpu_to_cpu, g2c.data(), g2c.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
            "packed snapshot page table");
        const size_t width = active_blocks * sizeof(int32_t);
        bck(cudaMemcpy2D(st.cpu_to_gpu, c.max_blocks() * sizeof(int32_t), c2g.data(), width, width,
                        heads, cudaMemcpyHostToDevice), "packed snapshot inverse page table");
    }
    uint64_t check;
    if (bytes != sizeof check || !get(&check, sizeof check) || check != hash.digest()) return false;
    for (auto& st : staged.impl_->layers) {
        set_scalars_kernel<<<1, 1, 0, ms>>>(st.d_seq_len, st.seq_len, st.d_step, st.step, st.d_eff_pos,
            st.seq_len ? staged.effective_pos(st.seq_len - 1) : 0);
        bck(cudaGetLastError(), "packed snapshot counters");
    }
    join_all_pending(main_stream);
    bck(cudaStreamSynchronize(ms), "packed snapshot commit");
    impl_.swap(staged.impl_);
    return true;
}

void BasinKvPool::pad_zeros_to(int32_t layer, int32_t target_seq_len, void* main_stream) {
    impl_->validate_layer(layer);
    if (target_seq_len < 0 || target_seq_len > impl_->cfg.max_seq_len)
        throw std::out_of_range("BasinKV zero pad target out of bounds");
    auto& st = impl_->layers[layer];
    if (!st.device_state_dirty && st.seq_len >= target_seq_len) return;
    if (collecting() || (impl_->cfg.fit_int8_scale && st.device_state_dirty))
        throw std::logic_error("BasinKV zero pad needs a committed sequence");
    ScopedDevice dev(impl_->cfg.device_id);
    auto ms = to_stream(main_stream);
    wait_layer_ready(layer, main_stream);
    impl_->sync_layer_if_dirty(layer, ms);
    const int32_t rows = std::min<int32_t>(target_seq_len - st.seq_len, 2048);
    if (rows <= 0) return;
    const size_t bytes = size_t(rows) * impl_->cfg.n_head_kv * impl_->cfg.head_dim * sizeof(float);
    auto* zero = static_cast<float*>(impl_->ensure_io_scratch(bytes));
    try {
        if (st.qsa_tags) bck(cudaMemsetAsync(st.qsa_tags, 0, sizeof(int), ms), "BasinKV zero pad clear QSA tags");
        bck(cudaMemsetAsync(zero, 0, bytes, ms), "BasinKV zero pad staging");
        for (int pos = st.seq_len; pos < target_seq_len;) {
            const int count = std::min(rows, target_seq_len - pos);
            append_prefill_chunk_f32(layer, zero, zero, pos, count, main_stream);
            pos += count;
        }
        bck(cudaStreamSynchronize(ms), "BasinKV zero pad commit");
    } catch (...) {
        (void) cudaStreamSynchronize(ms);
        throw;
    }
}

// ---- Test & diagnostic helpers ----

void BasinKvPool::score_layer_f32(int32_t layer, const float* q_f32, float* scores_out_dev, void* stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready(layer, stream);
    impl_->sync_layer_if_dirty(layer, s);
    const LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const int32_t nb = (st.seq_len + impl_->cfg.block_size - 1) / impl_->cfg.block_size;
    const int32_t elig_end = std::min<int32_t>(impl_->cfg.max_blocks(), std::max<int32_t>(0, nb - impl_->cfg.local_blocks));
    impl_->launch_score(layer, q_f32, scores_out_dev, impl_->cfg.sink_blocks, elig_end, nullptr, s);
}

void BasinKvPool::run_select_from_scores(int32_t layer, const float* scores_dev,
                                         int32_t elig_start, int32_t elig_end, int64_t step,
                                         int32_t cap_override, void* stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready(layer, stream);
    LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    st.sparse_reseed_needed = true;
    const int32_t eff_cap = (cap_override >= 0) ? std::min<int32_t>(cap_override, kMaxTransferCap)
                                                : std::min<int32_t>(impl_->cfg.transfer_cap, kMaxTransferCap);
    topk_evict_rebind_kernel<<<static_cast<unsigned>(impl_->cfg.n_head_kv), 256, 0, s>>>(
        scores_dev, st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
        st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid, st.admitted_counter,
        impl_->cfg.n_head_kv, impl_->cfg.max_blocks(), impl_->cfg.resident_blocks(),
        impl_->cfg.block_size, impl_->cfg.local_blocks, impl_->cfg.sink_blocks,
        impl_->cfg.local_slot_start(), elig_start, elig_end,
        nullptr, nullptr, eff_cap, step, impl_->cfg.successor_cofetch);
    bck(cudaGetLastError(), "run_select_from_scores");
}

void BasinKvPool::read_page_tables(int32_t layer, std::vector<int32_t>& gpu_to_cpu,
                                   std::vector<int32_t>& cpu_to_gpu, void* stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready(layer, stream);
    const LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    gpu_to_cpu.resize(static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.resident_blocks());
    cpu_to_gpu.resize(static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.max_blocks());
    bck(cudaMemcpyAsync(gpu_to_cpu.data(), st.gpu_to_cpu, gpu_to_cpu.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "read g2c");
    bck(cudaMemcpyAsync(cpu_to_gpu.data(), st.cpu_to_gpu, cpu_to_gpu.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "read c2g");
    bck(cudaStreamSynchronize(s), "read_page_tables sync");
}

void BasinKvPool::read_quest_index(int32_t layer, std::vector<int8_t>& k_min, std::vector<int8_t>& k_max,
                                   std::vector<float>& k_min_scale, std::vector<float>& k_max_scale, void* stream) {
    impl_->validate_layer(layer);
    if (impl_->cfg.index_mode != BasinIndexMode::kQuestInt8)
        throw std::logic_error("BasinKV: read_quest_index called in non-Quest mode");
    if (!impl_->cfg.layer_has_summary(layer))
        throw std::logic_error("BasinKV: no Quest summary for this layer");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready(layer, stream);
    const LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const size_t hm = static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.max_blocks();
    k_min.resize(hm * impl_->cfg.head_dim);
    k_max.resize(hm * impl_->cfg.head_dim);
    k_min_scale.resize(hm);
    k_max_scale.resize(hm);
    bck(cudaMemcpyAsync(k_min.data(), st.idx_k_min, k_min.size(), cudaMemcpyDeviceToHost, s), "read idx_k_min");
    bck(cudaMemcpyAsync(k_max.data(), st.idx_k_max, k_max.size(), cudaMemcpyDeviceToHost, s), "read idx_k_max");
    bck(cudaMemcpyAsync(k_min_scale.data(), st.idx_smin, hm * sizeof(float), cudaMemcpyDeviceToHost, s), "read idx_smin");
    bck(cudaMemcpyAsync(k_max_scale.data(), st.idx_smax, hm * sizeof(float), cudaMemcpyDeviceToHost, s), "read idx_smax");
    bck(cudaStreamSynchronize(s), "read_quest_index sync");
}

void BasinKvPool::read_sphere_index(int32_t layer, std::vector<uint8_t>& packed, std::vector<float>& scale,
                                    std::vector<uint16_t>& radii_f16, void* stream) {
    impl_->validate_layer(layer);
    if (impl_->cfg.index_mode != BasinIndexMode::kSphereInt4)
        throw std::logic_error("BasinKV: read_sphere_index called in non-Sphere mode");
    if (!impl_->cfg.layer_has_summary(layer))
        throw std::logic_error("BasinKV: no Sphere summary for this layer");
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready(layer, stream);
    const LayerState& st = impl_->layers[static_cast<size_t>(layer)];
    const size_t hm = static_cast<size_t>(impl_->cfg.n_head_kv) * impl_->cfg.max_blocks();
    packed.resize(hm * (impl_->cfg.head_dim / 2));
    scale.resize(hm);
    radii_f16.resize(hm * 2);
    bck(cudaMemcpyAsync(packed.data(), st.sphere_packed, packed.size(), cudaMemcpyDeviceToHost, s), "read sphere_packed");
    bck(cudaMemcpyAsync(scale.data(), st.sphere_scale, hm * sizeof(float), cudaMemcpyDeviceToHost, s), "read sphere_scale");
    bck(cudaMemcpyAsync(radii_f16.data(), st.sphere_radii, hm * 2 * sizeof(uint16_t), cudaMemcpyDeviceToHost, s), "read sphere_radii");
    bck(cudaStreamSynchronize(s), "read_sphere_index sync");
}

uint64_t BasinKvPool::read_admitted_count(int32_t layer, void* stream) {
    impl_->validate_layer(layer);
    ScopedDevice dev(impl_->cfg.device_id);
    cudaStream_t s = to_stream(stream);
    wait_layer_ready(layer, stream);
    uint64_t val = 0;
    bck(cudaMemcpyAsync(&val, impl_->layers[static_cast<size_t>(layer)].admitted_counter,
                        sizeof(uint64_t), cudaMemcpyDeviceToHost, s), "read admitted_counter");
    bck(cudaStreamSynchronize(s), "read_admitted_count sync");
    return val;
}

}  // namespace strata::poly
