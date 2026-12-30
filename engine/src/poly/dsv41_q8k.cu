// DSpark projections. Match dsv41_iq.inc's eight AVX2 lanes and its reduction
// order, including the two IQ1_M accumulators. CPU and CUDA share Q8_K inputs.
#include "dsv41_hybrid.hpp"
#include "strata/kernels/dp4a.hpp"
#include <cuda_runtime.h>
#include <type_traits>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

namespace strata::poly {
namespace {
constexpr int blocks = Dsv41Hybrid::hidden / QK_K;
static_assert(Dsv41Hybrid::width / QK_K * sizeof(block_q8_K) == Dsv41Hybrid::input_bytes);
static_assert(blocks * sizeof(block_q8_K) == Dsv41Hybrid::q8k_bytes);
constexpr unsigned ones = 0x01010101;
// Evaluate the host-only format predicate outside device functions.
template<int Type>
constexpr bool extended = Dsv41Hybrid::extended_type(Type);

// Byte-wise negation, with the same wrap at -128 as PSIGNB.
__device__ __forceinline__ int signed_bytes(unsigned q, unsigned mask) {
    return int(__vsub4(q ^ mask, mask));
}

__device__ __forceinline__ float horizontal(float x, bool ordered) {
    x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, 4, 8));
    x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, ordered ? 2 : 1, 8));
    return __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, ordered ? 1 : 2, 8));
}

// Q3_K has a 110-byte stride. Even a 4-byte group can start at 2 mod 4.
__device__ __forceinline__ unsigned load_pair16(const uint8_t* p) {
    const auto* u = reinterpret_cast<const uint16_t*>(p);
    return unsigned(u[0]) | (unsigned(u[1]) << 16);
}

// dot_iq1_s_q8_K_vidx's scalar delta follows the host compiler's FP
// contract (cmake/backends/quant.cmake). Its main vector always uses FMA.
__device__ __forceinline__ float iq1s_delta(float d, int delta, float acc) {
#if defined(_MSC_VER) && !defined(__clang__)
    return __fadd_rn(__fmul_rn(d, float(delta)), acc);
#else
    return __fmaf_rn(d, float(delta), acc);
#endif
}

// Each lane accumulates the same four consecutive elements of every 32
// as one AVX2 int32 lane. A pair of uses shares all weight loads, unpacking
// and grid lookups. Packed routes may have different weights, so use Rows=1.
template<int Type, int Inputs, int Outputs, int Rows>
__device__ __forceinline__ void extended_body(const uint8_t* weights, const block_q8_K* act,
                                              float* out, int first) {
    static_assert(extended<Type>);
    using Block = std::conditional_t<Type == 10, block_q2_K,
                  std::conditional_t<Type == 11, block_q3_K,
                  std::conditional_t<Type == 12, block_q4_K,
                  std::conditional_t<Type == 19, block_iq1_s, block_iq2_s>>>>;
    constexpr int nb = Inputs / QK_K;
    const int row = (int(blockIdx.x) * blockDim.x + threadIdx.x) / 8;
    const int lane = threadIdx.x & 7;
    const auto* x = reinterpret_cast<const Block*>(weights) + row * nb;
    const auto* y = act + first * nb;
    float acc[Rows]{}, correction[Rows]{};
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const Block& w = x[b];
        float dx, dm = 0;
        unsigned meta, high = 0;
        // Each lane fetches one group's metadata. Broadcast it within the
        // eight lanes below, retaining the local copy for the bsums term.
        if constexpr (Type == 10 || Type == 12) {
            const float2 scales = __half22float2(w.dm);
            dx = scales.x;
            dm = scales.y;
            if constexpr (Type == 10) {
                meta = reinterpret_cast<const uint16_t*>(w.scales)[lane];
            } else {
                const int i = lane & 3;
                const unsigned s = w.scales[i], m = w.scales[i+4], hi = w.scales[i+8];
                meta = lane < 4 ? (s & 63) | ((m & 63) << 8)
                                : (hi & 15) | ((s >> 6) << 4) | (((hi >> 4) | ((m >> 6) << 4)) << 8);
            }
        } else {
            dx = __half2float(w.d);
            if constexpr (Type == 11) {
                high = ~load_pair16(w.hmask + 4 * lane);
                const unsigned lo = reinterpret_cast<const uint16_t*>(w.scales)[lane & 3];
                const unsigned hi = reinterpret_cast<const uint16_t*>(w.scales + 8)[lane & 1];
                meta = ((lo >> (4 * (lane / 4))) & 0x0f0f) |
                       (((hi >> (2 * (lane / 2))) & 0x0303) << 4);
            } else if constexpr (Type == 19) {
                meta = w.qh[lane];
            } else {
                meta = w.qh[lane] | (unsigned(w.scales[lane]) << 8);
            }
        }

        int dots[Rows]{};
        unsigned packed = 0;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const unsigned info = __shfl_sync(0xffffffffu, meta, g, 8);
            int scale;
            unsigned values, negative = 0, zero = 0;
            if constexpr (Type == 10 || Type == 11) {
                if (g % 4 == 0) {
                    const auto* src = w.qs + (g / 4) * 32 + 4 * lane;
                    if constexpr (Type == 11) packed = load_pair16(src);
                    else packed = *reinterpret_cast<const unsigned*>(src);
                }
                values = (packed >> (2 * (g % 4))) & 0x03030303u;
                const int sc = info >> (8 * (lane / 4));
                if constexpr (Type == 11) {
                    // A clear high bit denotes a negative code in [-4,-1].
                    values = __vsub4(values, ((high >> g) & ones) << 2);
                    scale = (sc & 63) - 32;
                } else scale = sc & 15;
            } else if constexpr (Type == 12) {
                if (g % 2 == 0) packed = reinterpret_cast<const unsigned*>(w.qs)[8 * (g / 2) + lane];
                values = (packed >> (4 * (g & 1))) & 0x0f0f0f0fu;
                scale = info & 63;
            } else if constexpr (Type == 19) {
                const int id = w.qs[4 * g + lane / 2] | (((info >> (3 * (lane / 2))) & 7) << 8);
                const unsigned grid = (iq1s_grid_gpu[id] >> (4 * (lane & 1))) & 0x0f0f0f0fu;
                negative = __vcmpeq4(grid, 0);
                zero = __vcmpeq4(grid, ones);
                values = ones * (1 + 2 * ((info >> 12) & 7));
                scale = 1;
            } else {
                const int part = 4 * g + lane / 2;
                const int id = w.qs[part] | (((info >> (2 * (lane / 2))) & 3) << 8);
                values = reinterpret_cast<const unsigned*>(iq2s_grid)[2 * id + (lane & 1)];
                const unsigned signs = (w.qs[32 + part] >> (4 * (lane & 1))) * ones;
                negative = __vcmpeq4(signs & 0x08040201u, 0x08040201u);
                scale = 1 + 2 * ((info >> (8 + 4 * (lane / 4))) & 15);
            }
#pragma unroll
            for (int t = 0; t < Rows; ++t) {
                unsigned q = reinterpret_cast<const unsigned*>(y[t * nb + b].qs)[8 * g + lane];
                if constexpr (Type == 19 || Type == 22) q = signed_bytes(q, negative) & ~zero;
                dots[t] += scale * STRATA_DP4A(int(values), int(q), 0);
            }
        }
#pragma unroll
        for (int t = 0; t < Rows; ++t) {
            const auto& a = y[t * nb + b];
            const float d = __fmul_rn(a.d, dx);
            if constexpr (Type == 10 || Type == 12 || Type == 19) {
                const int lo = a.bsums[2 * lane], hi = a.bsums[2 * lane + 1];
                if constexpr (Type == 10) {
                    // Q2_K folds the minimum into the main lane BEFORE the dot.
                    const int m = lo * int((meta >> 4) & 15) + hi * int(meta >> 12);
                    acc[t] = __fmaf_rn(__fmul_rn(-a.d, dm), float(m), acc[t]);
                } else if constexpr (Type == 12) {
                    // Q4_K uses four independent minimum accumulators. Each
                    // neighbouring pair of lanes holds the same integer sum.
                    int m = (lo + hi) * int(meta >> 8);
                    m += __shfl_xor_sync(0xffffffffu, m, 1, 8);
                    correction[t] = __fmaf_rn(__fmul_rn(-a.d, dm), float(m), correction[t]);
                } else {
                    // IQ1_S reduces its signed shift in integer space once per block.
                    int delta = (lo + hi) * (1 + 2 * int((meta >> 12) & 7));
                    if (meta & 0x8000) delta = -delta;
#pragma unroll
                    for (int mask = 4; mask; mask >>= 1)
                        delta += __shfl_xor_sync(0xffffffffu, delta, mask, 8);
                    correction[t] = iq1s_delta(d, delta, correction[t]);
                }
            }
            acc[t] = __fmaf_rn(d, float(dots[t]), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
        float v = horizontal(acc[t], true);
        if constexpr (Type == 12) {
            float m = correction[t];
            m = __fadd_rn(m, __shfl_xor_sync(0xffffffffu, m, 4, 8));
            m = __fadd_rn(m, __shfl_xor_sync(0xffffffffu, m, 2, 8));
            v = __fadd_rn(v, m);
        } else if constexpr (Type == 19) v = __fadd_rn(v, __fmul_rn(IQ1S_DELTA, correction[t]));
        else if constexpr (Type == 22) v = __fmul_rn(.125f, v);
        if (!lane) out[(first + t) * Outputs + row] = v;
    }
}

template<int Type, int Inputs, int Outputs>
__global__ void extended_rows(const uint8_t* weights, const block_q8_K* act, float* out, int uses) {
    const int first = 2 * int(blockIdx.y);
    if (first + 1 < uses) extended_body<Type, Inputs, Outputs, 2>(weights, act, out, first);
    else extended_body<Type, Inputs, Outputs, 1>(weights, act, out, first);
}

template<int Type, int Inputs, int Outputs>
__device__ __forceinline__ void q8k_body(const uint8_t* weights, const block_q8_K* act, float* out, bool ordered) {
    constexpr int blocks = Inputs / QK_K;
    constexpr int stride = Type == 29 ? sizeof(block_iq1_m) :
                           Type == 16 ? sizeof(block_iq2_xxs) : sizeof(block_iq2_xs);
    const int row = (int(blockIdx.x) * blockDim.x + threadIdx.x) / 8;
    const int lane = threadIdx.x & 7, part = lane / 2;
    const auto* x = weights + row * blocks * stride;
    const auto* y = act + int(blockIdx.y) * blocks;
    float sum = 0, shift = 0;
#pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
        const auto* raw = x + b * stride;
        const auto* codes = reinterpret_cast<const unsigned*>(y[b].qs);
        int dot = 0, delta = 0;
        float dx;
        if constexpr (Type == 29) {
            const auto& w = *reinterpret_cast<const block_iq1_m*>(raw);
            const auto* sc = reinterpret_cast<const uint16_t*>(w.scales);
            const int d = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                          ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
            dx = __half2float(__ushort_as_half(static_cast<unsigned short>(d)));
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int scale = 1 + 2 * ((sc[g / 2] >> (6 * (g & 1) + 3 * (lane / 4))) & 7);
                const int hi = w.qh[2 * g + part / 2] >> (4 * (part & 1));
                const int id = w.qs[4 * g + part] | ((hi & 7) << 8);
                const unsigned grid = (iq1s_grid_gpu[id] >> (4 * (lane & 1))) & 0x0f0f0f0f;
                const unsigned q = codes[8 * g + lane];
                const int v = signed_bytes(q, __vcmpeq4(grid, 0)) & ~__vcmpeq4(grid, ones);
                const int z = signed_bytes(q, (hi & 8) ? ~0u : 0u);
                dot = STRATA_DP4A(int(ones * scale), v, dot);
                delta = STRATA_DP4A(int(ones * scale), z, delta);
            }
        } else {
            dx = __half2float(*reinterpret_cast<const half*>(raw)) * (ordered ? 1.f : .125f);
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const auto* p = raw + 2 + 8 * g;
                int scale, signs;
                uint64_t grid;
                if constexpr (Type == 16) {
                    const unsigned bits = unsigned(p[4]) | (unsigned(p[5]) << 8) |
                                          (unsigned(p[6]) << 16) | (unsigned(p[7]) << 24);
                    grid = iq2xxs_grid[p[part]];
                    scale = 1 + 2 * (bits >> 28);
                    signs = (bits >> (7 * part)) & 127;
                } else {
                    const int code = reinterpret_cast<const uint16_t*>(p)[part];
                    grid = iq2xs_grid[code & 511];
                    scale = 1 + 2 * ((raw[66 + g] >> (4 * (lane / 4))) & 15);
                    signs = code >> 9;
                }
                signs |= (__popc(signs) & 1) << 7;
                const unsigned bits = (signs >> (4 * (lane & 1))) * ones;
                const unsigned mask = __vcmpeq4(bits & 0x08040201u, 0x08040201u);
                const int v = signed_bytes(codes[8 * g + lane], mask);
                dot += scale * STRATA_DP4A(int(grid >> (32 * (lane & 1))), v, 0);
            }
        }
        const float factor = __fmul_rn(y[b].d, dx);
        sum = __fmaf_rn(factor, float(dot), sum);
        if constexpr (Type == 29) shift = __fmaf_rn(factor, float(delta), shift);
    }
    const float total = horizontal(sum, ordered);
    float value;
    if constexpr (Type == 29) value = __fadd_rn(total, IQ1M_DELTA * horizontal(shift, true));
    else value = ordered ? .125f * total : total;
    if (!lane) out[int(blockIdx.y) * Outputs + row] = value;
}
template<int Type, int Inputs, int Outputs>
__global__ void q8k_rows(const uint8_t* weights, const block_q8_K* act, float* out, bool ordered) {
    q8k_body<Type, Inputs, Outputs>(weights, act, out, ordered);
}

#if defined(__linux__) || defined(STRATA_DS41_R2_CUDA)
// Only the weight base changes between y slices. Keep the same eight lanes,
// block loop, FP operations and output address as the ordered single group.
template<int Type, int Inputs, int Outputs>
__global__ void q8k_routes(const __grid_constant__ Ds41RouteWeights weights,
                           const block_q8_K* act, float* out) {
    if constexpr (extended<Type>)
        extended_body<Type, Inputs, Outputs, 1>(weights.ptr[blockIdx.y], act, out, int(blockIdx.y));
    else q8k_body<Type, Inputs, Outputs>(weights.ptr[blockIdx.y], act, out, true);
}

template<int Inputs, int Outputs>
bool project_routes(int type, const Ds41RouteWeights& weights, const void* act,
                    float* out, int routes, void* stream) {
    constexpr int threads = 128;
    static_assert(Inputs % QK_K == 0 && (Outputs * 8) % threads == 0);
    const dim3 grid(Outputs * 8 / threads, routes);
    auto st = static_cast<cudaStream_t>(stream);
    const auto* a = static_cast<const block_q8_K*>(act);
    switch (type) {
    case 10: q8k_routes<10, Inputs, Outputs><<<grid, threads, 0, st>>>(weights, a, out); break;
    case 11: q8k_routes<11, Inputs, Outputs><<<grid, threads, 0, st>>>(weights, a, out); break;
    case 12: q8k_routes<12, Inputs, Outputs><<<grid, threads, 0, st>>>(weights, a, out); break;
    case 19: q8k_routes<19, Inputs, Outputs><<<grid, threads, 0, st>>>(weights, a, out); break;
    case 22: q8k_routes<22, Inputs, Outputs><<<grid, threads, 0, st>>>(weights, a, out); break;
    case 29: q8k_routes<29, Inputs, Outputs><<<grid, threads, 0, st>>>(weights, a, out); break;
    case 16: q8k_routes<16, Inputs, Outputs><<<grid, threads, 0, st>>>(weights, a, out); break;
    case 17: q8k_routes<17, Inputs, Outputs><<<grid, threads, 0, st>>>(weights, a, out); break;
    default: return false;
    }
    return true;
}
#endif

template<int Inputs, int Outputs>
bool project(int type, const uint8_t* w, const void* act, float* y, int uses, bool xs_exact, void* stream,
             int reduction_uses = 0) {
    if (!reduction_uses) reduction_uses = uses;
    constexpr int threads = 128;
    static_assert(Inputs % QK_K == 0 && (Outputs * 8) % threads == 0);
    const bool paired = Dsv41Hybrid::extended_type(type);
    if (paired && (uses < 1 || uses > Dsv41Hybrid::prompt_tile)) return false;
    const dim3 grid(Outputs * 8 / threads, paired ? (uses + 1) / 2 : uses);
    auto st = static_cast<cudaStream_t>(stream);
    const auto* a = static_cast<const block_q8_K*>(act);
    switch (type) {
    case 10: extended_rows<10, Inputs, Outputs><<<grid, threads, 0, st>>>(w, a, y, uses); break;
    case 11: extended_rows<11, Inputs, Outputs><<<grid, threads, 0, st>>>(w, a, y, uses); break;
    case 12: extended_rows<12, Inputs, Outputs><<<grid, threads, 0, st>>>(w, a, y, uses); break;
    case 19: extended_rows<19, Inputs, Outputs><<<grid, threads, 0, st>>>(w, a, y, uses); break;
    case 22: extended_rows<22, Inputs, Outputs><<<grid, threads, 0, st>>>(w, a, y, uses); break;
    case 29: q8k_rows<29, Inputs, Outputs><<<grid, threads, 0, st>>>(w, a, y, true); break;
    case 16: q8k_rows<16, Inputs, Outputs><<<grid, threads, 0, st>>>(w, a, y, reduction_uses < 5); break;
    case 17: q8k_rows<17, Inputs, Outputs><<<grid, threads, 0, st>>>(w, a, y, reduction_uses == 1 || xs_exact); break;
    default: return false;
    }
    return true;
}
}  // namespace

#if defined(__linux__) || defined(STRATA_DS41_R2_CUDA)
bool ds41_ordered_routes(bool gate_up, int type, const Ds41RouteWeights& weights,
                         const void* act, float* out, int routes, void* stream) {
    if (routes < 1 || routes > Dsv41Hybrid::max_routes) return false;
    using H = Dsv41Hybrid;
    return gate_up ? project_routes<H::width, 2 * H::hidden>(type, weights, act, out, routes, stream)
                   : project_routes<H::hidden, H::width>(type, weights, act, out, routes, stream);
}
#endif

// CPU down chooses the grouped reduction once for the complete run,
// including its final short tile. Keep the grid limited to the tile.
bool ds41_prompt_down_q8k(int type, const uint8_t* w, const void* act, float* y,
                          int uses, int group_uses, void* stream) {
    return project<Dsv41Hybrid::hidden, Dsv41Hybrid::width>(type, w, act, y, uses, false, stream, group_uses);
}
bool ds41_down_q8k(int type, const uint8_t* w, const void* act, float* y, int uses, bool xs_exact, void* stream) {
    return project<Dsv41Hybrid::hidden, Dsv41Hybrid::width>(type, w, act, y, uses, xs_exact, stream);
}
bool ds41_gate_up_q8k(int type, const uint8_t* w, const void* act, float* y, int uses, bool xs_exact, void* stream) {
    // The staging worker packs the two weight matrices consecutively.
    return project<Dsv41Hybrid::width, 2 * Dsv41Hybrid::hidden>(type, w, act, y, uses, xs_exact, stream);
}
}  // namespace strata::poly
