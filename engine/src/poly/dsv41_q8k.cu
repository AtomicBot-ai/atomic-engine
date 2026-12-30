// DSpark projections. Match dsv41_iq.inc's eight AVX2 lanes and its reduction
// order, including the two IQ1_M accumulators. CPU and CUDA share Q8_K inputs.
#include "dsv41_hybrid.hpp"
#include "strata/kernels/dp4a.hpp"
#include <cuda_runtime.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

namespace strata::poly {
namespace {
constexpr int blocks = Dsv41Hybrid::hidden / QK_K;
static_assert(Dsv41Hybrid::width / QK_K * sizeof(block_q8_K) == Dsv41Hybrid::input_bytes);
static_assert(blocks * sizeof(block_q8_K) == Dsv41Hybrid::q8k_bytes);
constexpr unsigned ones = 0x01010101;

// Byte-wise negation, with the same wrap at -128 as PSIGNB.
__device__ __forceinline__ int signed_bytes(unsigned q, unsigned mask) {
    return int(__vsub4(q ^ mask, mask));
}

__device__ __forceinline__ float horizontal(float x, bool ordered) {
    x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, 4, 8));
    x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, ordered ? 2 : 1, 8));
    return __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, ordered ? 1 : 2, 8));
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
    q8k_body<Type, Inputs, Outputs>(weights.ptr[blockIdx.y], act, out, true);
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
    const dim3 grid(Outputs * 8 / threads, uses);
    auto st = static_cast<cudaStream_t>(stream);
    const auto* a = static_cast<const block_q8_K*>(act);
    switch (type) {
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
