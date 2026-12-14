// FP16 verification from PolyStrata 71ceb110f973, adapted for Atomic's
// per-row staging and device step records. The next proposal can seal a
// block and change its earlier keys, so each row must finish before it.
// Portions of the warp-specialized prompt attention and compact verify attention kernels are adapted from
// Basalt / Infernix (NInfer) under the Apache-2.0 license.

#include "qwen4_qsa_verify.hpp"
#include "qwen4_kv_nvfp4.cuh"
#include "qwen4_kv_nvfp4_store.cuh"
#include "strata/kernels/pdl.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::poly {
namespace {

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }

void checked_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

bool device_is_sm80(int& dev_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    dev_out = dev;
    static std::atomic<int> sm_cache[64];
    int major = sm_cache[dev].load(std::memory_order_relaxed);
    if (major == 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        major = attr > 0 ? attr : -1;
        sm_cache[dev].store(major, std::memory_order_relaxed);
    }
    return major >= 8;
}

bool a16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

constexpr int HD = 256;
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float neg_inf() { return -__int_as_float(0x7f800000); }

__device__ __forceinline__ float ex2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mma16816_2(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = smem_addr(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void v_wait(int pending) {
    switch (pending) {
        case 0: cp_async_wait<0>(); break;
        case 1: cp_async_wait<1>(); break;
        case 2: cp_async_wait<2>(); break;
        case 3: cp_async_wait<3>(); break;
        case 4: cp_async_wait<4>(); break;
        case 5: cp_async_wait<5>(); break;
        case 6: cp_async_wait<6>(); break;
        default: cp_async_wait<7>(); break;
    }
}
#endif
constexpr int DEC_THREADS = 256;
constexpr int DEC_WARPS = DEC_THREADS / 32;
struct DecV3Args {
    const float* q;
    const uint16_t* k_f16;
    const uint16_t* v_f16;
    const int32_t* sel_ids;
    const int32_t* sel_count;
    int sel_cap;
    int n_head;
    int n_kv;
    int G;
    int n_chunks;
    long long stride;
    float scale;
    float* scratch;
    float* out;
};
__global__ void __launch_bounds__(DEC_THREADS)
qsa_merge_v2_kernel(DecV3Args a, int span_cells) {
    extern __shared__ __align__(16) float msm[];
    float* s_w = msm;
    float* s_l = msm + a.n_chunks;
    __shared__ float s_red[DEC_WARPS];
    pdl_trigger();
    pdl_wait();
    const int h = blockIdx.x, qi = blockIdx.y, d = threadIdx.x;
    const int G = a.G;
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * a.n_head * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * a.n_head;
    const int n_ids = a.sel_count[qi];
    const int nc = (n_ids > 0) ? min(a.n_chunks, (n_ids + span_cells - 1) / span_cells) : 0;
    const int kvh = h / G, hl = h % G;

    const float NEG = neg_inf();
    float mx = NEG;
    for (int c = d; c < nc; c += DEC_THREADS) {
        const int slot = kvh * a.n_chunks + c;
        const float m = part_m[slot * G + hl];
        const float l = part_l[slot * G + hl];
        s_w[c] = m;
        s_l[c] = l;
        if (l > 0.0f) mx = fmaxf(mx, m);
    }

    constexpr int PRE = 36;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * G + hl) * HD + d;
    const size_t cs = (size_t) G * HD;
    float xp[PRE];
#pragma unroll
    for (int j = 0; j < PRE; ++j) xp[j] = (j < nc) ? pa[(size_t) j * cs] : 0.0f;

    mx = warp_max(mx);
    if ((d & 31) == 0) s_red[d >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int w = 1; w < DEC_WARPS; ++w) M = fmaxf(M, s_red[w]);

    for (int c = d; c < nc; c += DEC_THREADS) {
        if (s_l[c] > 0.0f && M > NEG && s_w[c] > NEG) {
            s_w[c] = ex2_ftz(s_w[c] - M);
        } else {
            s_w[c] = 0.0f;
        }
    }
    __syncthreads();

    float L = 0.0f, acc = 0.0f;
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
        if (j >= nc) break;
        const float w = s_w[j];
        if (w == 0.0f) continue;
        L = fmaf(s_l[j], w, L);
        acc = fmaf(xp[j], w, acc);
    }
    for (int c = PRE; c < nc; ++c) {
        const float w = s_w[c];
        if (w == 0.0f) continue;
        L = fmaf(s_l[c], w, L);
        acc = fmaf(pa[(size_t) c * cs], w, acc);
    }

    const float o = L > 0.0f ? acc / L : 0.0f;
    const size_t out_idx = ((size_t) qi * a.n_head + h) * HD + d;
    a.out[out_idx] = o;
}

constexpr int VT = 32;
constexpr int VSPAN = 128;
constexpr int VTPS = VSPAN / VT;
constexpr int VROW = HD + 8;   // 264 halves = 528 B (16-byte aligned, bank-conflict-free for ldsm_x4)

template <int STG>
struct VSmem {   // FP16: staged directly into bank-free VROW tiles (zero expand)
    alignas(16) __half k_tile[STG][VT][VROW];
    alignas(16) __half v_tile[STG][VT][VROW];
    long long row[VSPAN];
};

template <int RP>
struct VCombine {
    float acc[RP][8][HD];
    float m[RP][8];
    float l[RP][8];
};
// PolyStrata 71ceb110f973 Q8 verification adapted to Atomic's two layouts.
// Resolve the live bounds inside the kernel: graph replay can follow a rewind.
struct DirectArgs : DecV3Args { QsaQ8View view; };
struct Nv4Args : DecV3Args { const uint8_t *keys, *values; };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 load_q8(const QsaQ8View& v, int r, int h, int lane, bool key) {
    const int end = int(*v.live) + v.offset + 1;
    if (r < 0 || r >= end) return make_uint4(0, 0, 0, 0);
    const int flushed = end / 16 * 16;
    const int8_t* src;
    float scale;
    if (r < flushed) {
        const auto& plane = v.sealed && r < *v.sealed ? v.mirror : v.archive;
        const size_t row = size_t(h) * plane.pitch + r;
        src = (key ? plane.k : plane.v) + row * HD;
        scale = (key ? plane.ks : plane.vs)[row];
    } else {
        const int physical = min(end / 16, v.slots - 1) * 16 + (r - flushed);
        const size_t row = size_t(physical) * 2 + h;
        src = (key ? v.k : v.v) + row * HD;
        scale = __half2float(__ushort_as_half((key ? v.ks : v.vs)[row * 8 + lane / 4]));
    }
    const int2 codes = reinterpret_cast<const int2*>(src)[lane];
    const auto* x = reinterpret_cast<const int8_t*>(&codes);
    return make_uint4(pack_h2(x[0] * scale, x[1] * scale), pack_h2(x[2] * scale, x[3] * scale),
                      pack_h2(x[4] * scale, x[5] * scale), pack_h2(x[6] * scale, x[7] * scale));
}
#endif

template <int RP, int NW, int STG, class Args = DecV3Args>
__global__ void __launch_bounds__(32 * NW)
verify_attn_kernel(Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NW >= 2 * RP && sizeof(VCombine<RP>) <= sizeof(VSmem<STG>) && STG <= 4,
                  "verify_attn: shape");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    VSmem<STG>& sm = *reinterpret_cast<VSmem<STG>*>(smem_raw);
    constexpr int NT = 32 * NW;
    pdl_trigger();
    pdl_wait();

    const int span = blockIdx.x, kvh = blockIdx.y, z = blockIdx.z;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int n_kv = a.n_kv;

    // Sparse QSA rows each have independent sel_ids[z], so each CTA serves row z (nr = 1).
    const int row = z;
    const int n_ids = a.sel_count[row];
    const int e0 = span * VSPAN;
    if (e0 >= n_ids) return;

    const int ntiles = min(VTPS, (n_ids - e0 + VT - 1) / VT);
    const int32_t* ids = a.sel_ids + (size_t) row * a.sel_cap;
    const int g = warp >> 1, w = warp & 1;   // g == 0 warps (w=0,1) run MMA; helper warps assist stage/expand
    const bool live = (g == 0);

    // Load 8 query heads into B operand registers (dims x 8 heads, FP16).
    uint32_t qf[HD / 16][2];
    if (live) {
        const float* q = a.q + ((size_t) row * a.n_head + (size_t) kvh * 8 + gid) * HD + 2 * lid;
#pragma unroll
        for (int k = 0; k < HD / 16; ++k) {
            const float2 x0 = *reinterpret_cast<const float2*>(q + 16 * k);
            const float2 x1 = *reinterpret_cast<const float2*>(q + 16 * k + 8);
            qf[k][0] = pack_h2(x0.x, x0.y);
            qf[k][1] = pack_h2(x1.x, x1.y);
        }
    }

    for (int j = t; j < ntiles * VT; j += NT) {
        const int e = e0 + j;
        long long r = -1;
        if (e < n_ids) {
            const int cell = ids[e];
            if (cell >= 0) r = cell;
        }
        sm.row[j] = r;
    }

    auto stage = [&](int i, bool key) {
        const long long* rr = sm.row + i * VT;
        __half(*dst)[VROW] = key ? sm.k_tile[i % STG] : sm.v_tile[i % STG];
        const uint16_t* src = key ? a.k_f16 : a.v_f16;
        for (int j = t; j < VT * (HD / 8); j += NT) {
            const int c = j / (HD / 8), o = j % (HD / 8);
            const long long r = rr[c];
            if constexpr (std::is_same_v<Args, DirectArgs>) {
                reinterpret_cast<uint4*>(dst[c])[o] = load_q8(a.view, int(r), kvh, o, key);
            } else if constexpr (std::is_same_v<Args, Nv4Args>) {
                reinterpret_cast<uint4*>(dst[c])[o] = r < 0 ? make_uint4(0, 0, 0, 0) :
                    nv4::load(key ? a.keys : a.values, size_t(r) * n_kv + kvh, o);
            } else if (r >= 0) {
                const size_t off = ((size_t) r * n_kv + kvh) * HD + o * 8;
                cp_async16(&dst[c][o * 8], src + off);
            } else {
                *reinterpret_cast<uint4*>(&dst[c][o * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    const float scale_log2 = a.scale * 1.4426950408889634f;
    const float NEG = neg_inf();
    float acc[HD / 16][4];
#pragma unroll
    for (int n_i = 0; n_i < HD / 16; ++n_i) acc[n_i][0] = acc[n_i][1] = acc[n_i][2] = acc[n_i][3] = 0.0f;
    float m_run[2] = {NEG, NEG}, l_run[2] = {0.0f, 0.0f};

    __syncthreads();
    const int pro = min(STG, ntiles);
    for (int j = 0; j < pro; ++j) {
        stage(j, true);
        cp_async_commit();
        stage(j, false);
        cp_async_commit();
    }

#pragma unroll 1
    for (int i = 0; i < ntiles; ++i) {
        const int issued = 2 * min(ntiles, STG + i);
        const bool more = (i + STG) < ntiles;
        v_wait(issued - (2 * i + 1));
        __syncthreads();
        const __half(*k_src)[VROW] = sm.k_tile[i % STG];

        uint32_t pb[2] = {0u, 0u};
        float al[2] = {1.0f, 1.0f};
        if (live) {
            float sq[4][4] = {};
#pragma unroll
            for (int k = 0; k < HD / 16; ++k) {
                uint32_t af[4];
                ldsm_x4(af, smem_addr(&k_src[w * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][k * 16 + (lane >> 4) * 8]));
                mma16816_2(sq[k & 3], af, qf[k][0], qf[k][1]);
            }
            float sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) sc[j] = (sq[0][j] + sq[1][j]) + (sq[2][j] + sq[3][j]);

            const int eb = e0 + i * VT + w * 16 + gid;
            const bool v0 = eb < n_ids && sm.row[i * VT + w * 16 + gid] >= 0;
            const bool v1 = eb + 8 < n_ids && sm.row[i * VT + w * 16 + gid + 8] >= 0;
            const float x0 = v0 ? sc[0] * scale_log2 : NEG;
            const float x1 = v0 ? sc[1] * scale_log2 : NEG;
            const float x2 = v1 ? sc[2] * scale_log2 : NEG;
            const float x3 = v1 ? sc[3] * scale_log2 : NEG;
            float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
#pragma unroll
            for (int o_s = 4; o_s <= 16; o_s <<= 1) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o_s));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o_s));
            }
            const float mn0 = fmaxf(m_run[0], mx0), mn1 = fmaxf(m_run[1], mx1);
            const float b0 = mn0 == NEG ? 0.0f : mn0;
            const float b1 = mn1 == NEG ? 0.0f : mn1;
            al[0] = (m_run[0] == NEG || mn0 == NEG) ? (mn0 == NEG ? 1.0f : 0.0f) : ex2_ftz(m_run[0] - mn0);
            al[1] = (m_run[1] == NEG || mn1 == NEG) ? (mn1 == NEG ? 1.0f : 0.0f) : ex2_ftz(m_run[1] - mn1);
            m_run[0] = mn0;
            m_run[1] = mn1;
            const float p0 = v0 ? ex2_ftz(x0 - b0) : 0.0f;
            const float p1 = v0 ? ex2_ftz(x1 - b1) : 0.0f;
            const float p2 = v1 ? ex2_ftz(x2 - b0) : 0.0f;
            const float p3 = v1 ? ex2_ftz(x3 - b1) : 0.0f;
            l_run[0] = fmaf(l_run[0], al[0], p0 + p2);
            l_run[1] = fmaf(l_run[1], al[1], p1 + p3);

            const uint32_t pk0 = pack_h2(p0, p1), pk1 = pack_h2(p2, p3);
            const int src = lid * 8 + gid / 2;
            const unsigned sel = (gid & 1) ? 0x7632u : 0x5410u;
            pb[0] = __byte_perm(__shfl_sync(0xffffffffu, pk0, src), __shfl_sync(0xffffffffu, pk0, src + 4), sel);
            pb[1] = __byte_perm(__shfl_sync(0xffffffffu, pk1, src), __shfl_sync(0xffffffffu, pk1, src + 4), sel);
        }

        v_wait(issued - (2 * i + 2));
        __syncthreads();   // k_tile[i % STG] fully consumed, v_tile[i % STG] ready
        if (more) {
            stage(i + STG, true);
            cp_async_commit();
        }
        const __half(*v_src)[VROW] = sm.v_tile[i % STG];

        if (live) {
#pragma unroll
            for (int n_i = 0; n_i < HD / 16; ++n_i) {
                acc[n_i][0] *= al[0];
                acc[n_i][1] *= al[1];
                acc[n_i][2] *= al[0];
                acc[n_i][3] *= al[1];
                uint32_t af[4];
                ldsm_x4_t(af, smem_addr(&v_src[w * 16 + (lane & 7) + (lane >> 4) * 8]
                                              [n_i * 16 + ((lane >> 3) & 1) * 8]));
                mma16816_2(acc[n_i], af, pb[0], pb[1]);
            }
        }

        __syncthreads();   // v_tile[i % STG] fully consumed before staging i + STG
        if (more) {
            stage(i + STG, false);
            cp_async_commit();
        }
    }
    cp_async_wait<0>();

    if (live) {
#pragma unroll
        for (int o_s = 4; o_s <= 16; o_s <<= 1) {
            l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], o_s);
            l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], o_s);
        }
    }

    VCombine<RP>& cb = *reinterpret_cast<VCombine<RP>*>(smem_raw);
    __syncthreads();
    if (live && w == 1) {
#pragma unroll
        for (int n_i = 0; n_i < HD / 16; ++n_i) {
            cb.acc[0][2 * lid][16 * n_i + gid] = acc[n_i][0];
            cb.acc[0][2 * lid + 1][16 * n_i + gid] = acc[n_i][1];
            cb.acc[0][2 * lid][16 * n_i + gid + 8] = acc[n_i][2];
            cb.acc[0][2 * lid + 1][16 * n_i + gid + 8] = acc[n_i][3];
        }
        if (gid == 0) {
            cb.m[0][2 * lid] = m_run[0];
            cb.m[0][2 * lid + 1] = m_run[1];
            cb.l[0][2 * lid] = l_run[0];
            cb.l[0][2 * lid + 1] = l_run[1];
        }
    }
    __syncthreads();
    if (!live || w != 0) return;

    float w0[2], w1[2], mc[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float m1 = cb.m[0][2 * lid + j], l1 = cb.l[0][2 * lid + j];
        mc[j] = fmaxf(m_run[j], m1);
        w0[j] = (l_run[j] > 0.0f && mc[j] > NEG) ? ex2_ftz(m_run[j] - mc[j]) : 0.0f;
        w1[j] = (l1 > 0.0f && mc[j] > NEG) ? ex2_ftz(m1 - mc[j]) : 0.0f;
        l_run[j] = fmaf(l1, w1[j], l_run[j] * w0[j]);
    }

    float* part_acc = a.scratch + (size_t) row * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * a.n_head * HD;
    float* part_l = part_m + (size_t) a.n_chunks * a.n_head;
    const int slot = kvh * a.n_chunks + span;
    float* pa = part_acc + (size_t) slot * 8 * HD;
#pragma unroll
    for (int n_i = 0; n_i < HD / 16; ++n_i) {
        pa[(2 * lid) * HD + 16 * n_i + gid] = fmaf(cb.acc[0][2 * lid][16 * n_i + gid], w1[0], acc[n_i][0] * w0[0]);
        pa[(2 * lid + 1) * HD + 16 * n_i + gid] =
            fmaf(cb.acc[0][2 * lid + 1][16 * n_i + gid], w1[1], acc[n_i][1] * w0[1]);
        pa[(2 * lid) * HD + 16 * n_i + gid + 8] =
            fmaf(cb.acc[0][2 * lid][16 * n_i + gid + 8], w1[0], acc[n_i][2] * w0[0]);
        pa[(2 * lid + 1) * HD + 16 * n_i + gid + 8] =
            fmaf(cb.acc[0][2 * lid + 1][16 * n_i + gid + 8], w1[1], acc[n_i][3] * w0[1]);
    }
    if (gid == 0) {
        part_m[slot * 8 + 2 * lid] = mc[0];
        part_m[slot * 8 + 2 * lid + 1] = mc[1];
        part_l[slot * 8 + 2 * lid] = l_run[0];
        part_l[slot * 8 + 2 * lid + 1] = l_run[1];
    }
#endif
}

// ---- Dynamic shared memory opt-in helpers ----

template <typename Fn>
bool opt_in_smem_once(int dev, std::atomic<bool> (&done)[64], Fn kernel, size_t bytes, bool prefer_smem = true) {
    if (done[dev].load(std::memory_order_acquire)) return true;
    if (bytes > 48 * 1024) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    if (prefer_smem) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
    }
    done[dev].store(true, std::memory_order_release);
    return true;
}


}  // namespace

bool q4_qsa_verify_q8_ready(const float* q, const float* scratch, size_t scratch_floats) {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_QSA_V3_VERIFY_Q8");
        return v && !std::strcmp(v, "1");
    }();
    constexpr int spans = (2052 + VSPAN - 1) / VSPAN;
    int dev = 0;
    if (!enabled || !q || !scratch || !a16(q) || scratch_floats < spans * 16 * (HD + 2) ||
        !device_is_sm80(dev)) return false;
    static std::atomic<bool> done[64];
    return opt_in_smem_once(dev, done, verify_attn_kernel<1, 8, 2, DirectArgs>, sizeof(VSmem<2>));
}

void q4_qsa_verify_q8_tc(const float* q, const QsaQ8View& view, const int* ids,
                         const int* steps, float* out, float* scratch, void* stream) {
    constexpr int cap = 2052, spans = (cap + VSPAN - 1) / VSPAN;
    DecV3Args base{q, nullptr, nullptr, ids, steps + 3, cap, 16, 2, 8, spans,
                   spans * 16 * (HD + 2), 1.f / 16, scratch, out};
    DirectArgs args{base, view};
    launch_pdl(verify_attn_kernel<1, 8, 2, DirectArgs>, dim3(spans, 2), dim3(256), sizeof(VSmem<2>), cs(stream), args);
    launch_pdl(qsa_merge_v2_kernel, dim3(16), dim3(DEC_THREADS), 2 * spans * sizeof(float), cs(stream), base, VSPAN);
    checked_launch("QSA v3 direct Q8 verify");
    static const int logged = std::fprintf(stderr, "Qwen4 CUDA: QSA v3 direct Q8 verify active\n");
    (void) logged;
}

void q4_append_nvfp4(const float* k, const float* v, uint8_t* keys, uint8_t* vals, int64_t pos,
                     int rows, const long long* live, void* stream) {
    q4_kv_store_nvfp4_kernel<<<dim3(rows, 2, 2), 256, 0, cs(stream)>>>(
        k, v, keys, vals, 2, 256, pos, live, 0, 0);
    checked_launch("Qwen4 NVFP4 append");
}

template <class T>
bool q4_qsa_verify_impl(const float* q, const T* keys, const T* values,
                      const int* ids, const int* steps, float* out, float* scratch,
                      size_t scratch_floats, void* stream) {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_QSA_V3");
        return v && !std::strcmp(v, "1");
    }();
    constexpr int cap = 2052, spans = (cap + VSPAN - 1) / VSPAN;
    constexpr int heads = 16, kv_heads = 2, stages = 2, warps = 8;
    constexpr size_t stride = spans * heads * (HD + 2);
    constexpr bool nv = std::is_same_v<T, uint8_t>;
    int dev = 0;
    if ((!enabled && !nv) || !q || !keys || !values || !ids || !steps || !out || !scratch ||
        scratch_floats < stride || !a16(q) || !a16(keys) || !a16(values) || !device_is_sm80(dev))
        return false;
    static std::atomic<bool> done[64];
    using Args = std::conditional_t<nv, Nv4Args, DecV3Args>;
    constexpr size_t bytes = sizeof(VSmem<stages>);
    if (!opt_in_smem_once(dev, done, verify_attn_kernel<1, warps, stages, Args>, bytes)) return false;
    Args a{};
    static_cast<DecV3Args&>(a) = {q, nullptr, nullptr, ids, steps + 3, cap, heads, kv_heads, 8, spans, stride, 1.f / 16, scratch, out};
    if constexpr (nv) {
        a.keys = keys;
        a.values = values;
    } else {
        a.k_f16 = keys;
        a.v_f16 = values;
    }
    launch_pdl(verify_attn_kernel<1, warps, stages, Args>, dim3(spans, kv_heads), dim3(32 * warps), bytes, cs(stream), a);
    launch_pdl(qsa_merge_v2_kernel, dim3(heads), dim3(DEC_THREADS), 2 * spans * sizeof(float), cs(stream), static_cast<DecV3Args>(a), VSPAN);
    checked_launch("QSA v3 verify");
    static const int logged = std::fprintf(stderr, "Qwen4 CUDA: QSA v3 verify %s active\n", nv ? "NVFP4" : "FP16");
    (void) logged;
    return true;
}

bool q4_qsa_verify_tc(const float* q, const uint16_t* keys, const uint16_t* values,
                      const int* ids, const int* steps, float* out, float* scratch,
                      size_t scratch_floats, void* stream) {
    return q4_qsa_verify_impl(q, keys, values, ids, steps, out, scratch, scratch_floats, stream);
}

bool q4_qsa_verify_nvfp4_tc(const float* q, const uint8_t* keys, const uint8_t* values,
                      const int* ids, const int* steps, float* out, float* scratch,
                      size_t scratch_floats, void* stream) {
    return q4_qsa_verify_impl(q, keys, values, ids, steps, out, scratch, scratch_floats, stream);
}

namespace {

// PolyStrata 71ceb110f973 through 0903bdb96a62. HD256, G8 staged FP16 or resident Q8_0.
// Dense queries see a causal prefix. Horizon queries see only their own
// selected IDs, even when other rows have staged a larger union.
constexpr int TILE = 16, THREADS = 128, NWARP = THREADS / 32;
constexpr int QROW = HD * 2, F16_ROW = QROW, KROW = HD, NSC_Q8 = HD / 32;
constexpr int Q8_TILE_BYTES = TILE * (KROW + NSC_Q8 * 2);
constexpr int G = 8, OSTRIDE = HD + 16;

template <bool Q8>
struct PromptSmem {
    static constexpr int stage_bytes = Q8 ? Q8_TILE_BYTES : TILE * F16_ROW;
    alignas(16) unsigned char q[16 * QROW];
    alignas(16) unsigned char stage[NWARP][2][stage_bytes];
    float qmax[NWARP];
    float mw[NWARP][8];
    float lw[NWARP][8];
};
static_assert(G * OSTRIDE * sizeof(float) <= 2 * Q8_TILE_BYTES, "merge uses K/V storage");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void ldsm_x2(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ int q_position(int d) {
    const int local = d & 15;
    return (d & ~15) + (((local & 2) != 0 ? 8 : 0) + 2 * (local >> 2) + (local & 1));
}

__device__ __forceinline__ void widen_codes(uint32_t codes, uint32_t& lo, uint32_t& hi) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x5140);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x7362);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&e), off);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&o), off);
    lo = *reinterpret_cast<const uint32_t*>(&l);
    hi = *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void decode_v_pair(uint32_t codes, __half2 scales, uint32_t& even, uint32_t& odd) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x4240);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x4341);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 ve = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&e), off), scales);
    const __half2 vo = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&o), off), scales);
    even = *reinterpret_cast<const uint32_t*>(&ve);
    odd = *reinterpret_cast<const uint32_t*>(&vo);
}
__device__ __forceinline__ int swz16(int row, int row_bytes, int chunk) {
    return row * row_bytes + ((chunk ^ (row & 7)) << 4);
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void cp_async_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned sa = smem_addr(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
#endif

template <bool Selected, bool Q8 = false, bool Nv4 = false>
__global__ void __launch_bounds__(THREADS, 1)
prompt_kernel(const float* queries, const void* keys, const void* values, int pos, float* out,
              const int* ids, const int* steps, const uint16_t* k_scales, const uint16_t* v_scales) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    constexpr int VOFF = PromptSmem<Q8>::stage_bytes;
    auto& S = *reinterpret_cast<PromptSmem<Q8>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    constexpr int n_kv = 2;
    const size_t offset = ((size_t) qi * n_kv + kvh) * G * HD;
    const float* q = queries + offset;
    float* attn = out + offset;
    const int n = Selected ? steps[4 * qi + 3] : pos + qi + 1;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, lid = lane & 3;

    // Power-of-two prescale over all G query heads so FP16 MMA stays out of overflow and subnormals.
    float qm = 0.0f;
    const float4* const qv = reinterpret_cast<const float4*>(q);
    for (int i = t; i < G * (HD / 4); i += THREADS) {
        const float4 v = qv[i];
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    qm = warp_max(qm);
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(1.4426950408889634f / 16.f, qe - 14);

    for (int r = warp; r < 16; r += NWARP) {
#pragma unroll
        for (int k = 0; k < HD / 32; ++k) {
            const int d = lane + 32 * k;
            const float v = r < G ? q[(size_t) r * HD + d] * qup : 0.0f;
            const int e = Q8 ? q_position(d) : d;
            *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(v);
        }
    }
    __syncthreads();

    const int n_tiles = (n > 0) ? ((n + TILE - 1) / TILE) : 0;
    unsigned char* stg = &S.stage[warp][0][0];

    auto issue = [&](int tile, const void* data, const uint16_t* scales, unsigned char* dst) {
        if constexpr (Q8) {
            // PolyStrata 71ceb110: select the same physical row for codes
            // and scales. The last tile may use only part of the list.
            const auto* codes = static_cast<const int8_t*>(data);
            const int c = tile * TILE + (lane & (TILE - 1));
            int cell = -1;
            if constexpr (Selected) {
                if (c < n) cell = __ldg(ids + size_t(qi) * 2052 + c);
            }
#pragma unroll
            for (int j = 0; j < TILE / 2; ++j) {
                const int row = 2 * j + (lane >> 4);
                const int idx = Selected ? __shfl_sync(0xffffffffu, cell, row) : tile * TILE + row;
                const bool valid = Selected ? idx >= 0 : idx < n;
                const size_t off = valid ? (size_t(idx) * n_kv + kvh) * HD + (lane & 15) * 16 : 0;
                cp_async_zfill(dst + swz16(row, KROW, lane & 15), codes + off, valid);
            }
            if (lane < TILE) {
                const int idx = Selected ? cell : c;
                const bool valid = Selected ? idx >= 0 : idx < n;
                const size_t off = valid ? (size_t(idx) * n_kv + kvh) * NSC_Q8 : 0;
                cp_async_zfill(dst + TILE * KROW + lane * 16, scales + off, valid);
            }
        } else {
            const auto* pool = static_cast<const uint16_t*>(data);
            const int c = tile * TILE + (lane & (TILE - 1));
            int cell = -1;
            if constexpr (Selected) {
                if (c < n) cell = __ldg(ids + size_t(qi) * 2052 + c);
            }
#pragma unroll
            for (int row = 0; row < TILE; ++row) {
                const int r = tile * TILE + row;
                const int idx = Selected ? __shfl_sync(0xffffffffu, cell, row) : r;
                const bool valid = Selected ? idx >= 0 : r < n;
                auto* target = dst + swz16(row, F16_ROW, lane);
                if constexpr (Nv4) {
                    *reinterpret_cast<uint4*>(target) = valid ? nv4::load(data, size_t(idx) * n_kv + kvh, lane)
                                                              : make_uint4(0, 0, 0, 0);
                } else {
                    const size_t off = valid ? (((size_t) idx * n_kv + kvh) * HD + lane * 8) : 0;
                    cp_async_zfill(target, pool + off, valid);
                }
            }
        }
    };

    float o[16][2][4];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h) o[b][h][0] = o[b][h][1] = o[b][h][2] = o[b][h][3] = 0.0f;
    float m0 = neg_inf(), l0 = 0.0f;

    const int my_tiles = warp < n_tiles ? (n_tiles - warp + NWARP - 1) / NWARP : 0;
    if (my_tiles > 0) issue(warp, keys, k_scales, stg);
    cp_async_commit();
    if (my_tiles > 0) issue(warp, values, v_scales, stg + VOFF);
    cp_async_commit();

    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
    for (int j = 0; j < my_tiles; ++j) {
        const int tile = warp + j * NWARP;
        const unsigned char* k_s = stg;
        const unsigned char* v_s = stg + VOFF;
        cp_async_wait<1>();
        __syncwarp();

        float score[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;

        if constexpr (Q8) {
            const auto* ksc = reinterpret_cast<const __half*>(k_s + TILE * KROW);
            // PolyStrata Kvq8: 8 scale groups of 32 dims (2 MMA k-steps per scale group).
#pragma unroll
            for (int g = 0; g < NSC_Q8; ++g) {
                float acc[2][4];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int kb = g * 2 + kk;
                    uint32_t qa[4], rb[2], b[2];
                    ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                    ldsm_x2(rb, smem_addr(k_s + swz16(lane & 15, KROW, kb)));
                    widen_codes(rb[0], b[0], b[1]);
                    mma16816(acc[0], qa, b);
                    widen_codes(rb[1], b[0], b[1]);
                    mma16816(acc[1], qa, b);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int key = nt * 8 + 2 * lid;
                    const float ks0 = __half2float(ksc[key * NSC_Q8 + g]);
                    const float ks1 = __half2float(ksc[(key + 1) * NSC_Q8 + g]);
                    score[nt][0] = fmaf(ks0, acc[nt][0], score[nt][0]);
                    score[nt][1] = fmaf(ks1, acc[nt][1], score[nt][1]);
                    score[nt][2] = fmaf(ks0, acc[nt][2], score[nt][2]);
                    score[nt][3] = fmaf(ks1, acc[nt][3], score[nt][3]);
                }
            }
        } else {
            const int k_row = (lane & 7) + ((lane >> 4) << 3), k_half = (lane >> 3) & 1;
#pragma unroll
            for (int kb = 0; kb < HD / 16; ++kb) {
                uint32_t qa[4], kb_reg[4];
                ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                ldsm_x4(kb_reg, smem_addr(k_s + swz16(k_row, F16_ROW, 2 * kb + k_half)));
                mma16816(score[0], qa, kb_reg);
                mma16816(score[1], qa, kb_reg + 2);
            }
        }

        // K consumed: kick off next tile's K while softmax and P*V run.
        __syncwarp();
        if (j + 1 < my_tiles) issue(tile + NWARP, keys, k_scales, stg);
        cp_async_commit();

        // NaN-safe online softmax (log2 domain).
        const float NEG = neg_inf();
        float bm0 = NEG;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c = tile * TILE + nt * 8 + 2 * lid;
            score[nt][0] = c < n ? score[nt][0] * qdown : NEG;
            score[nt][1] = c + 1 < n ? score[nt][1] * qdown : NEG;
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
        }
        const float nm0 = fmaxf(m0, bm0);
        const float base0 = nm0 == NEG ? 0.0f : nm0;
        const float al0 = (m0 == NEG || nm0 == NEG) ? 0.0f : ex2_ftz(m0 - nm0);
        m0 = nm0;

        float pr[2][2], bl0 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pr[nt][0] = score[nt][0] == NEG ? 0.0f : ex2_ftz(score[nt][0] - base0);
            pr[nt][1] = score[nt][1] == NEG ? 0.0f : ex2_ftz(score[nt][1] - base0);
            bl0 += pr[nt][0] + pr[nt][1];
        }
        l0 = fmaf(l0, al0, bl0);
        if (!__all_sync(0xffffffffu, al0 == 1.0f)) {
#pragma unroll
            for (int b = 0; b < 16; ++b)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    o[b][h][0] *= al0;
                    o[b][h][1] *= al0;
                }
        }

        if constexpr (Q8) {
            const auto* vsc = reinterpret_cast<const __half*>(v_s + TILE * KROW);
            cp_async_wait<1>();
            __syncwarp();
            // Scan all 16 * 8 = 128 FP16 scales (4 halves = 2 half2 per lane) to keep code*scale in FP16 range.
            const __half2* vp = reinterpret_cast<const __half2*>(vsc) + 2 * lane;
            const __half2 p0 = vp[0], p1 = vp[1];
            float vmax = fmaxf(fmaxf(fabsf(__low2float(p0)), fabsf(__high2float(p0))),
                               fmaxf(fabsf(__low2float(p1)), fabsf(__high2float(p1))));
            vmax = warp_max(vmax);
            int shift = 0;
            while (shift < 14 && ldexpf(vmax, -shift) > 256.0f) ++shift;
            const float up = ldexpf(1.0f, shift);
            uint32_t pa[4];
            pa[0] = pack_h2(pr[0][0] * up, pr[0][1] * up);
            pa[1] = 0;
            pa[2] = pack_h2(pr[1][0] * up, pr[1][1] * up);
            pa[3] = 0;
            const __half2 down = __float2half2_rn(ldexpf(1.0f, -shift));

            const int key = 2 * lid;
            const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_mat2 = lane >> 4;
#pragma unroll
            for (int db = 0; db < 16; db += 2) {
                uint32_t r[4];
                ldsm_x4_t(r, smem_addr(v_s + swz16(v_row, KROW, db + v_mat2)));
                const int g = db >> 1;   // 32-dim scale group covering chunks db and db+1
                const __half2 s01 = __hmul2(__halves2half2(vsc[key * NSC_Q8 + g], vsc[(key + 1) * NSC_Q8 + g]), down);
                const __half2 s89 =
                    __hmul2(__halves2half2(vsc[(key + 8) * NSC_Q8 + g], vsc[(key + 9) * NSC_Q8 + g]), down);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t e0, o0, e1, o1;
                    decode_v_pair(r[2 * h], s01, e0, o0);
                    decode_v_pair(r[2 * h + 1], s89, e1, o1);
                    const uint32_t be[2] = {e0, e1}, bo[2] = {o0, o1};
                    mma16816(o[db + h][0], pa, be);
                    mma16816(o[db + h][1], pa, bo);
                }
            }
        } else {
            uint32_t pa[4];
            pa[0] = pack_h2(pr[0][0], pr[0][1]);
            pa[1] = 0;
            pa[2] = pack_h2(pr[1][0], pr[1][1]);
            pa[3] = 0;
            cp_async_wait<1>();
            __syncwarp();
            const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_half = lane >> 4;
#pragma unroll
            for (int c = 0; c < HD / 8; c += 2) {
                uint32_t r[4];
                ldsm_x4_t(r, smem_addr(v_s + swz16(v_row, F16_ROW, c + v_half)));
                mma16816(o[c / 2][0], pa, r);
                mma16816(o[c / 2][1], pa, r + 2);
            }
        }

        __syncwarp();
        if (j + 1 < my_tiles) issue(tile + NWARP, values, v_scales, stg + VOFF);
        cp_async_commit();
    }
    cp_async_wait<0>();

    // Merge the four warps' partial softmaxes through SMEM.
    if (lid == 0) {
        S.mw[warp][gid] = m0;
    }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
    }
    if (lid == 0) {
        S.lw[warp][gid] = l0;
    }
    __syncthreads();

    const float NEG_M = neg_inf();
    float M0 = NEG_M;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
        M0 = fmaxf(M0, S.mw[w][gid]);
    }
    const float f0 = (m0 == NEG_M || M0 == NEG_M) ? 0.0f : ex2_ftz(m0 - M0);
    float* mrg = reinterpret_cast<float*>(&S.stage[0][0][0]);
#pragma unroll
    for (int b = 0; b < 16; ++b) {
        float* r0 = mrg + ((size_t) warp * G + gid) * OSTRIDE;
        if constexpr (Q8) {
            *reinterpret_cast<float4*>(r0 + 16 * b + 4 * lid) =
                make_float4(o[b][0][0] * f0, o[b][1][0] * f0, o[b][0][1] * f0, o[b][1][1] * f0);
        } else {
            const int dl = 16 * b + 2 * lid;
            *reinterpret_cast<float2*>(r0 + dl) = make_float2(o[b][0][0] * f0, o[b][0][1] * f0);
            *reinterpret_cast<float2*>(r0 + dl + 8) = make_float2(o[b][1][0] * f0, o[b][1][1] * f0);
        }
    }
    __syncthreads();
    for (int i = t; i < G * (HD / 4); i += THREADS) {
        const int r = i / (HD / 4);
        const int dl = (i % (HD / 4)) * 4;
        float Mr = NEG_M;
#pragma unroll
        for (int w = 0; w < NWARP; ++w) Mr = fmaxf(Mr, S.mw[w][r]);
        float L = 0.0f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int w = 0; w < NWARP; ++w) {
            const float mw = S.mw[w][r];
            L += (mw == NEG_M || Mr == NEG_M) ? 0.0f : S.lw[w][r] * ex2_ftz(mw - Mr);
            const float4 v = *reinterpret_cast<const float4*>(mrg + ((size_t) w * G + r) * OSTRIDE + dl);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        const float inv = L > 0.0f ? 1.0f / L : 0.0f;
        reinterpret_cast<float4*>(attn)[i] = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
    }
#endif
}

}  // namespace

template <class T>
bool q4_qsa_prompt_impl(const float* q, const T* keys, const T* values,
                      int64_t pos, int rows, float* out, void* stream) {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_QSA_V3_PROMPT");
        return v && !std::strcmp(v, "1");
    }();
    constexpr bool nv = std::is_same_v<T, uint8_t>;
    int dev = 0;
    if ((!enabled && !nv) || rows <= 0 || pos < 0 || pos > INT32_MAX - rows - TILE ||
        !q || !keys || !values || !out || !a16(q) || !a16(keys) || !a16(values) || !a16(out) ||
        !device_is_sm80(dev)) return false;
    static std::atomic<bool> done[64];
    if (!opt_in_smem_once(dev, done, prompt_kernel<false, false, nv>, sizeof(PromptSmem<false>))) return false;
    prompt_kernel<false, false, nv><<<dim3(rows, 2), THREADS, sizeof(PromptSmem<false>), cs(stream)>>>(
        q, keys, values, (int) pos, out, nullptr, nullptr, nullptr, nullptr);
    checked_launch("QSA v3 prompt");
    static const int logged = std::fprintf(stderr, "Qwen4 CUDA: QSA v3 %s prompt active rows=%d\n", nv ? "NVFP4" : "staged FP16", rows);
    (void) logged;
    return true;
}

bool q4_qsa_prompt_tc(const float* q, const uint16_t* keys, const uint16_t* values,
                      int64_t pos, int rows, float* out, void* stream) {
    return q4_qsa_prompt_impl(q, keys, values, pos, rows, out, stream);
}

bool q4_qsa_prompt_nvfp4_tc(const float* q, const uint8_t* keys, const uint8_t* values,
                      int64_t pos, int rows, float* out, void* stream) {
    return q4_qsa_prompt_impl(q, keys, values, pos, rows, out, stream);
}

template <class T>
bool q4_qsa_selected_impl(const float* q, const T* keys, const T* values,
                        const int* ids, const int* steps, int rows, float* out, void* stream) {
    constexpr bool nv = std::is_same_v<T, uint8_t>;
    int dev = 0;
    if (rows <= 0 || rows > INT32_MAX / 4 || !ids || !steps || !q || !keys || !values || !out ||
        !a16(q) || !a16(keys) || !a16(values) || !a16(out) || !device_is_sm80(dev)) return false;
    static std::atomic<bool> done[64];
    if (!opt_in_smem_once(dev, done, prompt_kernel<true, false, nv>, sizeof(PromptSmem<false>))) return false;
    prompt_kernel<true, false, nv><<<dim3(rows, 2), THREADS, sizeof(PromptSmem<false>), cs(stream)>>>(
        q, keys, values, 0, out, ids, steps, nullptr, nullptr);
    checked_launch("QSA v3 selective prompt");
    return true;
}

bool q4_qsa_selected_tc(const float* q, const uint16_t* keys, const uint16_t* values,
                        const int* ids, const int* steps, int rows, float* out, void* stream) {
    return q4_qsa_selected_impl(q, keys, values, ids, steps, rows, out, stream);
}

bool q4_qsa_selected_nvfp4_tc(const float* q, const uint8_t* keys, const uint8_t* values,
                        const int* ids, const int* steps, int rows, float* out, void* stream) {
    return q4_qsa_selected_impl(q, keys, values, ids, steps, rows, out, stream);
}

bool q4_qsa_selected_q8_tc(const float* q, const int8_t* keys, const uint16_t* ks, const int8_t* values,
                           const uint16_t* vs, const int* ids, const int* steps, int rows, float* out, void* stream) {
    int dev = 0;
    if (rows <= 0 || rows > INT32_MAX / 4 || !ids || !steps || !q || !keys || !values || !ks || !vs || !out ||
        !a16(q) || !a16(keys) || !a16(values) || !a16(ks) || !a16(vs) || !a16(out) || !device_is_sm80(dev))
        return false;
    static std::atomic<bool> done[64];
    constexpr size_t bytes = sizeof(PromptSmem<true>);
    if (!opt_in_smem_once(dev, done, prompt_kernel<true, true>, bytes)) return false;
    prompt_kernel<true, true><<<dim3(rows, 2), THREADS, bytes, cs(stream)>>>(
        q, keys, values, 0, out, ids, steps, ks, vs);
    checked_launch("QSA v3 selective hot Q8 prompt");
    return true;
}

bool q4_qsa_hot_q8_tc(const float* q, const int8_t* keys, const uint16_t* ks, const int8_t* values,
                      const uint16_t* vs, int64_t pos, int rows, float* out, void* stream) {
    int dev = 0;
    if (rows <= 0 || pos < 0 || pos > INT32_MAX - rows - TILE ||
        !q || !keys || !values || !ks || !vs || !out || !a16(q) || !a16(keys) || !a16(values) ||
        !a16(ks) || !a16(vs) || !a16(out) || !device_is_sm80(dev)) return false;
    static std::atomic<bool> done[64];
    constexpr size_t bytes = sizeof(PromptSmem<true>);
    if (!opt_in_smem_once(dev, done, prompt_kernel<false, true>, bytes)) return false;
    prompt_kernel<false, true><<<dim3(rows, 2), THREADS, bytes, cs(stream)>>>(
        q, keys, values, int(pos), out, nullptr, nullptr, ks, vs);
    checked_launch("QSA v3 hot Q8 prompt");
    return true;
}

}  // namespace strata::poly

#include "qwen4_qsa_select.cuh"
