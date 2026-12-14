// PolyStrata aa9fda40898f, b218be3bb95b and 9c6d72f6ffa7, Apache-2.0.
// Adapted from Infernix / NInfer (Ian Ranson, Neroued and contributors) and Basalt.
// Included only by qwen4_qsa_verify.cu. Atomic stores four metadata fields per query.
#pragma once

namespace strata::poly {
namespace prompt_select {
// Four ReLU dot products per block. Keep Atomic's unscaled FP32 sum
// and never touch scores for incomplete or future blocks.
constexpr int IDX_DIM = 128;
constexpr int IDX_HEADS = 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t bf2_cvt(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ void mma_bf16_sel(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t tf32_hi(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mma_tf32_sel(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

constexpr int BF_QT = 32;
constexpr int BF_NB = 64;
constexpr int BF_KS = IDX_DIM + 8;
constexpr int BF_SMEM = 2 * BF_NB * BF_KS * (int) sizeof(uint16_t);

__global__ void __launch_bounds__(256, 2)
block_scores_bf16_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                         float* __restrict__ score, int score_stride, int max_blocks,
                         long long pos, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint16_t ksm[];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int q0 = (int) blockIdx.y * BF_QT;
    if (q0 >= rows) return;
    const int q_end = min(q0 + BF_QT, rows);
    const long long hi_nv = (pos + q_end) / 4;
    const int64_t hi = min((int64_t) max_blocks, (int64_t) hi_nv);
    const int64_t first = (int64_t) blockIdx.x * BF_NB;
    const int64_t stride = (int64_t) gridDim.x * BF_NB;

    uint32_t qa[IDX_DIM / 16][4];
    long long nbid[2];
    int qrow[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = warp * 16 + gid + half * 8;
        qrow[half] = q0 + (r >> 2);
        nbid[half] = qrow[half] < rows ? ((pos + qrow[half] + 1) / 4) : 0LL;
        const float* qp = idx_q + (size_t) (qrow[half] < rows ? qrow[half] : 0) * IDX_HEADS * IDX_DIM +
                          (size_t) (r & 3) * IDX_DIM;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k)
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                float2 v = make_float2(0.f, 0.f);
                if (qrow[half] < rows) v = *reinterpret_cast<const float2*>(qp + k * 16 + lid * 2 + col * 8);
                qa[k][half + 2 * col] = bf2_cvt(v.x, v.y);
            }
    }

    constexpr int PF = (BF_NB * IDX_DIM / 4) / 256;
    float4 pf[PF];
    auto load = [&](int64_t b0) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * 256 + t;
            const int row = e / (IDX_DIM / 4);
            const int c = (e % (IDX_DIM / 4)) * 4;
            pf[i] = (b0 + row < hi) ? __ldg(reinterpret_cast<const float4*>(idx_pool + (size_t) (b0 + row) * IDX_DIM + c))
                                    : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store = [&](int buf) {
        uint16_t* dst = ksm + buf * BF_NB * BF_KS;
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * 256 + t;
            const int row = e / (IDX_DIM / 4);
            const int c = (e % (IDX_DIM / 4)) * 4;
            *reinterpret_cast<uint2*>(dst + row * BF_KS + c) =
                make_uint2(bf2_cvt(pf[i].x, pf[i].y), bf2_cvt(pf[i].z, pf[i].w));
        }
    };

    if (first < hi) {
        load(first);
        store(0);
    }
    __syncthreads();

    int buf = 0;
    for (int64_t b0 = first; b0 < max_blocks; b0 += stride) {
        if (b0 >= hi) break;
        const bool more = (b0 + stride < hi);
        if (more) load(b0 + stride);
        const uint16_t* keys = ksm + buf * BF_NB * BF_KS;
        float acc[BF_NB / 8][4];
#pragma unroll
        for (int n = 0; n < BF_NB / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k) {
#pragma unroll
            for (int n = 0; n < BF_NB / 8; ++n) {
                const uint16_t* kr = keys + (n * 8 + gid) * BF_KS + k * 16 + lid * 2;
                mma_bf16_sel(acc[n], qa[k], *reinterpret_cast<const uint32_t*>(kr),
                             *reinterpret_cast<const uint32_t*>(kr + 8));
            }
        }
#pragma unroll
        for (int n = 0; n < BF_NB / 8; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = fmaxf(acc[n][j], 0.f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int half = j >> 1;
                const int64_t b = b0 + n * 8 + lid * 2 + (j & 1);
                if ((gid & 3) == 0 && qrow[half] < rows && b < nbid[half]) {
                    score[(size_t) qrow[half] * score_stride + b] = v;
                }
            }
        }
        if (more) store(1 - buf);
        __syncthreads();
        buf = 1 - buf;
    }
#endif
}

constexpr int TC_QT = 16;
constexpr int TC_NB = 32;
constexpr int TC_ITER = 4;
constexpr int TC_QS = IDX_HEADS * IDX_DIM + 4;
constexpr int TC_KS = IDX_DIM + 4;
constexpr int TC_SMEM = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);

__global__ void __launch_bounds__(128)
block_scores_tc_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                       float* __restrict__ score, int score_stride, int max_blocks,
                       long long pos, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) float sm[];
    float* sQ = sm;
    float* sK = sm + TC_QT * TC_QS;
    __shared__ long long s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int q0 = (int) blockIdx.y * TC_QT;
    if (q0 >= rows) return;

    for (int i = t; i < TC_QT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < rows) v = reinterpret_cast<const float4*>(idx_q + (size_t) (q0 + r) * IDX_HEADS * IDX_DIM)[c];
        *reinterpret_cast<float4*>(sQ + r * TC_QS + c * 4) = v;
    }
    if (t < TC_QT) s_nbid[t] = (q0 + t < rows) ? ((pos + q0 + t + 1) / 4) : 0LL;
    __syncthreads();

    long long hi_nbid = 0;
    for (int i = 0; i < TC_QT; ++i) {
        if (q0 + i >= rows) break;
        if (s_nbid[i] > hi_nbid) hi_nbid = s_nbid[i];
    }
    const int64_t hi = min((int64_t) max_blocks, (int64_t) hi_nbid);

    for (int it = 0; it < TC_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.x * TC_ITER + it) * TC_NB;
        if (b0 >= max_blocks) break;
        if (b0 >= hi) break;
        __syncthreads();
        for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
            const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < hi) v = reinterpret_cast<const float4*>(idx_pool + (size_t) (b0 + r) * IDX_DIM)[c];
            *reinterpret_cast<float4*>(sK + r * TC_KS + c * 4) = v;
        }
        __syncthreads();

        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
        const float* kr = sK + (warp * 8 + gid) * TC_KS;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
            const float kx0 = kr[k0 + tig], kx1 = kr[k0 + tig + 4];
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sQ + h * IDX_DIM + k0 + tig;
                const float x0 = qa[gid * TC_QS], x1 = qa[(gid + 8) * TC_QS];
                const float x2 = qa[gid * TC_QS + 4], x3 = qa[(gid + 8) * TC_QS + 4];
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0);
                ah[1] = tf32_hi(x1);
                ah[2] = tf32_hi(x2);
                ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                mma_tf32_sel(acc[h], al, bh);
                mma_tf32_sel(acc[h], ah, bl);
                mma_tf32_sel(acc[h], ah, bh);
            }
        }
        const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int qr = gid + half * 8;
            const int qi = q0 + qr;
            if (qi >= rows) continue;
            const long long nb = s_nbid[qr];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int64_t b = bc + j;
                if (b >= nb) continue;
                float s_val = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][half * 2 + j];
                    s_val += d > 0.0f ? d : 0.0f;
                }
                score[(size_t) qi * score_stride + b] = s_val;
            }
        }
    }
#endif
}

// Match the unsigned ranking of nonnegative scores in Atomic select_groups.
// A zero score still has a nonzero key. Earlier blocks win exact ties.
__device__ __forceinline__ uint64_t block_key(float score, int b) {
    return (uint64_t(__float_as_uint(score)) << 32) | ~uint32_t(b);
}

__device__ __forceinline__ int key_id(uint64_t k) { return int(~uint32_t(k)); }

constexpr int PT = 256;
constexpr int PART = 4096;
constexpr int PITEMS = PART / PT;   // 16
constexpr int KMAX = 512;
constexpr int FAN = 16;

// Warp-shuffle exclusive scan over 256 threads (8 warps); zero CUB dependency.
__device__ __forceinline__ int block_excl_scan_256(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    // Prevent nvcc 13.0 (sm_120) from CSE-hoisting (tid>>5)*4 as (tid>>3) from a lane==0 branch into lane==31.
    asm("" : "+r"(warp));
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = (lane < 8) ? s_warp[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        if (lane < 8) s_warp[lane] = z - w;
        if (lane == 7) s_warp[8] = z;
    }
    __syncthreads();
    total = s_warp[8];
    const int res = s_warp[warp] + x - v;
    __syncthreads();
    return res;
}

struct PartStorage {
    union {
        int histogram[4][256];
        unsigned differences[16];
        uint64_t ties[512];
    } temp;
    uint64_t prefix, anchor, mask;
    int shift, remaining, selected_count;
    int scan[16];   // separate from temp union (avoids CUDA 13 sm_120 CSE of (tid>>5)*4 across lane==0 and lane==31)
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int Items, class Store>
__device__ void select_topk_exact(uint64_t (&keys)[Items], int count, int K, PartStorage& s, Store store) {
    constexpr int Bits = 8, Bins = 256, Copies = 4;
    const int tid = threadIdx.x;
    if (count <= K) {
        int kept = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j) kept += (keys[j] != 0ull);
        int total;
        int rank = block_excl_scan_256(kept, s.scan, total);
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (keys[j]) store(rank++, keys[j]);
        return;
    }
    if (tid == 0) {
        uint64_t a = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (!a) a = keys[j];
        s.anchor = a;
    }
    __syncthreads();
    if (s.anchor == 0) {
        __syncthreads();
        uint64_t mine = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (!mine && keys[j]) mine = keys[j];
        if (mine) atomicMax(reinterpret_cast<unsigned long long*>(&s.anchor), (unsigned long long) mine);
        __syncthreads();
    }
    const uint64_t anchor = s.anchor;
    uint64_t difference = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j]) difference |= keys[j] ^ anchor;
    const unsigned low = __reduce_or_sync(0xffffffffu, (unsigned) difference);
    const unsigned high = __reduce_or_sync(0xffffffffu, (unsigned) (difference >> 32));
    __syncthreads();
    if ((tid & 31) == 0) {
        s.temp.differences[tid >> 5] = low;
        s.temp.differences[8 + (tid >> 5)] = high;
    }
    __syncthreads();
    if (tid < 32) {
        const unsigned lo = __reduce_or_sync(0xffffffffu, tid < 8 ? s.temp.differences[tid] : 0u);
        const unsigned hi = __reduce_or_sync(0xffffffffu, tid < 8 ? s.temp.differences[8 + tid] : 0u);
        if (tid == 0) {
            const int top_bit = hi ? (63 - __clz(hi)) : (lo ? (31 - __clz(lo)) : 0);
            s.shift = (top_bit / Bits) * Bits;
            s.mask = s.shift >= 64 - Bits ? 0ull : (~uint64_t(0) << (s.shift + Bits));
            s.prefix = anchor & s.mask;
            s.remaining = K;
            s.selected_count = -1;
        }
    }
    __syncthreads();
    for (int shift = s.shift; shift >= 0; shift -= Bits) {
        for (int i = tid; i < Copies * Bins; i += PT) s.temp.histogram[i >> 8][i & 255] = 0;
        __syncthreads();
        const uint64_t mask = s.mask, prefix = s.prefix;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const uint64_t key = keys[j];
            if (key && (key & mask) == prefix)
                atomicAdd(&s.temp.histogram[(tid >> 5) % Copies][(key >> shift) & (Bins - 1)], 1);
        }
        __syncthreads();
        int histogram = 0;
#pragma unroll
        for (int c = 0; c < Copies; ++c) histogram += s.temp.histogram[c][tid];
        __syncthreads();
        int total;
        const int below = block_excl_scan_256(histogram, s.scan, total);
        const int above = total - below - histogram;
        const int remaining = s.remaining;
        __syncthreads();
        if (above < remaining && above + histogram >= remaining) {
            s.prefix |= (uint64_t) tid << shift;
            s.mask |= (uint64_t) (Bins - 1) << shift;
            s.remaining = remaining - above;
            s.selected_count = histogram;
        }
        __syncthreads();
        if (s.selected_count == s.remaining) break;
    }
    const uint64_t threshold = s.prefix;
    int kept = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) kept += (keys[j] >= threshold && keys[j] != 0ull);
    int total;
    int rank = block_excl_scan_256(kept, s.scan, total);
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j] && keys[j] >= threshold) store(rank++, keys[j]);
}

template <int Items, class Store>
__device__ void select_topk_fast(uint64_t (&keys)[Items], int count, int K, PartStorage& s, Store store) {
    static_assert(Items <= 16);
    if (count <= K) {
        select_topk_exact(keys, count, K, s, store);
        return;
    }
    const int tid = threadIdx.x, lane = tid & 31;
    unsigned highest = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) highest = max(highest, (unsigned) (keys[j] >> 32));
    highest = __reduce_max_sync(0xffffffffu, highest);
    if (lane == 0) s.temp.differences[tid >> 5] = highest;
    __syncthreads();
    if (tid < 32) {
        highest = __reduce_max_sync(0xffffffffu, tid < 8 ? s.temp.differences[tid] : 0u);
        if (tid == 0) s.anchor = highest > (4u << 23) ? (uint64_t) (highest - (4u << 23)) : 0ull;
    }
    __syncthreads();
    const unsigned base = (unsigned) s.anchor;
    auto bin_for = [&](uint64_t key) -> unsigned {
        const unsigned sc = (unsigned) (key >> 32);
        return min(255u, (max(base, sc) - base) >> 17);
    };
    for (int i = tid; i < 4 * 256; i += PT) s.temp.histogram[i >> 8][i & 255] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j]) atomicAdd(&s.temp.histogram[(tid >> 5) & 3][bin_for(keys[j])], 1);
    __syncthreads();
    int n = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) n += s.temp.histogram[i][tid];
    __syncthreads();
    int total;
    const int below = block_excl_scan_256(n, s.scan, total);
    const int above = count - below - n;
    if (above < K && above + n >= K) {
        s.shift = tid;
        s.remaining = K - above;
        s.selected_count = n;
    }
    __syncthreads();
    const unsigned cutoff = (unsigned) s.shift;
    const int boundary = s.selected_count, keep = s.remaining;
    __syncthreads();
    if (boundary > 128 && keep != boundary) {
        select_topk_exact(keys, count, K, s, store);
        return;
    }
    unsigned in_m = 0, eq_m = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (!keys[j]) continue;
        const unsigned bin = bin_for(keys[j]);
        if (bin > cutoff || (keep == boundary && bin == cutoff)) in_m |= (1u << j);
        else if (bin == cutoff) eq_m |= (1u << j);
    }
    const int packed_rank = block_excl_scan_256((__popc(in_m) << 16) + __popc(eq_m), s.scan, total);
    uint64_t* ties = s.temp.ties;
    int i_pos = packed_rank >> 16;
    int t_pos = packed_rank & 65535;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (in_m & (1u << j)) store(i_pos++, keys[j]);
        if (eq_m & (1u << j)) ties[t_pos++] = keys[j];
    }
    if (keep == boundary) return;
    __syncthreads();
    if (tid < boundary) {
        const uint64_t key = ties[tid];
        int better = 0;
        for (int p = 0; p < boundary; ++p) better += (ties[p] > key);
        if (better < keep) store(K - keep + better, key);
    }
}

__device__ void emit_poly_cells(const uint64_t* sel, int nv, int top_blocks, int idx_block, int n_tail,
                                unsigned* bits, PartStorage& s, int32_t* out) {
    const int tid = threadIdx.x;
    const int words = (nv + 31) >> 5;
    for (int i = tid; i < words; i += PT) bits[i] = 0u;
    __syncthreads();
    for (int i = tid; i < top_blocks; i += PT) {
        const int b = key_id(sel[i]);
        atomicOr(&bits[b >> 5], 1u << (b & 31));
    }
    __syncthreads();
    const int per = (words + PT - 1) / PT;
    const int w0 = tid * per;
    const int w1 = min(words, w0 + per);
    int c = 0;
    for (int w = w0; w < w1; ++w) c += __popc(bits[w]);
    int total;
    int run = block_excl_scan_256(c, s.scan, total);
    for (int w = w0; w < w1; ++w) {
        unsigned m = bits[w];
        while (m) {
            const int bit = __ffs(m) - 1;
            m &= m - 1;
            const int b = (w << 5) + bit;
            const int base = run * idx_block;
            for (int k = 0; k < idx_block; ++k) out[base + k] = b * idx_block + k;
            ++run;
        }
    }
    const int head = top_blocks * idx_block;
    for (int k = tid; k < n_tail; k += PT) out[head + k] = nv * idx_block + k;
}
#endif

struct PartSelection {
    PartStorage s;
    uint64_t sel[KMAX];
};

__global__ void __launch_bounds__(PT)
q4_topk_part_kernel(const float* __restrict__ score, int score_stride,
                    int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                    int top_blocks, int idx_block, long long pos,
                    int parts, uint64_t* __restrict__ cand) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ PartSelection m;
    __shared__ unsigned bits[PART / 32];
    const int qi = (int) (blockIdx.x / (unsigned) parts);
    const int part = (int) (blockIdx.x % (unsigned) parts);
    const long long p = pos + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;
    const int tid = threadIdx.x;

    // Metadata belongs to the first partition even when the merge writes IDs.
    if (!part && !tid) {
        sel_count[qi * 4] = n_kv - 1;
        sel_count[qi * 4 + 1] = n_kv;
        sel_count[qi * 4 + 2] = nv;
        sel_count[qi * 4 + 3] = min(nv, top_blocks) * idx_block + n_tail;
    }
    if (nv <= top_blocks) {
        if (part == 0) {
            for (int j = tid; j < n_kv; j += PT) out[j] = j;
        }
        return;
    }
    const int first = part * PART;
    if (first >= nv) return;
    const int count = min(PART, nv - first);
    const float* sc = score + (size_t) qi * score_stride + first;
    uint64_t keys[PITEMS];
#pragma unroll
    for (int j = 0; j < PITEMS; ++j) {
        const int i = j * PT + tid;
        keys[j] = (i < count) ? block_key(__ldg(sc + i), first + i) : 0ull;
    }
    if (nv <= PART) {
        select_topk_fast(keys, count, top_blocks, m.s, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
        emit_poly_cells(m.sel, nv, top_blocks, idx_block, n_tail, bits, m.s, out);
    } else {
        uint64_t* dst = cand + ((size_t) qi * parts + part) * KMAX;
        select_topk_fast(keys, count, top_blocks, m.s, [&](int r, uint64_t k) { dst[r] = k; });
    }
#endif
}

template <int Items, bool Last>
__global__ void __launch_bounds__(PT)
q4_topk_part_merge_kernel(int32_t* __restrict__ sel_ids, int sel_cap,
                          int top_blocks, int idx_block, long long pos,
                          int parts, int stride, int groups, uint64_t* __restrict__ cand) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ PartSelection m;
    const int qi = (int) (blockIdx.x / (unsigned) groups);
    const int group = (int) (blockIdx.x % (unsigned) groups);
    const long long p = pos + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    if (nv <= top_blocks || nv <= PART) return;

    const int64_t span = (int64_t) stride * PART;
    const int qlists = (int) ((nv + span - 1) / span);
    const int lists = min(FAN, qlists - group * FAN);
    if (lists < (Last ? 1 : 2)) return;

    const int last_n = (group * FAN + lists == qlists)
                           ? (int) min((int64_t) top_blocks, (int64_t) nv - (int64_t) (qlists - 1) * span)
                           : top_blocks;
    const int count = (lists - 1) * top_blocks + last_n;
    uint64_t* src = cand + ((size_t) qi * parts + (size_t) group * FAN * stride) * KMAX;
    const int tid = threadIdx.x;
    uint64_t keys[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = j * PT + tid;
        const int p_i = i / top_blocks;
        const int r_i = i - p_i * top_blocks;
        keys[j] = (i < count) ? src[(size_t) p_i * stride * KMAX + r_i] : 0ull;
    }
    if constexpr (Last) {
        select_topk_exact(keys, count, top_blocks, m.s, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
        emit_poly_cells(m.sel, nv, top_blocks, idx_block, n_tail,
                        reinterpret_cast<unsigned*>(cand + (size_t) qi * parts * KMAX), m.s,
                        sel_ids + (size_t) qi * sel_cap);
    } else {
        select_topk_exact(keys, count, top_blocks, m.s, [&](int r, uint64_t k) { src[r] = k; });
    }
#endif
}

constexpr int kItemsFew = (7 * KMAX + PT - 1) / PT;
constexpr int kItemsFan = (FAN * KMAX + PT - 1) / PT;

} // namespace prompt_select

bool q4_qsa_prompt_score(const float* query, const float* index, float* scores, int pools,
                         int pos, int rows, void* stream) {
    using namespace prompt_select;
    static const int mode = [] {
        const char* v = std::getenv("STRATA_QSA_SELECT_V2_SCORE");
        return v && !std::strcmp(v, "1") ? 1 : v && !std::strcmp(v, "2") ? 2 : 0;
    }();
    int dev = 0;
    if (!mode || rows <= 16 || pos < 0 || !a16(query) || !a16(index) || !device_is_sm80(dev)) return false;
    const int blocks = int((int64_t(pos) + rows) / 4);
    if (blocks <= KMAX || blocks > pools) return false;
    const float* keys = index + 4 * IDX_DIM; // Skip Atomic's four partial summary rows.
    const auto st = cs(stream);
    if (mode == 2) {
        static std::atomic<bool> done[64]{};
        if (!opt_in_smem_once(dev, done, block_scores_tc_kernel, TC_SMEM)) return false;
        constexpr int per = TC_NB * TC_ITER;
        const dim3 grid((blocks + per - 1) / per, (rows + TC_QT - 1) / TC_QT);
        block_scores_tc_kernel<<<grid, 128, TC_SMEM, st>>>(query, keys, scores, pools, blocks, pos, rows);
    } else {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return false;
        const int tiles = (rows + BF_QT - 1) / BF_QT;
        const int stages = (blocks + BF_NB - 1) / BF_NB;
        const int stripes = std::max(1, std::min((4 * sms + tiles - 1) / tiles, stages / 8));
        block_scores_bf16_kernel<<<dim3(stripes, tiles), 256, BF_SMEM, st>>>(
            query, keys, scores, pools, blocks, pos, rows);
    }
    checked_launch("QSA prompt scoring");
    static const int logged = std::fprintf(stderr, "Qwen4 CUDA: QSA %s prompt scoring active\n",
                                            mode == 2 ? "3xTF32" : "BF16");
    (void) logged;
    return true;
}

bool q4_qsa_prompt_topk(const float* scores, int pools, int pos, int rows, int* ids, int* steps,
                        void* workspace, size_t bytes, void* stream) {
    using namespace prompt_select;
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_QSA_SELECT_V2_PROMPT");
        return v && !std::strcmp(v, "1");
    }();
    int dev = 0;
    if (!enabled || rows <= 16 || pos < 0 || !device_is_sm80(dev)) return false;
    const int blocks = int((int64_t(pos) + rows) / 4);
    if (blocks <= KMAX || blocks > pools) return false;
    const int parts = (blocks + PART - 1) / PART;
    const size_t row_bytes = size_t(parts) * KMAX * sizeof(uint64_t);
    if (parts > 1 && (!workspace || !a16(workspace) || bytes < row_bytes)) return false;

    // Borrow attention scratch on the same stream. Even one query fits the merge:
    // each 4096-block partition supplies 4096 bytes for a 512-byte output bitset.
    auto* cand = static_cast<uint64_t*>(workspace);
    const int batch = parts == 1 ? rows : int(std::min<size_t>(rows, bytes / row_bytes));
    const auto st = cs(stream);
    constexpr int cap = 2052;
    for (int first = 0; first < rows; first += batch) {
        const int n = std::min(batch, rows - first);
        int* out = ids + size_t(first) * cap;
        q4_topk_part_kernel<<<n * parts, PT, 0, st>>>(
            scores + size_t(first) * pools, pools, out, cap, steps + 4 * first,
            KMAX, 4, pos + first, parts, cand);
        if (parts == 1) continue;
        int stride = 1;
        for (; parts > stride * FAN; stride *= FAN) {
            const int groups = (parts + stride * FAN - 1) / (stride * FAN);
            q4_topk_part_merge_kernel<kItemsFan, false><<<n * groups, PT, 0, st>>>(
                nullptr, cap, KMAX, 4, pos + first, parts, stride, groups, cand);
        }
        if ((parts + stride - 1) / stride <= 7) {
            q4_topk_part_merge_kernel<kItemsFew, true><<<n, PT, 0, st>>>(
                out, cap, KMAX, 4, pos + first, parts, stride, 1, cand);
        } else {
            q4_topk_part_merge_kernel<kItemsFan, true><<<n, PT, 0, st>>>(
                out, cap, KMAX, 4, pos + first, parts, stride, 1, cand);
        }
    }
    checked_launch("QSA partitioned prompt selection");
    static const int logged = std::fprintf(stderr, "Qwen4 CUDA: QSA partitioned prompt top-k active\n");
    (void) logged;
    return true;
}
} // namespace strata::poly
