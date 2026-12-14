// PolyStrata aa9fda40898f. Adapted from Infernix / NInfer (Ian Ranson,
// Neroued and contributors) and Basalt under the Apache-2.0 license.
// Included inside qsa_topk. Eight CTAs share histograms for one query.
// As in select_live, scores are the nonnegative sums from the QSA indexer.
#pragma once
#if CUDART_VERSION >= 12000
constexpr int CL_N = 8;
constexpr int CL_T = 1024;
constexpr int CL_MAXQ = 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define POLY_SEL_CLUSTER 1
#else
#define POLY_SEL_CLUSTER 0
#endif

#if POLY_SEL_CLUSTER
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ unsigned cl_rank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
__device__ __forceinline__ uint32_t cl_smem_u32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cl_mbar_init(uint32_t a, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void cl_mbar_expect(uint32_t a, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cl_mbar_wait(uint32_t a) {
    asm volatile("{\n .reg .pred P1;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n @P1 bra DONE;\n bra LAB_WAIT;\n DONE:\n}\n"
                 ::"r"(a)
                 : "memory");
}
__device__ __forceinline__ uint32_t cl_map32(uint32_t a, unsigned rank) {
    uint32_t o;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(o) : "r"(a), "r"(rank));
    return o;
}
__device__ __forceinline__ void cl_st_async4(uint32_t dst, int4 v, uint32_t dst_bar) {
    asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
                 ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(dst_bar)
                 : "memory");
}
__device__ __forceinline__ void cl_st_async1(uint32_t dst, int v, uint32_t dst_bar) {
    asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                 ::"r"(dst), "r"(v), "r"(dst_bar)
                 : "memory");
}
__device__ __forceinline__ void cl_st_async2(uint32_t dst, unsigned long long v, uint32_t dst_bar) {
    asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
                 ::"r"(dst), "r"((uint32_t) v), "r"((uint32_t) (v >> 32)), "r"(dst_bar)
                 : "memory");
}
__device__ __forceinline__ unsigned long long cl_excl_scan64(unsigned long long v, unsigned long long* s_warp,
                                                             unsigned long long& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned long long x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const unsigned long long w = s_warp[lane];
        unsigned long long z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned long long y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;
        if (lane == 31) s_warp[32] = z;
    }
    __syncthreads();
    total = s_warp[32];
    const unsigned long long r = s_warp[warp] + x - v;
    __syncthreads();
    return r;
}
#endif

__global__ void __launch_bounds__(CL_T)
block_topk_cluster_kernel(const float* score, int score_stride,
                          int* sel_ids, int* steps, const long long* at) {
#if POLY_SEL_CLUSTER
    constexpr int top_blocks = 512, idx_block = 4, sel_cap = 2052;
    struct alignas(16) ClSmem {
        int4 hin[4][CL_N][4];
        unsigned long long mbar[13];
        unsigned long long cnt[CL_N];
        unsigned long long s_warp[33];
        unsigned long long sdig[4];
        int hloc[2][256];
        int stot[4][CL_N];
        uint32_t s_prefix;
        int s_above;
    };
    __shared__ ClSmem sm;

    const unsigned rank = cl_rank();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (t == 0) {
        for (int i = 0; i < 13; ++i) cl_mbar_init(cl_smem_u32(&sm.mbar[i]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        for (int i = 0; i < 4; ++i) {
            cl_mbar_expect(cl_smem_u32(&sm.mbar[3 * i]), CL_N * 64);
            cl_mbar_expect(cl_smem_u32(&sm.mbar[3 * i + 1]), CL_N * 4);
            cl_mbar_expect(cl_smem_u32(&sm.mbar[3 * i + 2]), 8);
        }
        cl_mbar_expect(cl_smem_u32(&sm.mbar[12]), CL_N * 8);
    }
    cl_arrive();

    const int qi = blockIdx.y;
    const long long p = *at + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;

    // Atomic consumes four values per query, including the incomplete tail.
    if (rank == 0 && t == 0) {
        steps[4 * qi] = n_kv - 1;
        steps[4 * qi + 1] = n_kv;
        steps[4 * qi + 2] = nv;
        steps[4 * qi + 3] = min(nv, top_blocks) * idx_block + n_tail;
    }
    if (nv <= top_blocks) {
        for (int j = (int) rank * CL_T + t; j < n_kv; j += CL_N * CL_T) out[j] = j;
        cl_wait();
        return;
    }

    const int per = (nv + CL_N - 1) / CL_N;
    const int lo = min((int) rank * per, nv);
    const int hi = min(lo + per, nv);
    const int n = hi - lo;
    const float* sc = score + (size_t) qi * score_stride;

    if (t < 512) sm.hloc[t / 256][t % 256] = 0;
    __syncthreads();

    uint32_t prefix = 0;
    int above = 0;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const uint32_t hmask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
        int* hl = sm.hloc[pass & 1];
        float nx = (t < n) ? sc[lo + t] : 0.0f;
        for (int i0 = 0; i0 < n; i0 += CL_T) {
            const int i = i0 + t;
            const float cur = nx;
            if (i + CL_T < n) nx = sc[lo + i + CL_T];
            int bin = -1;
            if (i < n) {
                const uint32_t k = __float_as_uint(cur);
                if ((k & hmask) == prefix) bin = (int) ((k >> shift) & 255u);
            }
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hl[bin], __popc(same));
        }
        __syncthreads();
        if (pass == 0) cl_wait();
        for (int i = t; i < 256; i += CL_T) sm.hloc[(pass + 1) & 1][i] = 0;

        if (warp == 0) {
            {
                const int dst = lane >> 2, c = lane & 3;
                const int* h = hl + dst * 32 + c * 8;
                int4 v;
                v.x = (int) ((uint32_t) h[0] | ((uint32_t) h[1] << 16));
                v.y = (int) ((uint32_t) h[2] | ((uint32_t) h[3] << 16));
                v.z = (int) ((uint32_t) h[4] | ((uint32_t) h[5] << 16));
                v.w = (int) ((uint32_t) h[6] | ((uint32_t) h[7] << 16));
                cl_st_async4(cl_map32(cl_smem_u32(&sm.hin[pass][rank][c]), (unsigned) dst),
                             v, cl_map32(cl_smem_u32(&sm.mbar[3 * pass]), (unsigned) dst));
            }
            cl_mbar_wait(cl_smem_u32(&sm.mbar[3 * pass]));

            int tj = 0;
#pragma unroll
            for (int r = 0; r < CL_N; ++r) {
                const uint32_t* hu = reinterpret_cast<const uint32_t*>(&sm.hin[pass][r][0]);
                tj += (int) ((hu[lane >> 1] >> ((lane & 1) * 16)) & 0xffffu);
            }
            int stotal = tj;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) stotal += __shfl_xor_sync(0xffffffffu, stotal, o);
            if (lane < CL_N) {
                cl_st_async1(cl_map32(cl_smem_u32(&sm.stot[pass][rank]), (unsigned) lane), stotal,
                             cl_map32(cl_smem_u32(&sm.mbar[3 * pass + 1]), (unsigned) lane));
            }
            cl_mbar_wait(cl_smem_u32(&sm.mbar[3 * pass + 1]));

            const int need = top_blocks - above;
            const int sv = (lane < CL_N) ? sm.stot[pass][CL_N - 1 - lane] : 0;
            int incl = sv;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += y;
            }
            const int excl = incl - sv;
            const unsigned hit = __ballot_sync(0xffffffffu, lane < CL_N && excl < need && incl >= need);
            const int who = hit ? __ffs(hit) - 1 : CL_N - 1;
            const int owner = CL_N - 1 - who;
            const int excl_s = __shfl_sync(0xffffffffu, excl, who);
            if ((int) rank == owner) {
                const int needc = need - excl_s;
                int x = tj;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_down_sync(0xffffffffu, x, o);
                    if (lane + o < 32) x += y;
                }
                const int ex = x - tj;
                const unsigned h2 = __ballot_sync(0xffffffffu, ex < needc && x >= needc);
                const int w2 = h2 ? __ffs(h2) - 1 : 0;
                const int dig = 32 * owner + w2;
                const int add = excl_s + __shfl_sync(0xffffffffu, ex, w2);
                if (lane < CL_N) {
                    cl_st_async2(cl_map32(cl_smem_u32(&sm.sdig[pass]), (unsigned) lane),
                                 (unsigned long long) (uint32_t) dig | ((unsigned long long) (uint32_t) add << 32),
                                 cl_map32(cl_smem_u32(&sm.mbar[3 * pass + 2]), (unsigned) lane));
                }
            }
            cl_mbar_wait(cl_smem_u32(&sm.mbar[3 * pass + 2]));
            if (lane == 0) {
                const unsigned long long dv = sm.sdig[pass];
                sm.s_prefix = prefix | ((uint32_t) (dv & 0xffffffffu) << shift);
                sm.s_above = above + (int) (dv >> 32);
            }
        }
        __syncthreads();
        prefix = sm.s_prefix;
        above = sm.s_above;
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    const int seg = (n + CL_T - 1) / CL_T;
    const int s0 = min(t * seg, n);
    const int s1 = min(s0 + seg, n);
    uint32_t gt = 0, eq = 0;
    unsigned long long m_gt = 0, m_eq = 0;
    for (int i = s0; i < s1; ++i) {
        const uint32_t k = __float_as_uint(sc[lo + i]);
        if (k > thr) {
            ++gt;
            m_gt |= 1ull << (i - s0);
        } else if (k == thr) {
            ++eq;
            m_eq |= 1ull << (i - s0);
        }
    }
    unsigned long long cta;
    const unsigned long long before =
        cl_excl_scan64((unsigned long long) gt | ((unsigned long long) eq << 32), sm.s_warp, cta);
    if (t < CL_N) {
        cl_st_async2(cl_map32(cl_smem_u32(&sm.cnt[rank]), (unsigned) t), cta,
                     cl_map32(cl_smem_u32(&sm.mbar[12]), (unsigned) t));
    }
    if (t == 0) cl_mbar_wait(cl_smem_u32(&sm.mbar[12]));
    __syncthreads();

    int gt_off = 0, eq_off = 0;
    for (unsigned r = 0; r < rank; ++r) {
        gt_off += (int) (sm.cnt[r] & 0xffffffffu);
        eq_off += (int) (sm.cnt[r] >> 32);
    }
    const int eq_before = eq_off + (int) (before >> 32);
    int wblk = gt_off + (int) (before & 0xffffffffu) + (eq_before < eq_budget ? eq_before : eq_budget);
    int eq_left = eq_budget - eq_before;
    if (eq_left < 0) eq_left = 0;

    for (unsigned long long m = m_gt | m_eq; m != 0; m &= m - 1) {
        const int j = __ffsll((long long) m) - 1;
        const int b = lo + s0 + j;
        bool take = false;
        if ((m_gt >> j) & 1ull) take = true;
        else if (eq_left > 0) {
            take = true;
            --eq_left;
        }
        if (take) {
            const int base = wblk * idx_block;
            for (int c = 0; c < idx_block; ++c) out[base + c] = b * idx_block + c;
            ++wblk;
        }
    }
    if (rank == 0) {
        const int head = top_blocks * idx_block;
        for (int c = t; c < n_tail; c += CL_T) out[head + c] = nv * idx_block + c;
    }
    cl_arrive();
    cl_wait();
#else
    (void) score;
    (void) score_stride;
    (void) sel_ids;
    (void) steps;
    (void) at;
    __trap();
#endif
}

#undef POLY_SEL_CLUSTER

// A cluster is optional even on SM90+. Probe the actual kernel image and
// occupancy, so a lower-architecture build can use the regular selector.
static bool launch_cluster_topk(const float* score, int stride, const long long* live,
                                int rows, int* ids, int* steps, cudaStream_t st) {
    // Each CTA packs histogram counts into 16 bits and has 64 bits per thread.
    if (rows < 1 || rows > CL_MAXQ || stride <= 0 || stride > CL_N * 65535) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int> ok[64]{};
    int okv = ok[dev].load(std::memory_order_acquire);
    if (okv == 0) {
        cudaFuncAttributes fa{};
        bool good = cudaFuncGetAttributes(&fa, block_topk_cluster_kernel) == cudaSuccess &&
                    fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
        if (good) {
            cudaLaunchConfig_t probe{};
            cudaLaunchAttribute pattr[1]{};
            pattr[0].id = cudaLaunchAttributeClusterDimension;
            pattr[0].val.clusterDim.x = CL_N;
            pattr[0].val.clusterDim.y = 1;
            pattr[0].val.clusterDim.z = 1;
            probe.gridDim = dim3(CL_N, 1, 1);
            probe.blockDim = dim3(CL_T, 1, 1);
            probe.attrs = pattr;
            probe.numAttrs = 1;
            int max_clusters = 0;
            good = cudaOccupancyMaxActiveClusters(&max_clusters, block_topk_cluster_kernel, &probe) == cudaSuccess &&
                   max_clusters > 0;
        }
        cudaGetLastError();
        okv = good ? 1 : 2;
        ok[dev].store(okv, std::memory_order_release);
    }
    if (okv != 1) return false;

    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute lattr[1]{};
    lattr[0].id = cudaLaunchAttributeClusterDimension;
    lattr[0].val.clusterDim.x = CL_N;
    lattr[0].val.clusterDim.y = 1;
    lattr[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(CL_N, (unsigned) rows, 1);
    cfg.blockDim = dim3(CL_T, 1, 1);
    cfg.stream = st;
    cfg.attrs = lattr;
    cfg.numAttrs = 1;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, block_topk_cluster_kernel, score, stride, ids, steps, live);
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    return true;
}
#endif
