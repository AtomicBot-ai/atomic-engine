// Included by muse_glimmer.cu inside strata::poly::muse. Same int8 MMA
// layout as i8_mma.cuh, restricted to 512 prompt rows and dense IQ2_XXS.
// K and N are multiples of 256 and 128 respectively. No tail reads.
namespace {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void prefill_copy(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                 "r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
}

__device__ __forceinline__ void prefill_load(unsigned (&v)[4], const unsigned* src) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                 : "r"(unsigned(__cvta_generic_to_shared(src))));
}

__device__ __forceinline__ void prefill_mma(int (&c)[4], const unsigned (&a)[4], const unsigned* b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

// Two stages per CTA. 16 warps, each accumulating two 16x32 products with common B.
// The extra 4 words on the code rows separate the banks for ldmatrix.
struct alignas(16) XxsTile {
    uint32_t w[128][36], x[128][36];
    float ws[128][5], xd[128][4];
};

template<int K, int N>
__global__ void __launch_bounds__(512) xxs128(const unsigned short* __restrict__ W,
                                              const uint8_t* __restrict__ X,
                                              float* __restrict__ Y) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    extern __shared__ uint4 buf[];
    XxsTile* tiles = reinterpret_cast<XxsTile*>(buf);
    __shared__ uint2 grid[256], signs[128];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, tg = t & 3;
    const int channel = blockIdx.x * 128, tok = blockIdx.y * 128;
    const int wr = t >> 2, i = (warp & 3) * 32, jp = warp >> 2;
    const float* XD = reinterpret_cast<const float*>(X + 512 * K);
    // A block is a half scale and 8 groups of 32. Each stage reads
    // four groups per row. Only 16-bit alignment is guaranteed.
    const auto* row_w = W + (channel + wr) * (K / 256 * 33);
    unsigned indices, meta;
    float base;
    const auto fetch = [&](int s) {
        XxsTile& next = tiles[s & 1];
        const auto* block = row_w + (s / 2) * 33;
        const auto* code = block + 1 + 4*(4*(s & 1) + tg);
        indices = code[0] | (unsigned(code[1]) << 16);
        meta = code[2] | (unsigned(code[3]) << 16);
        base = __half2float(__ushort_as_half(block[0])) * 0.125f;
#pragma unroll
        for (int z=0; z<2; ++z) {
            const int j = t / 8 + 64*z;
            prefill_copy(&next.x[j][4*(t&7)], X+(tok+j)*K+128*s+16*(t&7));
        }
        if (t<128) prefill_copy(next.xd[t], XD+(tok+t)*(K/32)+4*s);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    const auto publish = [&](int s) {
        XxsTile& next = tiles[s & 1];
        uint32_t q[8];
#pragma unroll
        for (int l=0; l<4; ++l) {
            const uint2 e = grid[(indices >> (8*l)) & 255];
            const uint2 m = signs[(meta >> (7*l)) & 127];
            q[2*l] = signed_bytes(e.x, m.x);
            q[2*l+1] = signed_bytes(e.y, m.y);
        }
        uint4* row = reinterpret_cast<uint4*>(&next.w[wr][8*tg]);
        row[0] = make_uint4(q[0], q[1], q[2], q[3]);
        row[1] = make_uint4(q[4], q[5], q[6], q[7]);
        next.ws[wr][tg] = base * float((meta >> 27) | 1);
        asm volatile("cp.async.wait_all;" ::: "memory");
    };
    fetch(0);
    if (t < 256) {
        const uint64_t v = iq2xxs_grid[t];
        grid[t] = make_uint2(unsigned(v), unsigned(v >> 32));
    }
    if (t < 128) {
        const unsigned sb = t | ((__popc(t)&1)<<7);
        signs[t] = make_uint2(repeat_mask(sb), repeat_mask(sb >> 4));
    }
    __syncthreads();
    publish(0);
    __syncthreads();
    float acc[2][4][4] = {};
#pragma unroll 1
    for (int s=0; s<K/128; ++s) {
        if (s+1<K/128) fetch(s+1);
        const XxsTile& sh = tiles[s & 1];
#pragma unroll 1
        for (int kb=0; kb<4; kb+=2) {
            uint32_t A[2][2][4];
#pragma unroll
            for (int h=0; h<2; ++h)
#pragma unroll
                for (int a=0; a<2; ++a)
                    prefill_load(A[h][a], sh.w[i+16*a+(lane&15)] + (lane>>4)*4 + (kb+h)*8);
#pragma unroll
            for (int n=0; n<4; ++n) {
                const int j=8*(4*n+jp);
                uint32_t B[4];
                prefill_load(B, sh.x[j+(lane&7)] + (lane>>3)*4 + kb*8);
#pragma unroll
                for (int h=0; h<2; ++h) {
                    const float x0=sh.xd[j+2*tg][kb+h], x1=sh.xd[j+2*tg+1][kb+h];
#pragma unroll
                    for (int a=0; a<2; ++a) {
                        int c[4] = {};
                        prefill_mma(c, A[h][a], B+2*h);
#pragma unroll
                        for (int l=0; l<4; ++l) {
                            const float w=sh.ws[i+16*a+g+8*(l>>1)][kb+h];
                            acc[a][n][l] = fmaf(float(c[l]), w * ((l&1) ? x1 : x0), acc[a][n][l]);
                        }
                    }
                }
            }
        }
        if (s+1<K/128) {
            publish(s+1);
            __syncthreads();
        }
    }
#pragma unroll
    for (int n=0; n<4; ++n)
#pragma unroll
        for (int a=0; a<2; ++a)
#pragma unroll
            for (int l=0; l<4; ++l) {
                const int j=tok+8*(4*n+jp)+2*tg+(l&1);
                Y[j*N+channel+i+16*a+g+8*(l>>1)] = acc[a][n][l];
            }
#else
    (void) W; (void) X; (void) Y;
#endif
}

constexpr int xxs_bytes = 2 * sizeof(XxsTile);
} // namespace

bool prepare_xxs(size_t limit) {
    // cp.async and m16n8k32 require SM80. Reject fatbin entries built
    // below this guard, even when the current device itself is newer.
    constexpr int min_ptx = 80;
    return prefill_ready(xxs128<6656,19968>, 512, xxs_bytes, limit, min_ptx) &&
           prefill_ready(xxs128<19968,6656>, 512, xxs_bytes, limit, min_ptx);
}

void prefill_xxs(const void* w, const void* x, int width, float* y, void* stream) {
    const auto* weights = static_cast<const unsigned short*>(w);
    const auto* codes = static_cast<const uint8_t*>(x);
    const auto s = static_cast<cudaStream_t>(stream);
    if (width == 6656)
        xxs128<6656,19968><<<dim3(19968/128,4),512,xxs_bytes,s>>>(weights, codes, y);
    else
        xxs128<19968,6656><<<dim3(6656/128,4),512,xxs_bytes,s>>>(weights, codes, y);
    launched("Muse IQ2_XXS prefill");
}
