// CUDA operations specific to the Muse GGUF layout. The projections, KV cache,
// attention and DFlash2 block use the existing strata-poly CUDA kernels.
#include "strata/poly/kernels.hpp"
#include "muse_cpu.hpp"
#include "muse_tree.hpp"
#if defined(__linux__)
#include "muse_prefill.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <cstdio>
#include <cstdlib>

namespace strata::poly {
namespace {

void launched(const char* name) {
    if (auto err = cudaGetLastError(); err != cudaSuccess)
        throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(err));
}

__device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

// One warp per head. Local layers rotate adjacent pairs. Global layers only normalize.
__global__ void head_kernel(const float* x, const float* w, float* y, int dim, int heads,
                            int rot, float theta, int64_t pos, float eps, unsigned depths=0, const MuseGraphStep* step=nullptr) {
    const int lane = threadIdx.x;
    const size_t off = size_t(blockIdx.x) * dim;
    float ss = 0;
    for (int i = lane; i < dim; i += 32) {
        const float v = x[off+i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(warp_sum(ss) / dim + eps);
    const unsigned row = blockIdx.x / heads;
    const float p = step ? float(step->offsets[2*row+1])
                         : float(pos + (depths ? ((depths >> (row*4)) & 15u) : row));
    for (int i = 2 * lane; i < dim; i += 64) {
        const float a = x[off+i] * inv * w[i], b = x[off+i+1] * inv * w[i+1];
        if (i < rot) {
            float s, c;
            sincosf(p * powf(theta, float(i / 2)), &s, &c);
            y[off+i] = a * c - b * s;
            y[off+i+1] = a * s + b * c;
        } else {
            y[off+i] = a;
            y[off+i+1] = b;
        }
    }
}

// A selector row contains eight consecutive Q4_0 blocks, each with an FP16 scale.
__device__ float code(const unsigned char* table, int id, int block, int lane) {
    const unsigned char* q = table + (size_t(id) * 8 + block) * 18;
    const float scale = __half2float(__ushort_as_half(unsigned(q[0]) | (unsigned(q[1]) << 8)));
    const int value = (q[2 + (lane & 15)] >> (lane >= 16 ? 4 : 0)) & 15;
    return scale * float(value - 8);
}

__global__ void select_kernel(const int32_t* ids, const float* values, const float* gate,
                              const unsigned char* prev, const unsigned char* next, int anchor,
                              int steps, int vocab, Likeliest* picks) {
    __shared__ float scores[16];
    __shared__ int last;
    const int lane = threadIdx.x % 32, candidate = threadIdx.x / 32;
    if (!threadIdx.x) last = anchor;
    __syncthreads();
    for (int i = 0; i < steps; ++i) {
        const int row = 16 * i, id = ids[row + candidate];
        const bool valid = id >= 0 && id < vocab;
        float sum = 0;
        if (valid) {
            for (int j = 0; j < 8; ++j) {
                const float u = code(prev, last, j, lane) * gate[256*i + 32*j + lane];
                sum = fmaf(u, code(next, id, j, lane), sum);
            }
        }
        sum = warp_sum(sum);
        if (!lane) scores[candidate] = valid ? values[row + candidate] + sum : -CUDART_INF_F;
        __syncthreads();
        if (!threadIdx.x) {
            int best = 0;
            for (int j = 1; j < 16; ++j)
                if (scores[j] > scores[best] || (scores[j] == scores[best] && ids[row+j] < ids[row+best])) best = j;
            float denom = 0;
            if (isfinite(scores[best])) {
                last = ids[row+best];
                for (int j = 0; j < 16; ++j) denom += expf(scores[j] - scores[best]);
            }
            picks[i] = {last, denom > 0 ? 1.f / denom : 0.f};
        }
        __syncthreads();
    }
}
}  // namespace

void muse_head_norm(const float* x, const float* w, float* y, int dim, int heads, int rot, float theta,
                    int64_t pos, int rows, float eps, void* stream) {
    head_kernel<<<rows * heads, 32, 0, static_cast<cudaStream_t>(stream)>>>(x, w, y, dim, heads, rot, theta, pos, eps);
    launched("Muse head norm");
}

void muse_select_q4(const int32_t* ids, const float* values, const float* gate, const void* prev, const void* next,
                    int anchor, int steps, int vocab, Likeliest* picks, void* stream) {
    select_kernel<<<1, 512, 0, static_cast<cudaStream_t>(stream)>>>(
        ids, values, gate, static_cast<const unsigned char*>(prev), static_cast<const unsigned char*>(next),
        anchor, steps, vocab, picks);
    launched("Muse Q4 selector");
}
}  // namespace strata::poly


namespace strata::poly {
namespace {
// One warp reconstructs eight rows, four threads per row. Each row has
// two metadata words followed by 8 groups of 4 words of nonlinear codes.
__global__ void unpack_kernel(const muse::Tile* packed, uint32_t* out, int blocks, int tiles, bool octets) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= tiles) return;
    const int lane = (threadIdx.x % 32) / 4, j = threadIdx.x % 4;
    const auto& tile = packed[i];
    auto* dst = out + (size_t(i / blocks * 8 + lane) * blocks + i % blocks) * 34;
    uint32_t hi = 0, lo = 0;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        if (octets) {
            // Convert adjacent four-code pairs back to the GGUF 16-apart order.
            const auto lo = reinterpret_cast<const uint32_t*>(tile.codes[g][j/2])[lane];
            const auto hi = reinterpret_cast<const uint32_t*>(tile.codes[g][j/2+2])[lane];
            const int shift=4*(j%2);
            dst[2+g*4+j]=((lo>>shift)&0x0f0f0f0fu)|(((hi>>shift)&0x0f0f0f0fu)<<4);
        } else dst[2 + g * 4 + j] = reinterpret_cast<const uint32_t*>(tile.codes[g][j])[lane];
        if (!j) {
            const uint32_t s = tile.scale[g][lane] + 32;
            hi |= (s >> 4) << (16 + 2*g);
            lo |= (s & 15) << (4*g);
        }
    }
    if (!j) {
        dst[0] = hi | __half_as_ushort(__float2half(tile.base[lane]));
        dst[1] = lo;
    }
}
} // namespace

void muse_unpack_mode(const void* packed, void* dst, int in, int out, void* stream, bool octets) {
    const int blocks = in / 256, tiles = blocks * (out / 8);
    unpack_kernel<<<(tiles+3)/4,128,0,static_cast<cudaStream_t>(stream)>>>(
        static_cast<const muse::Tile*>(packed), static_cast<uint32_t*>(dst), blocks, tiles, octets);
    launched("Muse prompt unpack");
}
void muse_unpack(const void* packed, void* dst, int in, int out, void* stream) {
    muse_unpack_mode(packed,dst,in,out,stream,false);
}
} // namespace strata::poly

#include "muse_pi.cuh"

namespace strata::poly {
namespace {
__global__ void merge_rows(const float* a,const float* b,const uint32_t* ids,
                           float* g,float* u,int rows) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=rows*8) return;
    int r=j%rows;
    int dst=(j/rows)*19968+8*ids[r/8]+r%8;
    g[dst]=a[j];
    u[dst]=b[j];
}

__device__ __forceinline__ int decode4(unsigned x) {
    // IQ4_NL signed codebook, packed in little endian order.
    const unsigned a=0xbfad9881u, b=0xf6eaddcfu, c=0x26190d01u, d=0x71594535u;
    unsigned sel=(x&15u)|((x>>4)&240u)|((x>>8)&3840u)|((x>>12)&61440u);
    return __byte_perm(__byte_perm(a,b,sel),__byte_perm(c,d,sel),0x3210u|((sel&0x8888u)>>1));
}
__global__ void partial_down(const muse::HotDown* w,const uint32_t* ids,const uint8_t* q,
                             float* y,int octets) {
    const int r=blockIdx.x*4+threadIdx.y, lane=threadIdx.x;
    float acc[8]={};
    for(int i=lane;i<octets;i+=32) {
        const auto v=w[r*octets+i];
        const int lo=decode4(v.q), hi=decode4(v.q>>4);
        const int o=ids[i];
#pragma unroll
        for(int t=0;t<8;t++) {
            auto* p=q+(t*624+o/4)*36;
            auto* words=reinterpret_cast<const int*>(p+4+(o%4)*8);
            int sum=__dp4a(hi,words[1],__dp4a(lo,words[0],0));
            acc[t]=fmaf(float(sum),v.scale*__half2float(*reinterpret_cast<const half*>(p)),acc[t]);
        }
    }
#pragma unroll
    for(int t=0;t<8;t++){
        float v=warp_sum(acc[t]);
        if (!lane)y[t*6656+r]=v;
    }
}
}
void muse_merge_rows(const float* a,const float* b,const uint32_t* ids,float* g,float* u,int rows,void* stream) {
    merge_rows<<<(rows*8+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>(a,b,ids,g,u,rows);
    launched("Muse merge hot rows");
}
void muse_hot_down(const void* w,const uint32_t* ids,const void* q,float* y,int octets,void* stream) {
    partial_down<<<6656/4,dim3(32,4),0,static_cast<cudaStream_t>(stream)>>>(
        static_cast<const muse::HotDown*>(w),ids,static_cast<const uint8_t*>(q),y,octets);
    launched("Muse hot down");
}
}

#include "muse_mmvq.hpp"
#include "strata/kernels/dp4a.hpp"
#include <cstdint>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

namespace strata::kernels {
void muse_k_mmvq(int type, const void* w, const void* w2, const void* x, float* y, float* y2,
                 int width, int channels, int n, void* stream);
}

namespace strata::poly::muse {
namespace {
// One lane consumes one group of 32. Put the two 16-byte halves and
// the scale in separate planes, contiguous across all lanes of a warp.
__global__ void iq_inputs(const int* __restrict__ q, int4* __restrict__ codes, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    q += i * 9;
    codes[i] = make_int4(q[1], q[2], q[3], q[4]);
    codes[count + i] = make_int4(q[5], q[6], q[7], q[8]);
    reinterpret_cast<float*>(codes + 2 * count)[i] = __half2float(__ushort_as_half(q[0] & 65535));
}

__device__ __forceinline__ int signed_bytes(unsigned grid, unsigned signs) {
    // Every magnitude is nonzero, so adding one to each complemented
    // byte cannot carry into its neighbour.
    return int((grid ^ signs) + (signs & 0x01010101u));
}

// IQ2_S and IQ3_S supply eight signs. The other formats store seven
// and reconstruct the eighth from parity via ksigns64.
// Strata NCX P17 (0cf920432): use aligned halfwords and reconstruct
// parity in registers. Each nibble selects four 0x00/0xff bytes for DP4A.
__device__ __forceinline__ unsigned iq2_sign_mask(unsigned nibble) {
    // Space four bits seven places apart so each reaches a byte sign bit.
    const unsigned spread = (nibble & 15u) * 0x10204080u;
    return ((spread >> 7) & 0x01010101u) * 255u;
}

template<int Type, bool PackedSigns>
__device__ __forceinline__ int unpack_group(const unsigned short* block, int g, int (&a)[8]) {
    const auto* b = reinterpret_cast<const unsigned char*>(block);
    const auto* q = b + 2 + 8*g;
    unsigned indices = 0;
    if constexpr (PackedSigns) {
        static_assert(Type == 16);
        const auto* src = block + 1 + 4*g;
        indices = unsigned(src[0]) | (unsigned(src[1]) << 16);
    }
    unsigned meta = 0;
    if constexpr (Type == 16 || Type == 18) {
        const auto* p = block + (Type == 16 ? 3 + 4*g : 33 + 2*g);
        meta = p[0] | (unsigned(p[1]) << 16);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned sign;
        uint64_t v;
        if constexpr (Type == 16) {
            if constexpr (PackedSigns) v = iq2xxs_grid[(indices >> (8*j)) & 255u];
            else v = iq2xxs_grid[q[j]];
            sign = meta >> (7*j);
        } else if constexpr (Type == 17) {
            const unsigned u = block[1 + 4*g + j];
            v = iq2xs_grid[u & 511];
            sign = u >> 9;
        } else if constexpr (Type == 22) {
            v = iq2s_grid[b[2+4*g+j] | (((b[66+g] >> (2*j)) & 3) << 8)];
            sign = b[34+4*g+j];
        } else if constexpr (Type == 18) {
            v = iq3xxs_grid[q[2*j]] | (uint64_t(iq3xxs_grid[q[2*j+1]]) << 32);
            sign = meta >> (7*j);
        } else {
            const unsigned h = b[66+g] >> (2*j);
            v = iq3s_grid[q[2*j] | ((h & 1) << 8)] |
                (uint64_t(iq3s_grid[q[2*j+1] | ((h & 2) << 7)]) << 32);
            sign = b[74+4*g+j];
        }
        if constexpr (PackedSigns) {
            const unsigned bits = sign & 127u;
            const unsigned full = bits | ((__popc(bits) & 1u) << 7);
            a[2*j] = signed_bytes(unsigned(v), iq2_sign_mask(full));
            a[2*j+1] = signed_bytes(unsigned(v >> 32), iq2_sign_mask(full >> 4));
        } else {
            uint64_t m = ksigns64[sign & 127];
            if constexpr (Type == 21 || Type == 22)
                m = (m & 0x00ffffffffffffffull) | ((sign & 128) ? 0xff00000000000000ull : 0);
            a[2*j] = signed_bytes(unsigned(v), unsigned(m));
            a[2*j+1] = signed_bytes(unsigned(v >> 32), unsigned(m >> 32));
        }
    }
    if constexpr (Type == 16) return (meta >> 27) | 1;
    if constexpr (Type == 18) return meta >> 28;
    if constexpr (Type == 21) return 1 + 2*((b[106+g/2] >> (4*(g&1))) & 15);
    return b[(Type == 17 ? 66 : 74) + g];
}

template<int Type, int N, bool PackedSigns=false, int Parts=1>
__global__ void __launch_bounds__(128) iq_rows(const unsigned short* gate, const unsigned short* up,
                                               const int4* __restrict__ codes, float* y, float* y2,
                                               int groups, int channels) {
    const int lane = threadIdx.x;
    static_assert(Parts == 1 || Parts == 2 || Parts == 4);
    constexpr int rows = 4 / Parts;
    const int row = blockIdx.x * rows + threadIdx.y / Parts;
    const int part = threadIdx.y % Parts;
    // In split mode every warp must reach the block barrier, even on a tail.
    if constexpr (Parts == 1) {
        if (row >= channels) return;
    }
    constexpr int stride = Type == 16 ? 33 : Type == 17 ? 37 : Type == 18 ? 49 : Type == 21 ? 55 : 41;
    const unsigned short* w = (blockIdx.y ? up : gate) + size_t(row) * (groups / 8) * stride;
    float* out = blockIdx.y ? y2 : y;
    const int count = N * groups;
    const float* scales = reinterpret_cast<const float*>(codes + 2*count);
    float acc[N] = {};
    // Parts=1 retains native_mmvq ordering. Otherwise interleave whole
    // warp-sized chunks. The last chunk may contain fewer than 32 groups.
    for (int i = lane + 32*part; i < groups && row < channels; i += 32*Parts) {
        const auto* block = w + (i / 8) * stride;
        const float base = __half2float(__ushort_as_half(*block));
        int a[8];
        const int scale = unpack_group<Type,PackedSigns>(block, i & 7, a);
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const int pos = c * groups + i;
            const int4 l = codes[pos], h = codes[count + pos];
            int lo = STRATA_DP4A(a[0], l.x, 0), hi = STRATA_DP4A(a[4], h.x, 0);
            lo = STRATA_DP4A(a[1], l.y, lo); hi = STRATA_DP4A(a[5], h.y, hi);
            lo = STRATA_DP4A(a[2], l.z, lo); hi = STRATA_DP4A(a[6], h.z, hi);
            lo = STRATA_DP4A(a[3], l.w, lo); hi = STRATA_DP4A(a[7], h.w, hi);
            // Preserve the signed integer truncations of iq_mmvq.
            int dot;
            if constexpr (Type == 16) dot = (lo+hi)*scale/8;
            else if constexpr (Type == 18) dot = ((lo+hi)*scale + (lo+hi)/2)/2;
            else if constexpr (Type == 21) dot = (lo+hi)*scale;
            else dot = (lo*(scale&15) + hi*(scale>>4) + (lo+hi)/2)/4;
            acc[c] += (base * scales[pos]) * dot;
        }
    }
    if constexpr (Parts > 1) {
        // Reduce each warp first, with one writer per (warp, token). A single
        // barrier is sufficient. The first warp writes all four/eight columns.
        __shared__ float partial[4][N];
#pragma unroll
        for (int c=0; c<N; ++c) {
            const float sum = warp_sum(acc[c]);
            if (lane == 0) partial[threadIdx.y][c] = sum;
        }
        __syncthreads();
        if (part == 0 && lane < N && row < channels) {
            float sum = partial[threadIdx.y][lane] + partial[threadIdx.y+1][lane];
            if constexpr (Parts == 4) sum += partial[2][lane] + partial[3][lane];
            out[lane*channels+row] = sum;
        }
        return;
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        const float sum = warp_sum(acc[c]);
        if (lane == 0) out[c * channels + row] = sum;
    }
}
// Restricted to the existing IQ2_XXS P17 window. Keep CPU overlap
// prefixes on their original reduction order.
template<int Parts>
void launch_xxs(const void* gate, const void* up, const int4* codes, float* y, float* y2,
                int groups, int channels, cudaStream_t s) {
    constexpr int rows = 4 / Parts;
    const dim3 grid((channels+rows-1)/rows, up ? 2 : 1), block(32,4);
    iq_rows<16,8,true,Parts><<<grid,block,0,s>>>(static_cast<const unsigned short*>(gate),
        static_cast<const unsigned short*>(up), codes, y, y2, groups, channels);
    launched("Muse IQ2_XXS P17");
}
template<int Type>
void launch_iq(const void* gate, const void* up, const int4* codes, float* y, float* y2,
               int groups, int channels, int n, cudaStream_t s) {
    const dim3 grid((channels+3)/4, up ? 2 : 1), block(32,4);
#define MUSE_IQ_CASE(N) case N: iq_rows<Type,N><<<grid,block,0,s>>>(static_cast<const unsigned short*>(gate), \
        static_cast<const unsigned short*>(up), codes, y, y2, groups, channels); break
    switch (n) {
        MUSE_IQ_CASE(1); MUSE_IQ_CASE(2); MUSE_IQ_CASE(3); MUSE_IQ_CASE(4);
        MUSE_IQ_CASE(5); MUSE_IQ_CASE(6); MUSE_IQ_CASE(7); MUSE_IQ_CASE(8);
        default: throw std::invalid_argument("Muse IQ requires 1 to 8 rows");
    }
#undef MUSE_IQ_CASE
    launched("Muse IQ projection");
}
} // namespace

#include "muse_iq2_decode.cuh"
#if defined(__linux__)
#include "muse_prefill.cuh"
#endif

void ffn_mmvq(int type, const void* gate, const void* up, const void* q81, void* scratch, float* y, float* y2,
              int width, int channels, int n, void* stream) {
    if (width <= 0 || width % 256 || channels <= 0 || channels % 2 || n < 1 || n > 8)
        throw std::invalid_argument("Muse CUDA FFN shape");
    if (type < 16 || type == 23)
        return kernels::muse_k_mmvq(type, gate, up, q81, y, y2, width, channels, n, stream);
    const int groups = width / 32, count = n * groups;
    const auto s = static_cast<cudaStream_t>(stream);
    auto* codes = static_cast<int4*>(scratch);
    iq_inputs<<<(count+127)/128, 128, 0, s>>>(static_cast<const int*>(q81), codes, count);
    launched("Muse IQ input");
    if (type == 16 && n == 8) {
        static const bool packed = [] {
            const char* mode = std::getenv("STRATA_MUSE_IQ2_P17");
            return mode && std::string(mode) == "1";
        }();
        if (packed) {
            static const bool reported = [] {
                std::fprintf(stderr, "Muse IQ2_XXS CUDA P17 window 8 active\n");
                return true;
            }();
            (void)reported;
            static const int split = [] {
                const char* v = std::getenv("STRATA_MUSE_IQ2_SPLIT_K");
                if (!v || !*v || std::string(v) == "1" || std::string(v) == "0") return 1;
                if (std::string(v) == "2") return 2;
                if (std::string(v) == "4") return 4;
                throw std::invalid_argument("STRATA_MUSE_IQ2_SPLIT_K expects 0, 1, 2 or 4");
            }();
            if (split > 1 && ((width == 19968 && channels == 6656) || (width == 6656 && channels == 19968))) {
                static const bool logged = [] {
                    std::fprintf(stderr, "Muse IQ2_XXS CUDA split-K %d active\n", split);
                    return true;
                }();
                (void)logged;
                if (split == 2) return launch_xxs<2>(gate,up,codes,y,y2,groups,channels,s);
                return launch_xxs<4>(gate,up,codes,y,y2,groups,channels,s);
            }
            return launch_xxs<1>(gate,up,codes,y,y2,groups,channels,s);
        }
    }
    switch (type) {
#define MUSE_IQ(T) case T: return launch_iq<T>(gate, up, codes, y, y2, groups, channels, n, s)
        MUSE_IQ(16); MUSE_IQ(17); MUSE_IQ(18); MUSE_IQ(21); MUSE_IQ(22);
#undef MUSE_IQ
        default: throw std::invalid_argument("Muse CUDA FFN type");
    }
}
} // namespace strata::poly::muse

namespace strata::poly::muse {
namespace {
__device__ __forceinline__ float host_half(const unsigned char* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(p)));
}

// Blocks such as Q6_K are only two-byte aligned.
__device__ __forceinline__ unsigned host_word(const unsigned char* p) {
    const auto* q = reinterpret_cast<const unsigned short*>(p);
    return q[0] | (unsigned(q[1]) << 16);
}

template<int Type>
__device__ __forceinline__ int host_codes(const unsigned char* p, int g, int j) {
    if constexpr (Type == 10)
        return (host_word(p+16+32*(g/4)+4*j) >> (2*(g%4))) & 0x03030303u;
    if constexpr (Type == 14) {
        const unsigned lo = host_word(p+64*(g/4)+32*(g%2)+4*j) >> (4*((g/2)%2));
        const unsigned hi = host_word(p+128+32*(g/4)+4*j) >> (2*(g%4));
        return (lo & 0x0f0f0f0fu) | ((hi & 0x03030303u) << 4);
    }
    unsigned v = (host_word(p+(Type==13 ? 48 : 16)+32*(g/2)+4*j) >> (4*(g%2))) & 0x0f0f0f0fu;
    if constexpr (Type == 13) v |= ((host_word(p+16+4*j) >> g) & 0x01010101u) << 4;
    return v;
}

// Eight lanes per row mirror the AVX lanes of k_rows, including the
// unrounded integer activation sums and the final 4,2,1 reduction.
template<int Type>
__global__ void host_k_rows(const unsigned char* weights, const int* input, float* out, int blocks, int rows) {
    constexpr int bytes = Type == 10 ? 84 : Type == 12 ? 144 : Type == 13 ? 176 : 210;
    const int row = blockIdx.x * 16 + threadIdx.x / 8;
    const int g = threadIdx.x % 8;
    if (row >= rows) return;
    auto* p = weights + size_t(row)*blocks*bytes;
    auto* x = input + (blockIdx.y*blocks*8 + g)*9;
    float sum = 0;
    for (int b = 0; b < blocks; ++b, p += bytes, x += 72) {
        int lo=0, hi=0, sl=0, sh=0;
#pragma unroll
        for (int j=0; j<4; ++j) {
            lo = STRATA_DP4A(host_codes<Type>(p,g,j),x[1+j],lo);
            hi = STRATA_DP4A(host_codes<Type>(p,g,j+4),x[5+j],hi);
            sl = STRATA_DP4A(0x01010101,x[1+j],sl);
            sh = STRATA_DP4A(0x01010101,x[5+j],sh);
        }
        int dot, minimum = 0;
        if constexpr (Type == 14) {
            const auto* sc = reinterpret_cast<const signed char*>(p+192+2*g);
            dot = sc[0]*(lo-32*sl) + sc[1]*(hi-32*sh);
        } else if constexpr (Type == 10) {
            dot = (p[2*g]&15)*lo + (p[2*g+1]&15)*hi;
            minimum = (p[2*g]>>4)*sl + (p[2*g+1]>>4)*sh;
        } else {
            const int a = g<4 ? p[4+g]&63 : (p[8+g]&15) | ((p[g]>>6)<<4);
            const int c = g<4 ? p[8+g]&63 : (p[8+g]>>4) | ((p[4+g]>>6)<<4);
            dot = a*(lo+hi);
            minimum = c*(sl+sh);
        }
        float weight = __fmul_rn(host_half(p+(Type==14 ? 208 : Type==10 ? 80 : 0)),float(dot));
        if constexpr (Type != 14) weight = __fmaf_rn(-host_half(p+(Type==10 ? 82 : 2)),float(minimum),weight);
        sum = __fmaf_rn(weight,__half2float(__ushort_as_half(x[0]&65535)),sum);
    }
    for (int d=4; d; d>>=1) sum += __shfl_xor_sync(__activemask(),sum,d,8);
    if (!g) out[blockIdx.y*rows+row] = sum;
}

// Each lane reads one group of a CPU tile. Accumulate in group order,
// just as the host kernel does, even when the last block is incomplete.
__global__ void host_iq4_rows(const Tile* tiles, const int* input, float* out, int blocks, int rows) {
    const int row = blockIdx.x*16 + threadIdx.x/8;
    const int g = threadIdx.x%8;
    if (row >= rows) return;
    const int r = row%8;
    const auto* x = input + (blockIdx.y*blocks*8+g)*9;
    float sum = 0;
    for (int b=0; b<blocks; ++b, x+=72) {
        const auto& t = tiles[(row/8)*blocks+b];
        int dot=0;
#pragma unroll
        for (int j=0; j<4; ++j) {
            const unsigned v = reinterpret_cast<const unsigned*>(t.codes[g][j])[r];
            unsigned lo=0, hi=0;
#pragma unroll
            for (int k=0; k<4; ++k) {
                lo |= unsigned(uint8_t(kvalues_iq4nl[(v>>(8*k))&15])) << (8*k);
                hi |= unsigned(uint8_t(kvalues_iq4nl[(v>>(8*k+4))&15])) << (8*k);
            }
            dot = STRATA_DP4A(int(lo),x[1+j],dot);
            dot = STRATA_DP4A(int(hi),x[5+j],dot);
        }
        const float scale = (t.base[r]*t.scale[g][r])*__half2float(__ushort_as_half(x[0]&65535));
#pragma unroll
        for (int i=0; i<8; ++i) {
            const auto mask = __activemask();
            sum = __fmaf_rn(__shfl_sync(mask,float(dot),i,8),__shfl_sync(mask,scale,i,8),sum);
        }
    }
    if (!g) out[blockIdx.y*rows+row] = sum;
}
} // namespace

void host_rows(int type, const void* weights, const void* q81, void* scratch, float* out,
               int width, int rows, int n, void* stream) {
    if (rows <= 0 || rows % 16 || width <= 0 || width % 256 || n < 1 || n > 8)
        throw std::invalid_argument("Muse host row dimensions");
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* x = static_cast<const int*>(q81);
    const dim3 grid(rows/16,n);
    switch (type) {
#define MUSE_HOST_K(T) case T: host_k_rows<T><<<grid,128,0,s>>>(static_cast<const unsigned char*>(weights),x,out,width/256,rows); break
        MUSE_HOST_K(10); MUSE_HOST_K(12); MUSE_HOST_K(13); MUSE_HOST_K(14);
#undef MUSE_HOST_K
        case 23: host_iq4_rows<<<grid,128,0,s>>>(static_cast<const Tile*>(weights),x,out,width/256,rows); break;
        default: return ffn_mmvq(type,weights,nullptr,q81,scratch,out,nullptr,width,rows,n,stream);
    }
    launched("Muse host rows");
}
} // namespace strata::poly::muse

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include "muse_tree.cuh"
#endif
