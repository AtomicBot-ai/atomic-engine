// Experimental single-sequence CUDA path for AtomicChat NemoChonk Nano.
// Math reference: ggml-org/llama.cpp, src/models/nemochonk.cpp (80ca635e13fe).
// Up to 2048 tokens each query sees the entire prefix. Longer sequences
// keep all keys and select up to 2048 positions per query and MQA layer.
#include "nemochonk.hpp"
#include "memory_snapshot.hpp"
#include "nemochonk_auto.hpp"
#include "prefill_q8_gemm.hpp"
#include "wide_mmvq.hpp"
#include "win_direct_io.hpp"
#include "strata/poly/kernels.hpp"
#include <cublas_v2.h>
#ifdef STRATA_POLY_HAVE_CPU_IQ8
#include "cpu_experts.hpp"
#include "cpu_iq_q81.hpp"
#include "strata/quant/isa.hpp"
#endif
#include "../image/vae/safetensors_lite.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cub/block/block_radix_sort.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#ifdef _WIN32
#include "strata/platform/memory.hpp"
#include <atomic>
#include <thread>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <future>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>
#include <type_traits>

namespace {
using namespace strata::kernels;
using Byte = unsigned char;
constexpr int D = 3072, Vocab = strata::poly::NemoChonk::vocab, Layers = 40;
constexpr int Batch = strata::poly::NemoChonk::max_batch;
constexpr int StreamBatch = strata::poly::nano_auto::stream_batch;
constexpr int Context = strata::poly::NemoChonk::context;
constexpr int IndexDim = 128, IndexHeads = 4;
constexpr float IndexEps = 1e-6f;
constexpr int Groups = 24, Key = 128, Value = 64, Steps = 3;
constexpr int Inner = Groups * Value, Channels = D + Steps * (D + Inner);
constexpr int Experts = 512, Top = 10, Latent = 768, Wide = 4096;
constexpr float Eps = 1e-5f;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

__device__ float warp_sum(float v) {
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
    return v;
}

// All blocks using this reduction have a whole number of warps.
__device__ float block_sum(float v) {
    __shared__ float sums[32];
    int i = threadIdx.x;
    v = warp_sum(v);
    if (!(i % 32)) sums[i / 32] = v;
    __syncthreads();
    float result = warp_sum(i % 32 < blockDim.x / 32 ? sums[i % 32] : 0.f);
    __syncthreads();
    return result;
}

__global__ void start_streams(float* streams, const float* row) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    streams += blockIdx.y * (3*D);
    row += blockIdx.y * D;
    streams[i] = streams[D + i] = streams[2 * D + i] = row[i];
}

// Keep each thread's 12 values across the reduction instead of staging them
// in the output buffer. The strided sum still visits columns in the same order.
constexpr int NormThreads = 256;
__global__ void read_norm(const float* __restrict__ streams, const float* __restrict__ read,
                          const float* __restrict__ norm, float* __restrict__ x) {
    streams += blockIdx.x * (3*D);
    x += blockIdx.x * D;
    static_assert(D % NormThreads == 0);
    float row[D / NormThreads];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < D / NormThreads; ++j) {
        const int i = threadIdx.x + j*NormThreads;
        float a = streams[i] * read[0] + streams[D+i] * read[1] + streams[2*D+i] * read[2];
        row[j] = a;
        sum += a * a;
    }
    float inv = rsqrtf(block_sum(sum) / D + Eps);
#pragma unroll
    for (int j = 0; j < D / NormThreads; ++j) {
        const int i = threadIdx.x + j*NormThreads;
        x[i] = row[j] * (inv * norm[i]);
    }
}

__global__ void write_streams(float* streams, const half* mix, const float* write,
                              const float* update, const float* extra) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    streams += blockIdx.y * (3*D);
    update += blockIdx.y * D;
    if (extra) extra += blockIdx.y * D;
    float a = streams[i], b = streams[D+i], c = streams[2*D+i];
    float u = update[i] + (extra ? extra[i] : 0.f);
    for (int j = 0; j < 3; ++j) {
        const half* m = mix + 3*j;
        streams[j*D+i] = a * __half2float(m[0]) + b * __half2float(m[1])
                       + c * __half2float(m[2]) + u * write[j];
    }
}

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void interleave(const float* src, float* dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y, n = gridDim.y;
    int start = i < D ? 0 : (i < (1+Steps)*D ? D : (1+Steps)*D);
    int width = i < D ? D : (i < (1+Steps)*D ? Steps*D : Steps*Inner);
    dst[t*Channels+i] = src[start*n + t*width + i-start];
}

// Only populated for non-linear verification. Row zero is the anchor.
// path[r] lists the exact logical sequence visible to row r, including r.
struct VerifyPaths {
    static constexpr int Rows = 1 + strata::poly::NemoChonk::max_depth;
    int parent[Rows], length[Rows], path[Rows][Rows];
};

// A causal four-tap convolution over the concatenated Q, three K and three V projections.
template<bool Tree>
__global__ void convolve(float* qkv, float* history, const float* taps, int count, float* snapshots, VerifyPaths paths) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float* h = history + i * 3;
    const float* w = taps + i * 4;
    float a = h[0], b = h[1], c = h[2];
    for (int t = 0; t < count; ++t, i += Channels) {
        if constexpr (Tree) {
            if (t && paths.parent[t] != t-1) {
                const float* src = snapshots + (paths.parent[t]*Channels + i%Channels)*3;
                a = src[0]; b = src[1]; c = src[2];
            }
        }
        float v = qkv[i];
        float f = a*w[0] + b*w[1] + c*w[2] + v*w[3];
        a = b; b = c; c = v;
        qkv[i] = f * sigmoid(f);
        if (snapshots && t+1 < count) {
            float* dst = snapshots + (t*Channels + i%Channels)*3;
            dst[0] = a; dst[1] = b; dst[2] = c;
        }
    }
    h[0] = a; h[1] = b; h[2] = c;
}

// Read the unmodified per-projection rows in parallel, then commit
// just the last three inputs after all reads of the old history.
__global__ void mx_convolve(const float* src, float* dst, const float* history, const float* taps, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x, t = blockIdx.y;
    const int start = i < D ? 0 : (i < (1+Steps)*D ? D : (1+Steps)*D);
    const int width = i < D ? D : (i < (1+Steps)*D ? Steps*D : Steps*Inner);
    const float* p = src + start*n + t*width + i-start;
    const float* h = history + i*3;
    float a = t < 3 ? h[t] : p[-3*width];
    float b = t < 2 ? h[t+1] : p[-2*width];
    float c = t < 1 ? h[t+2] : p[-width];
    const float* w = taps + i*4;
    float f = a*w[0] + b*w[1] + c*w[2] + p[0]*w[3];
    dst[t*Channels+i] = f * sigmoid(f);
}

__global__ void mx_history(const float* src, float* history, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const int start = i < D ? 0 : (i < (1+Steps)*D ? D : (1+Steps)*D);
    const int width = i < D ? D : (i < (1+Steps)*D ? Steps*D : Steps*Inner);
    for (int j = 0; j < 3; ++j)
        history[3*i+j] = src[start*n + (n-3+j)*width + i-start];
}

__global__ void normalize_keys(float* qkv) {
    float* p = qkv + blockIdx.y * Channels + blockIdx.x * Key + threadIdx.x;
    float x = *p;
    *p = x * rsqrtf(block_sum(x*x) + 1e-6f);
}

// One block owns a value row of a head's 64 x 128 recurrent state.
// Decay once per token, apply the three rank-one corrections in order,
// and only then read the updated state with the token's query.
template<bool Tree>
__global__ void delta(float* state, const float* qkv, const float* alpha, const float* beta,
                      const float* a, const float* dt, float* gated, int count, float* snapshots, VerifyPaths paths) {
    int h = blockIdx.x / Value, k = threadIdx.x;
    int col = h * Key + k, idx = blockIdx.x * Key + k;
    float s = state[idx];
    for (int t = 0; t < count; ++t) {
        if constexpr (Tree) {
            if (t && paths.parent[t] != t-1) s = snapshots[paths.parent[t]*Inner*Key+idx];
        }
        float z = alpha[h] + dt[h];
        float softplus = fmaxf(z, 0.f) + log1pf(expf(-fabsf(z)));
        s *= expf(a[h] * softplus);
        for (int step = 0; step < Steps; ++step) {
            float key = qkv[D + step * D + col];
            float v = qkv[(1 + Steps) * D + step * Inner + blockIdx.x];
            float error = v - block_sum(s * key);
            s += key * (error * sigmoid(beta[step * Groups + h]));
        }
        float out = block_sum(s * qkv[col]) * rsqrtf(float(Key));
        if (!k) {
            float g = gated[blockIdx.x];
            gated[blockIdx.x] = out * (g * sigmoid(g));
        }
        if (snapshots && t+1 < count) snapshots[t*Inner*Key+idx] = s;
        qkv += Channels;
        alpha += Groups;
        beta += Groups*Steps;
        gated += Inner;
    }
    state[idx] = s;
}

// Accumulate the four local products before exchanging warp partials.
// This keeps the recurrent steps causal but changes the FP32 sum order.
__device__ __forceinline__ float mx_dot(const float (&s)[4], const float (&k)[4]) {
    return warp_sum((s[0]*k[0]+s[2]*k[2]) + (s[1]*k[1]+s[3]*k[3]));
}

// Every one of a head's 64 recurrent rows shares these coefficients.
__global__ void mx_coefficients(float* alpha, float* beta, const float* a, const float* dt, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n*Groups) return;
    int h = i%Groups;
    float z = alpha[i] + dt[h];
    alpha[i] = expf(a[h]*(fmaxf(z, 0.f) + log1pf(expf(-fabsf(z)))));
#pragma unroll
    for (int j = 0; j < Steps; ++j) {
        int idx = (i/Groups*Steps+j)*Groups + h;
        beta[idx] = sigmoid(beta[idx]);
    }
}

// Four values per lane from the same original warp. Fold XOR 16 and
// 8 locally, finish that warp with XOR 4,2,1, then combine the four
// warp sums in block_sum order (2,1). Round products before adding.
template<bool Exact>
__device__ __forceinline__ float delta_dot(const float (&s)[4], const float (&k)[4]) {
    if constexpr (!Exact) return mx_dot(s, k);
    float v = (__fmul_rn(s[0], k[0]) + __fmul_rn(s[2], k[2])) +
              (__fmul_rn(s[1], k[1]) + __fmul_rn(s[3], k[3]));
#pragma unroll
    for (int d = 4; d; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    return v;
}

template<bool Exact>
__global__ void mx_delta(float* __restrict__ state, const float* __restrict__ qkv,
                         const float* __restrict__ alpha, const float* __restrict__ beta,
                         float* __restrict__ gated, int n) {
    constexpr int Quarters = Key/32;
    static_assert(Quarters == 4);
    int row = blockIdx.x*blockDim.y + threadIdx.y, lane = threadIdx.x;
    constexpr int stride = Exact ? 8 : 32;
    const int first = Exact ? (lane/8)*32 + lane%8 : lane;
    int h = row/Value, col = h*Key + first;
    float s[Quarters];
#pragma unroll
    for (int i = 0; i < Quarters; ++i) s[i] = state[row*Key + first + stride*i];
#pragma unroll 2
    for (int t = 0; t < n; ++t) {
        float decay = alpha[t*Groups+h];
        const auto* q = qkv + t*Channels;
        float keys[Steps+1][Quarters];
#pragma unroll
        for (int step = 0; step <= Steps; ++step) {
#pragma unroll
            for (int i = 0; i < Quarters; ++i) keys[step][i] = q[step*D + col + stride*i];
        }
#pragma unroll
        for (int i = 0; i < Quarters; ++i) s[i] *= decay;
#pragma unroll
        for (int step = 0; step < Steps; ++step) {
            float v = q[(1+Steps)*D + step*Inner + row];
            float gain = beta[(t*Steps+step)*Groups+h];
            float error = v - delta_dot<Exact>(s, keys[step+1]);
#pragma unroll
            for (int i = 0; i < Quarters; ++i) s[i] += keys[step+1][i]*(error*gain);
        }
        float out = delta_dot<Exact>(s, keys[0])*rsqrtf(float(Key));
        if (!lane) {
            float g = gated[t*Inner+row];
            gated[t*Inner+row] = out * (g * sigmoid(g));
        }
    }
#pragma unroll
    for (int i = 0; i < Quarters; ++i) state[row*Key + first + stride*i] = s[i];
}

__global__ void norm_groups(float* gated, const float* norm) {
    int i = blockIdx.x * Value + threadIdx.x;
    gated += blockIdx.y * Inner;
    float a = gated[i];
    gated[i] = a * rsqrtf(block_sum(a*a) / Value + Eps) * norm[i];
}

// The indexer uses affine LayerNorm (including the mean and bias).
template<int Width>
__global__ void index_norm(const float* src, const float* scale, const float* bias, float* dst) {
    src += blockIdx.x * Width;
    dst += blockIdx.x * Width;
    float sum = 0;
    for (int j = threadIdx.x; j < Width; j += blockDim.x) sum += src[j];
    float mean = block_sum(sum) / Width;
    float var = 0;
    for (int j = threadIdx.x; j < Width; j += blockDim.x) {
        float a = src[j] - mean;
        var += a*a;
    }
    float inv = rsqrtf(block_sum(var) / Width + IndexEps);
    for (int j = threadIdx.x; j < Width; j += blockDim.x)
        dst[j] = (src[j]-mean) * inv * scale[j] + bias[j];
}

// A proposal sees only its own ancestors. The path is increasing, so each
// row's scores can be packed in place before ranking the logical positions.
__global__ void index_paths(float* scores, int stride, int pos, VerifyPaths paths) {
    int t = threadIdx.x;
    float* row = scores + size_t(t)*stride + pos;
    for (int j = 0; j < paths.length[t]; ++j) row[j] = row[paths.path[t][j]];
}

// 16 queries share one unrotated K/V head. Reuse each key across heads,
// keeping the same eight products per lane and the same warp reduction.
template<int Heads>
__device__ void attention_dots(const float* q, const float* k, float* scores) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        float dot = 0;
#pragma unroll
        for (int i = lane; i < 256; i += 32) dot += q[h*256+i] * k[i];
        dot = warp_sum(dot);
        if (!lane) scores[h*Context] = dot / 16.f;
    }
}

// All 256 threads participate. Keep the unnormalized weights until after
// summing V so the division and every FP32 sum stay in their original order.
__device__ float attention_weights(float* row, int n) {
    int t = threadIdx.x;
    float peak = -CUDART_INF_F;
    for (int p = t; p < n; p += 256) peak = fmaxf(peak, row[p]);
    __shared__ float maxima[8];
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    if (!(t%32)) maxima[t/32] = peak;
    __syncthreads();
    peak = maxima[t%8];
    for (int d = 4; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    float sum = 0;
    for (int p = t; p < n; p += 256) {
        row[p] = expf(row[p] - peak);
        sum += row[p];
    }
    return block_sum(sum);
}

// A single query has only 16 heads. Distribute its scores across positions
// (one warp per key), then distribute V across independent output columns.
__global__ void decode_scores(const float* __restrict__ q, const float* __restrict__ keys,
                              int n, float* __restrict__ scores, const int32_t* __restrict__ selected) {
    const int p = blockIdx.x*8 + threadIdx.x/32, head = blockIdx.y*4;
    if (p >= n) return;
    const int key = selected ? selected[p] : p;
    attention_dots<4>(q + head*256, keys + size_t(key)*256, scores + head*Context+p);
}

template<bool Sparse>
__global__ void decode_values(const float* __restrict__ raw, const float* __restrict__ values, int n,
                              float* __restrict__ result, const int32_t* __restrict__ selected) {
    const int t = threadIdx.x, head = blockIdx.x;
    __shared__ float scores[Context];
    __shared__ int indices[Sparse ? Context : 1];
    if constexpr (Sparse) n = Context;
    for (int p = t; p < n; p += 256) {
        scores[p] = raw[head*Context+p];
        if constexpr (Sparse) indices[p] = selected[p];
    }
    const float denom = attention_weights(scores, n);
    if (t >= 64) return;
    const int col = blockIdx.y*64+t;
    auto value = [&](int p) { return values[size_t(Sparse ? indices[p] : p)*256+col]; };

    // Prefetch the next tile while consuming this one. A single accumulator
    // per column follows the selected positions in order, including the tail.
    constexpr int Tile = 64;
    float a = 0, next[Tile];
    int p = 0;
    if (n >= Tile) {
#pragma unroll
        for (int i = 0; i < Tile; ++i) next[i] = value(i);
        for (; p+2*Tile <= n; p += Tile) {
#pragma unroll
            for (int i = 0; i < Tile; ++i) {
                float v = next[i];
                next[i] = value(p+Tile+i);
                a += scores[p+i]*v;
            }
        }
#pragma unroll
        for (int i = 0; i < Tile; ++i) a += scores[p+i]*next[i];
        p += Tile;
    }
#pragma unroll 8
    for (; p < n; ++p) a += scores[p]*value(p);
    result[head*256+col] = a / denom;
}

template<bool Tree, bool Sparse, int Heads>
__global__ void attention(const float* __restrict__ q, const float* __restrict__ keys,
                          const float* __restrict__ values, int pos, float* __restrict__ result,
                          VerifyPaths paths, const int32_t* __restrict__ selected) {
    const int t = threadIdx.x, head = blockIdx.x*Heads;
    q += blockIdx.y * 4096 + head*256;
    result += blockIdx.y * 4096 + head*256;
    const int visible = pos + (Tree ? paths.length[blockIdx.y] : int(blockIdx.y)+1);
    const int n = Sparse ? min(Context, visible) : visible;
    // Keep reduction indices identical to single-sequence attention.
    auto physical = [&](int p) {
        if constexpr (Sparse) p = selected[blockIdx.y*Context+p];
        if constexpr (Tree) if (p >= pos) return pos + paths.path[blockIdx.y][p-pos];
        return p;
    };
    __shared__ float scores[Heads*Context];
    for (int p = t / 32; p < n; p += 8)
        attention_dots<Heads>(q, keys + size_t(physical(p))*256, scores+p);
    __syncthreads();
    float denom[Heads], a[Heads]{};
#pragma unroll
    for (int h = 0; h < Heads; ++h) denom[h] = attention_weights(scores+h*Context, n);
#pragma unroll 8
    for (int p = 0; p < n; ++p) {
        float v = values[size_t(physical(p))*256+t];
#pragma unroll
        for (int h = 0; h < Heads; ++h) a[h] += scores[h*Context+p]*v;
    }
#pragma unroll
    for (int h = 0; h < Heads; ++h) result[h*256+t] = a[h] / denom[h];
}

// Each of the 16 heads sees all earlier keys, including previous
// prompt chunks. Explicitly zero future positions before multiplying V.
__global__ void mx_softmax(float* scores, int keys, int pos) {
    int t = threadIdx.x, n = pos + blockIdx.x/16 + 1;
    float* row = scores + blockIdx.x*keys;
    const float inv = 1.f / attention_weights(row, n);
    for (int p = t; p < keys; p += 256) row[p] = p < n ? row[p]*inv : 0.f;
}

__global__ void activate(float* x) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    float a = fmaxf(0.f, 16.f * tanhf(x[i] / 16.f));
    x[i] = a * a;
}

__global__ void route(const float* x, const float* router, float* scores) {
    x += blockIdx.y * D;
    scores += blockIdx.y * Experts;
    float a = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) a += x[i] * router[blockIdx.x*D+i];
    float p = sigmoid(block_sum(a));
    if (!threadIdx.x) scores[blockIdx.x] = p;
}

// Eight tokens share two router rows. Each lane still accumulates its
// original 12 columns in sequence. Reduce the eight warp sums as in route.
__global__ void route_eight(const float* __restrict__ x, const float* __restrict__ router, float* scores) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x += blockIdx.y * 8 * D;
    router += 2*blockIdx.x * D;
    float a[2][8] = {};
#pragma unroll 2
    for (int i = threadIdx.x; i < D; i += 256) {
        float w0 = router[i], w1 = router[D+i];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = x[j*D+i];
            a[0][j] += v * w0;
            a[1][j] += v * w1;
        }
    }
    __shared__ float partial[2][8][8];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = warp_sum(a[r][j]);
            if (!lane) partial[r][j][warp] = v;
        }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float sum = warp_sum(lane < 8 ? partial[r][warp][lane] : 0.f);
        if (!lane) scores[(blockIdx.y*8+warp)*Experts+2*blockIdx.x+r] = sigmoid(sum);
    }
}

template<int N> struct Weights { float p[N][Top]; };

template<int N>
__global__ void combine(const float* rows, Weights<N> weights, const float* norm, float* latent) {
    int i = threadIdx.x;
    float a = 0;
    for (int j = 0; j < Top; ++j) a += weights.p[blockIdx.x][j] * rows[(blockIdx.x*Top+j)*Latent+i];
    latent += blockIdx.x * Latent;
    latent[i] = a * rsqrtf(block_sum(a*a) / Latent + Eps) * norm[i];
}

#ifdef STRATA_POLY_HAVE_CPU_IQ8
// For a fully resident bank the host never needs the route. Reuse the
// upload scratch for an indirect MMVQ task list, consumed in stream order.
struct ResidentRoute {
    const void* up[Top];
    const void* down[Top];
    int32_t slot[Top];
    float weight[Top];
};
struct ResidentBias { float value[Experts]; };

__global__ void select_resident(const float* scores, ResidentBias bias, float scale,
                                const Byte* up, size_t up_stride, const Byte* down, size_t down_stride,
                                ResidentRoute* task, int* invalid) {
    constexpr unsigned mask = 0xffffffffu;
    int lane = threadIdx.x;
    float rank[Experts/32];
    bool bad = false;
    #pragma unroll
    for (int i = 0; i < Experts/32; ++i) {
        int id = 32*i+lane;
        float v = scores[id] + bias.value[id];
        bad |= !isfinite(v);
        rank[i] = isfinite(v) ? v : 0.f;
    }
    if (__any_sync(mask, bad) && !lane) *invalid = 1;
    float sum = 0.f;
    for (int j = 0; j < Top; ++j) {
        int id = lane;
        float best = rank[0];
        #pragma unroll
        for (int i = 1; i < Experts/32; ++i) {
            if (rank[i] > best) {
                best = rank[i];
                id = 32*i+lane;
            }
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            float other = __shfl_xor_sync(mask, best, d);
            int k = __shfl_xor_sync(mask, id, d);
            if (other > best || (other == best && k < id)) {
                best = other;
                id = k;
            }
        }
        #pragma unroll
        for (int i = 0; i < Experts/32; ++i)
            if (32*i+lane == id) rank[i] = -CUDART_INF_F;
        if (!lane) {
            task->slot[j] = j;
            task->up[j] = up + id*up_stride;
            task->down[j] = down + id*down_stride;
            task->weight[j] = scores[id];
            sum += scores[id];
        }
    }
    if (!lane) {
        float denom = fmaxf(sum, 6.103515625e-5f);
        for (int j = 0; j < Top; ++j)
            task->weight[j] = __fdiv_rn(__fmul_rn(scale, task->weight[j]), denom);
    }
}

__global__ void combine_resident(const float* rows, const ResidentRoute* task,
                                 const float* norm, float* latent) {
    int i = threadIdx.x;
    float a = 0.f;
    for (int j = 0; j < Top; ++j) a += task->weight[j] * rows[j*Latent+i];
    latent[i] = a * rsqrtf(block_sum(a*a) / Latent + Eps) * norm[i];
}
#endif

// The mapped IQ banks stay pageable. Only the upload slots need pinned
// memory. A failed WDDM query disables automatic streaming, while an
// observed local limit also constrains ordinary placement and regrowth.
bool iq_memory_room(size_t& free, size_t uploads = 0, strata::poly::MemorySnapshot* sample = nullptr) {
#ifdef _WIN32
    int device = 0;
    cudaDeviceProp prop{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&prop, device));
    if (!prop.tccDriver) {
        uint64_t budget = 0, used = 0;
        std::string why;
        if (!strata::platform::gpu_local_memory_budget(prop.luid, budget, used, why)) return false;
        if (sample) {
            sample->gpu_budget = budget;
            sample->gpu_usage = used;
        }
        free = std::min(free, strata::poly::nano_auto::segment_room(budget, used));
        if (uploads && (!strata::platform::gpu_shared_memory_budget(prop.luid, budget, used, why) ||
                        strata::poly::nano_auto::segment_room(budget, used) < uploads)) return false;
    }
    if (uploads) {
        MEMORYSTATUSEX mem{};
        mem.dwLength = sizeof(mem);
        if (!GlobalMemoryStatusEx(&mem) || mem.ullAvailPageFile < uploads) return false;
    }
#else
    (void)free;
    (void)uploads;
    (void)sample;
#endif
    return true;
}

struct Device {
    cudaStream_t stream = nullptr;
    std::vector<void*> allocations;
    size_t available = 0, initial_available = 0;
    static constexpr size_t Reserve = size_t(1536) << 20;

    const bool iq_budget;
    explicit Device(size_t limit) : iq_budget(limit != 0) {
        size_t free, total;
        check(cudaMemGetInfo(&free, &total));
        if (iq_budget) iq_memory_room(free);
        require(free > Reserve, "insufficient free VRAM");
        available = free - Reserve;
        if (iq_budget) available = std::min(available, limit);
        initial_available = available;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    Device(const Device&) = delete;
    ~Device() {
        cudaStreamSynchronize(stream);
        for (auto p : allocations) cudaFree(p);
        cudaStreamDestroy(stream);
    }

    Byte* allocate_bytes(size_t bytes, bool optional) {
        require(bytes <= available, "allocation would exceed the VRAM budget");
        Byte* p = nullptr;
        const auto status = cudaMalloc(&p, bytes);
        if (optional && status == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return nullptr;
        }
        check(status);
        allocations.push_back(p);
        available -= bytes;
        return p;
    }

    // Only used during construction. Scratch, uploads and expert caches
    // have independent lifetimes and must stay outside the layer allocation.
    strata::poly::nano_auto::FixedLayout layout;
    Byte* layer_base = nullptr;
    size_t layer_bytes = 0;
    bool sizing = false;

    template<class T> T* alloc(size_t count, const void* src = nullptr, bool optional = false) {
        require(count <= SIZE_MAX / sizeof(T), "Nano allocation size overflow");
        const size_t bytes = count * sizeof(T);
        if (sizing) {
            layout.take(bytes, SIZE_MAX);
            return nullptr;
        }
        Byte* storage = layer_base ? layer_base + layout.take(bytes, layer_bytes)
                                   : allocate_bytes(bytes, optional);
        if (!storage) return nullptr;
        T* p = reinterpret_cast<T*>(storage);
        if (src) check(cudaMemcpyAsync(p, src, bytes, cudaMemcpyHostToDevice, stream));
        else check(cudaMemsetAsync(p, 0, bytes, stream));
        return p;
    }

    // Only for idle, disposable buffers owned by this Device.
    bool release(Byte* p, size_t bytes) {
        auto it = std::find(allocations.begin(), allocations.end(), p);
        if (it == allocations.end()) return false;
        check(cudaFree(p));
        allocations.erase(it);
        available += bytes;
        return true;
    }

    Byte* restore(size_t bytes, bool upload = false) {
        // Keep another bank's worth of room for growing caches. An upload
        // buffer is a single fixed allocation. Recheck space just before malloc.
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total));
        if (!iq_memory_room(free)) return nullptr;
        const size_t slack = upload ? strata::poly::kUploadRestoreSlack : bytes;
        if (bytes > available || free < Reserve || free - Reserve < bytes ||
            free - Reserve - bytes < slack) return nullptr;
        Byte* p = nullptr;
        const auto status = cudaMalloc(&p, bytes);
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return nullptr;
        }
        check(status);
        allocations.push_back(p); // release() retained vector capacity
        available -= bytes;
        return p;
    }
};

namespace q8gemm = strata::poly::prefill_q8;

// Preserve the Q8_1 codes and the half-precision activation scales. Only
// the block accumulation order changes in the Tensor Core multiplication.
__global__ void nano_unpack(const block_q8_1* input, int* codes, float* scale,
                            int rows, int blocks, int ld) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = idx / (8*blocks), b = idx/8 % blocks;
    if (row >= ld) return;
    if (row < rows) {
        const auto& q = input[idx/8];
        codes[idx] = reinterpret_cast<const int*>(q.qs)[idx%8];
        if (idx%8 == 0) scale[b*ld+row] = __low2float(q.ds);
    } else if (idx%8 == 0) scale[b*ld+row] = 0;
}

// Pack a 16-token group by K block for coalesced loads in the masked MMA.
// Both original Q8_1 and this temporary layout fit in the routed FFN scratch.
__global__ void pack_dense(const block_q8_1* q, int2* codes, float* scales, int nb) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    int t = i%4, j = (i/4)%16, b = (i/64)%nb, group = (i/64)/nb;
    const auto& src = q[(group*16+j)*nb+b];
    const auto* p = reinterpret_cast<const int*>(src.qs);
    codes[i] = make_int2(p[t], p[4+t]);
    if (!t) scales[i/4] = __low2float(src.ds);
}

// One warp per block within the original 8-block partial sum. Load
// the next three weight slices while evaluating the current one.
template<int K>
__global__ void __launch_bounds__(256,2) dense_16(const Byte* w, const int2* x, const float* scales, float* y, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int nb = K/32, steps = nb/8;
    static_assert(K%256 == 0);
    __shared__ union {
        uint4 stage[4][16][17];
        float partial[8][4][8][32];
    } smem;
    const int tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const int g = lane/4, t = lane%4;
    const int row = 16*blockIdx.y, col = 16*blockIdx.x;
    // Visit 8-block slices in native order. At K=1536 the sequence
    // is 0,32,8,40,16,24 because the last two warps have one slice.
    auto start = [&](int p) {
        if constexpr (K == Latent) return p*8;
        else if constexpr (K == Inner) return p < 4 ? (p/2)*8 + (p%2)*32 : (p-2)*8;
        else return (p/(nb/32))*8 + p%(nb/32)*32;
    };
    auto issue = [&](int p) {
        if (p < steps) {
            const int r = tid/16, u = tid%16;
            auto copy = [&](int i) {
                const Byte* src = w + ((row+r)*nb + start(p))*34 + i*16;
                unsigned dst = __cvta_generic_to_shared(&smem.stage[p%4][r][i]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            };
            copy(u);
            if (!u) copy(16);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int p = 0; p < 3; ++p) issue(p);
    float total[4][8] = {};
    int p = 0;
#pragma unroll 1
    for (int yy = 0; yy < 4; ++yy) {
        float acc[4][8] = {};
#pragma unroll 3
        for (int b = 8*yy; b < nb; b += 32, ++p) {
            const int off = col*nb + (b + warp)*16;
            int2 v[2]; float2 sx[2];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                v[c] = x[4*off + 32*c + lane];
                sx[c] = reinterpret_cast<const float2*>(scales+off)[4*c+t];
            }
            asm volatile("cp.async.wait_group 2;" ::: "memory");
            __syncthreads();
            issue(p+3);
            int a[2][2];
            float dw[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const auto* q = reinterpret_cast<const block_q8_0*>(smem.stage[p%4][g+8*r]) + warp;
                dw[r] = __half2float(q->d);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const auto* u = reinterpret_cast<const uint16_t*>(q->qs + h*16 + 4*t);
                    a[h][r] = unsigned(u[0]) | (unsigned(u[1])<<16);
                }
            }
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const float factor[4] = {dw[0]*sx[c].x,dw[0]*sx[c].y,dw[1]*sx[c].x,dw[1]*sx[c].y};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int z = k<2 ? v[c].x : v[c].y;
                    int d[4];
                    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                        : "r"(a[k/2][0]), "r"(a[k/2][1]), "r"(t/2 == k%2 ? z : 0), "r"(0));
#pragma unroll
                    for (int f = 0; f < 4; ++f) acc[k][4*c+f] += factor[f]*float(d[f]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int f = 0; f < 8; ++f) total[k][f] += acc[k][f];
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int f = 0; f < 8; ++f) smem.partial[warp][k][f][lane] = total[k][f];
    __syncthreads();
    float s[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = smem.partial[i][k][warp][lane]+smem.partial[i+4][k][warp][lane];
        s[k] = (a[0]+a[2]) + (a[1]+a[3]);
    }
    y[(col+8*(warp/4)+2*t+warp%2)*rows + row+g+8*(warp/2%2)] = (s[0]+s[2]) + (s[1]+s[3]);
#endif
}

struct Matrix {
    int in = 0, out = 0;
    const Byte* data = nullptr;
    int type = 8;
};

// Use the same kernels for the target head and the shared draft head.
// Keep the original per-format arithmetic across prefill and verification.
void project_quantized(const Matrix& w, const Byte* input, float* dst, int n, cudaStream_t stream) {
    if (w.type == 12) native_q4_k_mmvq(w.data, input, dst, w.in, w.out, n, stream);
    else if (w.type == 14) native_q6_k_mmvq(w.data, input, dst, w.in, w.out, n, stream);
    else native_q8_0_mmvq(w.data, input, dst, w.in, w.out, n, stream);
}

struct Embedding {
    const Byte* data;
    size_t stride;
    int type;
};

// Keep 32 candidates per tile. Any discarded token already has 32
// predecessors in its tile, so it cannot make the final shortlist.
// Stable descending sorts preserve the lowest token ID on exact ties.
struct Pick { float score; int id; };

template<int Items, bool First>
__global__ void shortlist_tiles(const float* logits, const Pick* input, Pick* output) {
    using Sort = cub::BlockRadixSort<float, 256, Items, int>;
    __shared__ typename Sort::TempStorage temp;
    float scores[Items];
    int ids[Items];
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int j = (blockIdx.x * 256 + threadIdx.x) * Items + i;
        if constexpr (First) {
            float v = logits[j];
            // Propagate invalid rows to the first slot for the host check.
            scores[i] = (__float_as_uint(v) & 0x7f800000u) == 0x7f800000u ? CUDART_INF_F : v;
            ids[i] = j % Vocab;
        } else {
            scores[i] = input[j].score;
            ids[i] = input[j].id;
        }
    }
    Sort(temp).SortDescendingBlockedToStriped(scores, ids);
    if (threadIdx.x < 32) output[blockIdx.x * 32 + threadIdx.x] = {scores[0], ids[0]};
}

// One warp per token picks the ten experts. Bias is only for ranking.
// Resolve ties by expert index and return the original, unbiased score.
struct MxBias { float value[Experts]; };
template<bool Raw>
__global__ void mx_select(const float* scores, MxBias bias, Pick* out) {
    const int row = blockIdx.x, lane = threadIdx.x;
    scores += row*Experts;
    float rank[Experts/32];
#pragma unroll
    for (int i = 0; i < Experts/32; ++i) {
        int id = 32*i+lane;
        float v = (Raw ? sigmoid(scores[id]) : scores[id]) + bias.value[id];
        rank[i] = isfinite(v) ? v : CUDART_INF_F;
    }
    for (int j = 0; j < Top; ++j) {
        int id = lane;
        float best = rank[0];
#pragma unroll
        for (int i = 1; i < Experts/32; ++i) {
            if (rank[i] > best) {
                best = rank[i];
                id = 32*i+lane;
            }
        }
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            float other = __shfl_xor_sync(0xffffffffu, best, d);
            int k = __shfl_xor_sync(0xffffffffu, id, d);
            if (other > best || (other == best && k < id)) {
                best = other;
                id = k;
            }
        }
#pragma unroll
        for (int i = 0; i < Experts/32; ++i)
            if (32*i+lane == id) rank[i] = -CUDART_INF_F;
        if (!lane) out[row*Top+j] = {isfinite(best) ? (Raw ? sigmoid(scores[id]) : scores[id]) : CUDART_INF_F, id};
    }
}

struct GpuPicks {
    Pick *tiles, *merged, *result;
    Pick host[32 * (strata::poly::NemoChonk::max_depth + 1)];
    explicit GpuPicks(Device& gpu, int rows)
        : tiles(gpu.alloc<Pick>(rows*8192)), merged(gpu.alloc<Pick>(rows*256)),
          result(gpu.alloc<Pick>(rows*32)) {}

    void collect(const float* logits, int rows, cudaStream_t stream) {
        static_assert(Vocab == 256*1024);
        shortlist_tiles<4,true><<<rows*256,256,0,stream>>>(logits, nullptr, tiles);
        shortlist_tiles<4,false><<<rows*8,256,0,stream>>>(nullptr, tiles, merged);
        shortlist_tiles<1,false><<<rows,256,0,stream>>>(nullptr, merged, result);
        check(cudaMemcpyAsync(host, result, rows*32*sizeof(Pick), cudaMemcpyDeviceToHost, stream));
    }

    const Pick* row(int t) const {
        const Pick* p = host + 32*t;
        if (!std::isfinite(p->score)) throw std::runtime_error("non-finite GPU logits");
        return p;
    }
};

#include "nemochonk_dflash.cuh"
#include "nemochonk_iq2s.cuh"
#include "nemochonk_mx.cuh"

// Both dense_16 and iq_batch use the same SM80 integer MMA guard as
// nano_iq2s_tc in this translation unit. Wide MMVQ is built separately.
bool iq_wide_supported() {
    return native_mmvq_multi_exact() && strata::poly::wide_mmvq::enabled() &&
           strata::poly::wide_mmvq::device_supported();
}

struct Selection { int id, row; };

// One weight pointer per tile works for resident, cached and staged
// experts. Keep the original row indices and stay below 4 KiB per launch.
template<int C> struct IqBatch {
    struct Tile { const Byte* weight; uint16_t width, row[C]; };
    static constexpr int Count = 3840/sizeof(Tile);
    Tile tile[Count];
};

template<int K, class Block, int C>
__global__ void __launch_bounds__(256,2) iq_batch(const block_q8_1* __restrict__ input,
                         float* __restrict__ output, IqBatch<C> batch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int Rows = K == Latent ? Wide : Latent;
    constexpr bool iq3 = std::is_same_v<Block, block_iq3_s>;
    const auto& tile = batch.tile[blockIdx.y];
    const int lane = threadIdx.x, part = threadIdx.y;
    const int g = lane/4, t = lane%4, row = blockIdx.x*16 + g;
    const auto* w = reinterpret_cast<const Block*>(tile.weight) + row*(K/256);
    const block_q8_1* x[C/8];
#pragma unroll
    for (int c = 0; c < C/8; ++c) {
        int r = tile.row[8*c+g < tile.width ? 8*c+g : 0];
        x[c] = input + (K == Latent ? r/Top : r)*(K/32);
    }
    float sums[C/8][4][4] = {};
    // Same integer truncations and four virtual lanes as nano_iq2s_tc.
#pragma unroll 4
    for (int b = 0; b < K/256; ++b) {
        int a[2][2], scales[2];
        float dw[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const auto& q = w[b + r*8*(K/256)];
            dw[r] = __half2float(q.d);
            if constexpr (iq3) scales[r] = 1 + 2*((q.scales[part/2] >> (4*(part%2))) & 15);
            else scales[r] = q.scales[part];
            unsigned hi = q.qh[part];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int i = h*2 + t/2, j = part*4+i;
                unsigned mag, mask;
                if constexpr (iq3) {
                    int p = h*4+t;
                    mag = iq3s_grid[q.qs[part*8+p] | (((hi >> p)&1)<<8)];
                    mask = (q.signs[j] >> (4*(t%2))) & 15;
                } else {
                    unsigned idx = q.qs[j] | (((hi >> (2*i)) & 3) << 8);
                    mag = unsigned(iq2s_grid[idx] >> (32*(t%2)));
                    mask = (q.qs[32+j] >> (4*(t%2))) & 15;
                }
                unsigned ones = (mask*0x00204081u) & 0x01010101u;
                a[h][r] = (mag ^ (ones*255u)) + ones;
            }
        }
#pragma unroll
        for (int c = 0; c < C/8; ++c) {
            const auto& q = x[c][b*8+part];
            float dx = __low2float(q.ds);
            float sx[2] = {__shfl_sync(0xffffffff, dx, t*8), __shfl_sync(0xffffffff, dx, t*8+4)};
            int dot[2][4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int v = reinterpret_cast<const int*>(q.qs)[h*4+t];
                asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                    : "=r"(dot[h][0]), "=r"(dot[h][1]), "=r"(dot[h][2]), "=r"(dot[h][3])
                    : "r"(a[h][0]), "r"(a[h][1]), "r"(v), "r"(0));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int s = scales[i/2], lo = dot[0][i], hi = dot[1][i];
                int value = iq3 ? (lo+hi)*s : (lo*(s & 15) + hi*(s >> 4) + (lo+hi)/2)/4;
                sums[c][b%4][i] += (dw[i/2]*sx[i%2])*value;
            }
        }
    }
    __shared__ float partial[C/2][8][32];
#pragma unroll
    for (int c = 0; c < C/8; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto& s = sums[c];
            partial[4*c+i][part][lane] = (s[0][i]+s[2][i]) + (s[1][i]+s[3][i]);
        }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < (C+15)/16; ++j) {
        const int col = 16*j + (part/4)*8 + 2*t + part%2;
        if (col < tile.width) {
            const auto& p = partial[8*j+part];
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = p[i][lane]+p[i+4][lane];
            output[tile.row[col]*Rows + row + 8*((part/2)%2)] = (v[0]+v[2]) + (v[1]+v[3]);
        }
    }
#endif
}

template<int K, class Block = block_iq2_s>
void batched_iq(const Byte* w, const Byte* const* matrix, const Byte* x, float* y,
                const Selection* sorted, int count, cudaStream_t stream) {
    constexpr int Rows = K == Latent ? Wide : Latent;
    static_assert(Top*Batch <= 65536 && Experts <= 65536);
    IqBatch<8> small{};
    IqBatch<16> large{};
    IqBatch<32> full{};
    int n8 = 0, n16 = 0, n32 = 0;
    auto launch = [&](auto& batch, int& num) {
        if (!num) return;
        iq_batch<K,Block><<<dim3(Rows/16,num),dim3(32,8),0,stream>>>(
            reinterpret_cast<const block_q8_1*>(x), y, batch);
        check(cudaGetLastError());
        num = 0;
    };
    auto push = [&](auto& batch, int& num, int first, int width) {
        auto& tile = batch.tile[num++];
        const int id = sorted[first].id;
        tile.weight = matrix ? matrix[id] : w + size_t(id)*Rows*(K/256)*sizeof(Block);
        tile.width = width;
        for (int i = 0; i < width; ++i) tile.row[i] = sorted[first+i].row;
        if (num == int(std::size(batch.tile))) launch(batch, num);
    };
    for (int j = 0; j < count;) {
        int end = j+1;
        while (end < count && sorted[end].id == sorted[j].id) ++end;
        while (j < end) {
            int width = end-j >= 24 ? std::min(32,end-j) : std::min(16,end-j);
            if (width <= 8) push(small, n8, j, width);
            else if (width <= 16) push(large, n16, j, width);
            else push(full, n32, j, width);
            j += width;
        }
    }
    launch(small, n8);
    launch(large, n16);
    launch(full, n32);
}

// The slots hold immutable weights, never activations. Recompute the preferred
// set once per layer batch. Keep an existing entry on equal frequency.
struct ExpertCache {
    int capacity;
    Byte* base;
    std::array<float, Experts> frequency{};
    std::array<Byte*, Experts> ready{}, fill{};
    std::vector<Byte*> free;

    ExpertCache(Byte* storage, size_t stride, int count) : capacity(count) {
        bind(storage, stride);
    }

    void bind(Byte* storage, size_t stride) {
        base = storage;
        ready.fill(nullptr);
        fill.fill(nullptr);
        free.clear();
        if (base) for (int i = 0; i < capacity; ++i) free.push_back(base + i*stride);
    }

    void plan(const Selection* selected, int n, bool keep_active = false) {
        float decay = std::exp2(-float(n)/32.f);
        for (float& f : frequency) f *= decay;
        for (int j = 0; j < n*Top; ++j) frequency[selected[j].id] += 1.f;
        std::array<bool, Experts> active{};
        for (int j = 0; j < n*Top; ++j) active[selected[j].id] = true;
        std::array<int, Experts> order;
        std::iota(order.begin(), order.end(), 0);
        std::nth_element(order.begin(), order.begin()+capacity, order.end(), [&](int a, int b) {
            // A decode entry can also be needed by the next prompt. Evicting
            // it now would fetch that same matrix again later in this batch.
            if (keep_active) {
                const bool ka = ready[a] && active[a], kb = ready[b] && active[b];
                if (ka != kb) return ka;
            }
            if (frequency[a] != frequency[b]) return frequency[a] > frequency[b];
            return ready[a] && !ready[b];
        });
        for (int j = capacity; j < Experts; ++j) {
            int id = order[j];
            if (ready[id]) free.push_back(ready[id]);
            ready[id] = nullptr;
        }
        for (int j = 0; j < capacity; ++j) {
            int id = order[j];
            if (!ready[id] && active[id]) {
                fill[id] = free.back();
                free.pop_back();
            }
        }
    }
};

// Read-only GGUF mappings cannot be registered on every CUDA host.
// Keep a pinned copy of each nonresident matrix bank for both streams.
struct MxPin {
    std::vector<Byte*> ranges;
    size_t allocated = 0;
    ~MxPin() {
        for (auto* p : ranges) cudaFreeHost(p);
    }
    // On Linux the file cache can be charged to the same container as
    // page-locked allocations. Keep a reserve before each additional bank.
    static bool room(size_t size, bool* known = nullptr) {
        if (known) *known = false;
#ifdef __linux__
        constexpr size_t reserve = size_t(8) << 30;
        std::string key;
        size_t value;
        std::ifstream mem("/proc/meminfo");
        while (mem >> key >> value) {
            if (key == "MemAvailable:") {
                if (value*1024 < size + reserve) return false;
                if (known) *known = true;
                break;
            }
            std::getline(mem, key);
        }
        for (bool v1 : {true,false}) {
            const std::string path = v1 ? "/sys/fs/cgroup/memory/" : "/sys/fs/cgroup/";
            size_t limit, used;
            if (!(std::ifstream(path+(v1 ? "memory.limit_in_bytes" : "memory.max")) >> limit) ||
                !(std::ifstream(path+(v1 ? "memory.usage_in_bytes" : "memory.current")) >> used)) continue;
            std::ifstream stats(path+"memory.stat");
            while (stats >> key >> value) {
                if (key == (v1 ? "total_inactive_file" : "inactive_file")) {
                    used -= std::min(value, used);
                    break;
                }
            }
            if (used >= limit || limit-used < size + reserve) return false;
        }
#elif defined(_WIN32)
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (!GlobalMemoryStatusEx(&status) || status.ullAvailPhys < size + (size_t(8)<<30)) return false;
        if (known) *known = true;
#endif
        return true;
    }

    Byte* allocate(size_t size, size_t offset, size_t alignment) {
        Byte* ptr = nullptr;
        check(cudaMallocHost(&ptr, size+alignment));
        ranges.push_back(ptr);
        allocated += size+alignment;
        return ptr + (offset - reinterpret_cast<uintptr_t>(ptr)) % alignment;
    }
};

struct ExpertBank {
    int type = 0;
    size_t stride = 0;
    const Byte* host = nullptr;
    size_t shard = 0;
    const Byte* resident = nullptr;
    std::unique_ptr<ExpertCache> cache, retired;
};

#include "nemochonk_cpu.cuh"

struct Connection {
    const float *read = nullptr, *write = nullptr, *norm = nullptr;
    const half* mix = nullptr;
};

struct Layer {
    Connection attn, ffn;
    Matrix q, k, v, out, gate, alpha, beta;
    const float *conv = nullptr, *decay = nullptr, *dt = nullptr, *scale = nullptr;
    float *state = nullptr, *history = nullptr, *keys = nullptr, *values = nullptr;
    float *states = nullptr, *histories = nullptr;
    Matrix idx_k, idx_q, idx_proj;
    const float *idx_kn = nullptr, *idx_kb = nullptr, *idx_qn = nullptr, *idx_qb = nullptr;
    float* idx_keys = nullptr;
    Matrix up, down, compress, expand;
    ExpertBank up_experts, down_experts;
    const float *router = nullptr, *shortcut = nullptr;
    std::array<float, Experts> bias{};
    const float *pre_norm = nullptr, *routed_norm = nullptr;
};

class Nano final : public strata::poly::NemoChonk {
    strata::GgufModel model;
    const strata::GgufFile& file;
    const int context_limit;
    float *index_query = nullptr, *index_weights = nullptr;
    int32_t* selected = nullptr;
    const int capacity;
    const int depth;
    const bool staged;
    MxPin pinned;
    Device gpu;
    struct MxBlas {
        void* handle = nullptr;
        ~MxBlas() { strata::poly::blas_destroy(handle); }
    } mx_blas;
    bool pinned_decode = false;
    bool mx_prefill = false, wide_prefill = false, stream_mx = false;
    bool stream_iq = false;
    bool idle_iq = false, retired_upload = false;
    struct ModelRange { const Byte* data; size_t bytes; };
    std::vector<ModelRange> uploaded_sources;
    size_t iq_bytes = 0;
    Pick* mx_route = nullptr;
    std::vector<Pick> mx_picks;
    size_t mx_bytes = 0, mx_rows = 0, mx_unique = 0;
#ifdef STRATA_POLY_HAVE_CPU_IQ8
    std::unique_ptr<ColdPool> cpu;
    int* route_invalid = nullptr;
    long long resident_routes = 0;
#endif
    bool decoding = false, tensor_cores = false, iq_prefill = false;
    long long grouped = 0, eligible = 0;
#ifdef _WIN32
    struct ReadAhead {
        std::atomic<bool> stop{false};
        std::thread worker;
        ~ReadAhead() {
            stop.store(true);
            if (worker.joinable()) worker.join();
        }
    } read_ahead;
#endif
    std::unique_ptr<draft::TensorFold> drafter;
    cudaStream_t stream = gpu.stream;
    std::array<Layer, Layers> layers{};
    Matrix head;
    Embedding embedding{};
    const float *read_head = nullptr, *norm_head = nullptr;
    float *streams, *x, *skip, *qkv, *gated, *alpha, *beta, *update, *shared;
    float *scores, *latent, *hidden, *expert_out, *device_logits;
    std::vector<float> host_logits;
    std::unique_ptr<GpuPicks> picks;
    Byte *quant, *mx_act = nullptr;
    size_t stage_bytes = 0;
    float *output_streams;
    std::vector<float> probabilities;
    // A copy may start after the previous product has consumed that device
    // slot. The CPU can refill its host buffer as soon as the DMA finishes.
    struct CopyStream {
        cudaStream_t handle = nullptr;
        ~CopyStream() {
            if (handle) {
                cudaStreamSynchronize(handle);
                cudaStreamDestroy(handle);
            }
        }
    };
    struct Upload {
        Byte *ptr = nullptr, *device = nullptr;
        cudaEvent_t done = nullptr, consumed = nullptr;
        ~Upload() {
            if (done) {
                cudaEventSynchronize(done);
                cudaEventDestroy(done);
            }
            if (consumed) cudaEventDestroy(consumed);
            if (ptr) cudaFreeHost(ptr);
        }
    };
    Upload uploads[2];
    Upload early;
    int early_slots = 0;
    int retired_early_slots = 0;
    size_t max_stride = 0;
    const ExpertBank* early_bank = nullptr;
    std::array<Byte*, Experts> early_weights{};
    CopyStream copies;
    int next_upload = 0;
    float expert_scale = 0;

    const strata::MetaValue& meta(const std::string& key) const {
        auto p = file.get("nemochonk." + key);
        require(p != nullptr, "missing nemochonk." + key);
        return *p;
    }

    void validate() {
        auto arch = file.get("general.architecture");
        require(arch && arch->s == "nemochonk", "expected a NemoChonk GGUF");
        const auto* eos_id = file.get("tokenizer.ggml.eos_token_id");
        const auto* pre = file.get("tokenizer.ggml.pre");
        require(eos_id && eos_id->u == eos && pre && pre->s == "tekken-num3", "unsupported Nano tokenizer");
        auto expect = [&](const char* key, int value) {
            require(meta(key).num() == value, std::string("unsupported nemochonk.") + key);
        };
        expect("block_count", Layers);
        expect("embedding_length", D);
        expect("vocab_size", Vocab);
        expect("hyper_connection.count", 3);
        expect("attention.head_count", 16);
        expect("attention.key_length", 256);
        expect("attention.value_length", 256);
        expect("ssm.group_count", Groups);
        expect("ssm.time_step_rank", Groups);
        expect("ssm.state_size", Key);
        expect("ssm.inner_size", Inner);
        expect("ssm.conv_kernel", 4);
        expect("expert_count", Experts);
        expect("expert_used_count", Top);
        expect("expert_shared_count", 1);
        expect("expert_weights_norm", 1);
        expect("expert_gating_func", 2);
        expect("moe_latent_size", Latent);
        expert_scale = float(meta("expert_weights_scale").num());
        require(std::isfinite(expert_scale) && expert_scale > 0 && meta("router_bias_space").s == "score",
                "unsupported routing");
        require(meta("attention.indexer.top_k").num() >= Context && meta("context_length").num() >= context_limit &&
                float(meta("attention.layer_norm_rms_epsilon").num()) == Eps &&
                !file.get("nemochonk.ssm.decay_min") && !file.get("nemochonk.nextn_predict_layers"),
                "unsupported attention, decay or draft configuration");
        if (context_limit > Context) {
            expect("attention.indexer.top_k", Context);
            expect("attention.indexer.head_count", IndexHeads);
            expect("attention.indexer.key_length", IndexDim);
            require(float(meta("attention.layer_norm_epsilon").num()) == IndexEps, "unsupported indexer epsilon");
        }
        for (auto key : {"attention.head_count_kv", "feed_forward_length", "expert_feed_forward_length"}) {
            auto& field = meta(key);
            require((field.elem == strata::MetaType::I32 || field.elem == strata::MetaType::U32) && field.items.size() == Layers,
                    std::string("invalid layer array: ") + key);
        }
    }

    struct TensorView {
        int type;
        size_t bytes;
        const Byte* data;
        size_t shard;
    };
    TensorView tensor(const std::string& name, int a, int b, int c, int type) const {
        size_t shard = 0;
        auto t = model.find(name, &shard);
        require(t != nullptr, "missing " + name);
        auto dim = [&](size_t i) { return i < t->shape.size() ? t->shape[i] : uint64_t(1); };
        require(dim(0) == a && dim(1) == b && dim(2) == c && dim(3) == 1 &&
                (type < 0 || t->type == type) && model.in_bounds(*t, shard),
                "bad shape, type or payload for " + name);
        return {int(t->type), strata::tensor_payload_bytes(*t), model.shard(shard).tensor_data(*t), shard};
    }
    const float* vector_f32(const std::string& name, int a, int b = 1) {
        auto t = tensor(name, a, b, 1, 0);
        return gpu.alloc<float>(size_t(a)*b, t.data);
    }
    Matrix matrix(const std::string& name, int in, int out) {
        auto t = tensor(name, in, out, 1, -1);
        require(t.type == 8 || t.type == 12 || t.type == 14, "expected Q8_0, Q4_K or Q6_K in " + name);
        if (!gpu.sizing && strata::poly::memory_auto()) uploaded_sources.push_back({t.data, t.bytes});
        return {in, out, gpu.alloc<Byte>(t.bytes, t.data), t.type};
    }
    ExpertBank bank(const std::string& name, int in, int out) {
        auto t = tensor(name, in, out, Experts, -1);
        require(t.type == 12 || t.type == 14 || t.type == 16 || t.type == 17 || t.type == 21 || t.type == 22 || t.type == 39,
                "expected Q4_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S or MXFP4 experts in " + name);
        return {t.type, t.bytes / Experts, t.data, t.shard};
    }

    void load(int i) {
        Layer& l = layers[i];
        std::string prefix = "blk." + std::to_string(i) + ".";
        auto connection = [&](std::string kind) {
            std::string hc = prefix + "hc_" + kind;
            auto mix = tensor(hc + "_mix.weight", 3, 3, 1, 1);
            return Connection{vector_f32(hc + "_read.weight", 3), vector_f32(hc + "_write.weight", 3),
                              vector_f32(prefix + kind + "_norm.weight", D), gpu.alloc<half>(9, mix.data)};
        };
        l.attn = connection("attn");
        auto kv = meta("attention.head_count_kv").items[i].u;
        require(kv <= 1, "invalid KV head count");
        l.q = matrix(prefix + "attn_q.weight", D, kv ? 4096 : D);
        l.k = matrix(prefix + "attn_k.weight", D, kv ? 256 : Steps*D);
        l.v = matrix(prefix + "attn_v.weight", D, kv ? 256 : Steps*Inner);
        l.out = matrix(prefix + "attn_output.weight", kv ? 4096 : Inner, D);
        if (kv) {
            l.keys = gpu.alloc<float>(size_t(context_limit)*256);
            l.values = gpu.alloc<float>(size_t(context_limit)*256);
            if (context_limit > Context) {
                const auto idx = prefix + "indexer.";
                l.idx_k = matrix(idx + "attn_k.weight", D, IndexDim);
                l.idx_q = matrix(idx + "attn_q_b.weight", D, IndexHeads*IndexDim);
                l.idx_proj = matrix(idx + "proj.weight", D, IndexHeads);
                l.idx_kn = vector_f32(idx + "k_norm.weight", IndexDim);
                l.idx_kb = vector_f32(idx + "k_norm.bias", IndexDim);
                l.idx_qn = vector_f32(idx + "q_norm.weight", D);
                l.idx_qb = vector_f32(idx + "q_norm.bias", D);
                l.idx_keys = gpu.alloc<float>(size_t(context_limit)*IndexDim);
            }
        } else {
            l.gate = matrix(prefix + "attn_gate.weight", D, Inner);
            l.alpha = matrix(prefix + "ssm_alpha.weight", D, Groups);
            l.beta = matrix(prefix + "ssm_beta.weight", D, Groups*Steps);
            l.conv = vector_f32(prefix + "ssm_conv1d.weight", 4, Channels);
            l.decay = vector_f32(prefix + "ssm_a.weight", Groups);
            l.dt = vector_f32(prefix + "ssm_dt.bias", Groups);
            l.scale = vector_f32(prefix + "ssm_norm.weight", Inner);
            l.history = gpu.alloc<float>(3*Channels);
            l.state = gpu.alloc<float>(Inner*Key);
            if (depth) {
                l.states = gpu.alloc<float>(depth*Inner*Key);
                l.histories = gpu.alloc<float>(depth*3*Channels);
            }
        }
        auto dense = meta("feed_forward_length").items[i].u;
        auto expert = meta("expert_feed_forward_length").items[i].u;
        if (!dense && !expert) return;
        require((dense == 12288 && !expert) || (!dense && expert == Wide), "invalid feed-forward widths");
        l.ffn = connection("ffn");
        if (dense) {
            l.up = matrix(prefix + "ffn_up.weight", D, 12288);
            l.down = matrix(prefix + "ffn_down.weight", 12288, D);
            return;
        }
        l.shortcut = vector_f32(prefix + "hc_moe_read.weight", 3);
        l.pre_norm = vector_f32(prefix + "ffn_pre_exp_norm.weight", D);
        l.router = vector_f32(prefix + "ffn_gate_inp.weight", D, Experts);
        auto bias = tensor(prefix + "exp_probs_b.bias", Experts, 1, 1, 0);
        std::memcpy(l.bias.data(), bias.data, sizeof(float)*Experts);
        l.compress = matrix(prefix + "ffn_latent_down.weight", D, Latent);
        l.expand = matrix(prefix + "ffn_latent_up.weight", Latent, D);
        l.routed_norm = vector_f32(prefix + "ffn_routed_norm.weight", Latent);
        l.up_experts = bank(prefix + "ffn_up_exps.weight", Latent, Wide);
        l.down_experts = bank(prefix + "ffn_down_exps.weight", Wide, Latent);
        l.up = matrix(prefix + "ffn_up_shexp.weight", D, Wide);
        l.down = matrix(prefix + "ffn_down_shexp.weight", Wide, D);
    }

    void load_packed(int i) {
        // Count using the same GGUF shapes and optional KV/lookup branches.
        // No device work or page registration occurs during this pass.
        gpu.sizing = true;
        gpu.layout = {};
        load(i);
        gpu.sizing = false;
        gpu.layer_bytes = gpu.layout.used;
        gpu.layout = {};
        if (gpu.layer_bytes <= gpu.available)
            gpu.layer_base = gpu.allocate_bytes(gpu.layer_bytes, true);
        load(i); // Fall back to individual tensors if the block did not fit.
        require(!gpu.layer_base || gpu.layout.used == gpu.layer_bytes, "Nano fixed layout changed");
        gpu.layer_base = nullptr;
    }

    bool can_drop_cache() const {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        // A CPU miss changes the arithmetic backend. GPU-only misses just
        // stage the very same quantized rows from bank.host.
        if (cpu) return false;
#endif
        return true;
    }

    void place_experts(bool cache, bool async_load) {
        for (const auto& l : layers)
            max_stride = std::max({max_stride, l.up_experts.stride, l.down_experts.stride});
        require(max_stride > 0, "no routed layers");
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        if (cpu && cpu->adaptive) cpu->allocate_staging(max_stride);
#endif
        stage_bytes = (capacity == 1 && !staged ? Top : kMmvqSlotsMax)*max_stride;
        uploads[0].device = gpu.alloc<Byte>(stage_bytes);
        if (capacity > 1 || staged) uploads[1].device = gpu.alloc<Byte>(stage_bytes);
        // On Windows a large upload out of the mapped view can keep most of
        // the GPU weights in the process working set as well. If the file
        // exceeds available RAM, read resident banks into a reusable buffer.
        // Leave the untouched expert ranges mapped for demand paging.
        std::ifstream reader;
        std::vector<char> buffer;
        constexpr size_t ChunkBytes = 8 << 20;
        // Each stream has its own file position. Pending reads join before
        // their pinned buffers or file handles are released, even on failure.
        struct ReadSlot {
            std::ifstream source;
            Upload buffer;
            std::future<void> pending;
        };
        constexpr size_t ReadBytes = 4 << 20;
        std::array<ReadSlot, 8> ring;
#ifdef _WIN32
        uint64_t model_bytes = 0;
        for (size_t s = 0; s < model.size(); ++s) model_bytes += model.shard(s).file_size();
        MEMORYSTATUSEX memory{};
        memory.dwLength = sizeof(memory);
        if (!GlobalMemoryStatusEx(&memory) || memory.ullAvailPhys < model_bytes) {
            reader.open(file.path(), std::ios::binary);
            require(reader.is_open(), "cannot open Nano expert stream");
            if (async_load) {
                for (auto& slot : ring) {
                    slot.source.open(file.path(), std::ios::binary);
                    require(slot.source.is_open(), "cannot open parallel Nano expert stream");
                    check(cudaEventCreateWithFlags(&slot.buffer.done, cudaEventDisableTiming));
                    check(cudaMallocHost(&slot.buffer.ptr, ReadBytes));
                }
                std::fprintf(stderr, "NemoChonk: parallel expert upload (8 x 4 MiB)\n");
            } else {
                buffer.resize(ChunkBytes);
                std::fprintf(stderr, "NemoChonk: buffered expert upload (8 MiB)\n");
            }
        }
#endif
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        if (cpu && cpu->adaptive) cpu->demand_paged = reader.is_open();
#endif
        size_t reader_shard = 0;
        size_t cached = 0, mapped = 0;
        // Limit extra mapped data on low-RAM machines. Use whole banks for
        // the rest, preserving the existing buffered upload and VRAM floor.
        size_t pool = cache ? std::min(gpu.available, size_t(2048) << 20) : 0;
        // Spread the same VRAM over all layers so each keeps its hot experts.
        if ((stream_mx || stream_iq) && pool) {
            size_t total = 0;
            for (const auto& layer : layers)
                total += (layer.up_experts.stride + layer.down_experts.stride)*Experts;
            // Keep the original whole-bank placement on RAM-constrained hosts.
            // With room for at least four fifths of the IQ banks, keep full
            // layers on the GPU so decode can route them without a CPU fence.
            const bool mostly_resident = stream_iq && gpu.available >= total * 4/5;
            if (!mostly_resident && total > gpu.available && MxPin::room(total)) pool = gpu.available;
        }
        // With longer KV caches, leave enough room for whole resident
        // MXFP4 banks to keep the host allocation within pin_mx's budget.
        if (mx_prefill && pool && context_limit > Context) {
            size_t total = 0, bank_size = 0;
            for (const auto& layer : layers)
                for (auto bank : {&layer.up_experts, &layer.down_experts}) {
                    total += bank->stride * Experts;
                    bank_size = std::max(bank_size, bank->stride * Experts);
                }
            if (bank_size) {
                size_t host = (size_t(24) << 30) / bank_size * bank_size;
                size_t need = total > host ? total-host : 0;
                pool = std::min(pool, gpu.available > need ? gpu.available-need : 0);
            }
        }
        for (auto& l : layers) {
            for (auto bank : {&l.up_experts, &l.down_experts}) {
                size_t bytes = bank->stride * Experts;
                if (!bytes) continue;
                if (bytes <= gpu.available - pool) {
                    const auto& src = model.shard(bank->shard);
                    // Each bank drains its outstanding reads before the next
                    // one can switch the buffered readers to another shard.
                    if (reader.is_open() && reader_shard != bank->shard) {
                        auto reopen = [&](std::ifstream& handle) {
                            handle.close();
                            handle.open(src.path(), std::ios::binary);
                            require(handle.is_open(), "cannot open Nano expert shard");
                        };
                        reopen(reader);
                        if (async_load) for (auto& slot : ring) reopen(slot.source);
                        reader_shard = bank->shard;
                    }
                    if (!reader.is_open()) {
                        bank->resident = gpu.alloc<Byte>(bytes, bank->host);
                        if (idle_iq && strata::poly::memory_auto()) uploaded_sources.push_back({bank->host, bytes});
                    } else if (async_load) {
                        Byte* dst = gpu.alloc<Byte>(bytes);
                        const auto base = bank->host - src.mapped_base();
                        auto issue = [&](ReadSlot& slot, size_t offset) {
                            if (offset >= bytes) return;
                            check(cudaEventSynchronize(slot.buffer.done));
                            const size_t n = std::min(ReadBytes, bytes-offset);
                            slot.pending = std::async(std::launch::async, [&slot, base, offset, n] {
                                slot.source.seekg(base + offset);
                                if (!slot.source.read(reinterpret_cast<char*>(slot.buffer.ptr), n))
                                    throw std::runtime_error("short parallel read of Nano expert weights");
                            });
                        };
                        for (size_t i = 0; i < ring.size(); ++i) issue(ring[i], i*ReadBytes);
                        for (size_t offset = 0; offset < bytes; offset += ReadBytes) {
                            auto& slot = ring[offset/ReadBytes % ring.size()];
                            slot.pending.get();
                            size_t n = std::min(ReadBytes, bytes-offset);
                            check(cudaMemcpyAsync(dst + offset, slot.buffer.ptr, n, cudaMemcpyHostToDevice, stream));
                            check(cudaEventRecord(slot.buffer.done, stream));
                            // Refill the previous slot while this transfer is in flight.
                            if (offset >= ReadBytes) {
                                size_t next = offset + (ring.size()-1)*ReadBytes;
                                issue(ring[next/ReadBytes % ring.size()], next);
                            }
                        }
                        bank->resident = dst;
                    } else {
                        Byte* dst = gpu.alloc<Byte>(bytes);
                        reader.seekg(bank->host - src.mapped_base());
                        for (size_t offset = 0; offset < bytes; offset += ChunkBytes) {
                            size_t n = std::min(ChunkBytes, bytes - offset);
                            if (!reader.read(buffer.data(), n))
                                throw std::runtime_error("short read of Nano expert weights");
                            check(cudaMemcpyAsync(dst + offset, buffer.data(), n, cudaMemcpyHostToDevice, stream));
                            check(cudaStreamSynchronize(stream));
                        }
                        bank->resident = dst;
                    }
                    cached += bytes;
                } else mapped += bytes;
            }
        }
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        if (cpu && cpu->adaptive && std::any_of(layers.begin(), layers.end(), [](const Layer& l) {
                return l.up_experts.resident && l.down_experts.resident;
            })) {
            require(stage_bytes >= sizeof(ResidentRoute), "insufficient resident route scratch");
            route_invalid = gpu.alloc<int>(1);
        }
#endif
        // Trade a small share of the optional cache for weights that
        // can travel concurrently with attention and shared projections.
        if (mx_prefill && pool && mapped && capacity >= 32) {
            early_slots = std::min({160, 12 + capacity/12, int(pool / 4 / max_stride)});
            if (early_slots) {
                early.device = gpu.alloc<Byte>(early_slots * max_stride);
                check(cudaEventCreateWithFlags(&early.done, cudaEventDisableTiming));
            }
        }
        if (stream_mx && pool && mapped && capacity >= 1024) {
            // Spend at most 128 MiB of the optional cache on earlier H2D.
            early_slots = int(std::min(pool/8, size_t(128)<<20)/max_stride);
            if (early_slots) early.device = gpu.alloc<Byte>(early_slots * max_stride);
        }
        if (pool && mapped) {
            size_t room = gpu.available;
            const bool manage_iq = gpu.iq_budget && strata::poly::memory_auto();
            if (manage_iq) {
                // CUDA modules, allocation rounding and other applications can
                // consume VRAM while the fixed tensors are loading. Price the
                // optional cache last, before any CPU/GPU route can depend on it.
                size_t free = 0, total = 0;
                check(cudaMemGetInfo(&free, &total));
                iq_memory_room(free);
                room = strata::poly::nano_auto::cache_room(room, free, Device::Reserve);
            }
            constexpr size_t reserve = size_t(32) << 20;
            int slots = room > reserve ?
                int(std::min<size_t>(Experts-1, (room-reserve)*Experts/mapped)) : 0;
            // A CPU miss changes the arithmetic backend, so these caches stay
            // fixed for the life of the worker. Share one allocation to avoid
            // paying driver rounding on every bank. Reclaimable banks must
            // keep their own allocation for release() and restore().
            Byte* slice = nullptr;
            if (manage_iq && !can_drop_cache()) {
                while (slots) {
                    slice = gpu.alloc<Byte>((mapped/Experts)*slots, nullptr, true);
                    if (slice) break;
                    slots /= 2;
                }
            }
            if (slots) {
                for (auto& l : layers)
                    for (auto bank : {&l.up_experts, &l.down_experts}) {
                        if (!bank->stride || bank->resident) continue;
                        const size_t bytes = bank->stride * slots;
                        Byte* base = slice ? slice : gpu.alloc<Byte>(bytes);
                        bank->cache = std::make_unique<ExpertCache>(base, bank->stride, slots);
                        if (slice) slice += bytes;
                    }
                std::fprintf(stderr, "Nano expert cache: %d slots per mapped bank (%zu MiB)\n",
                             slots, (mapped/Experts*slots) >> 20);
            }
        }
        check(cudaStreamSynchronize(stream));
        std::fprintf(stderr, "NemoChonk CUDA: expert weights %zu MiB resident, %zu MiB mapped\n",
                     cached >> 20, mapped >> 20);
#ifdef _WIN32
        // With no resident banks, page in the mapped file in layer order
        // during the first request. The worker only owns immutable ranges.
        static constexpr size_t Reserve = size_t(4) << 30;
        if (async_load && mapped && !reader.is_open() && GlobalMemoryStatusEx(&memory)
            && memory.ullAvailPhys >= mapped + Reserve) {
            std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
            for (const auto& layer : layers)
                for (const auto* bank : {&layer.up_experts, &layer.down_experts}) {
                    if (bank->resident || !bank->stride) continue;
                    size_t bytes = bank->stride * Experts;
                    constexpr size_t Step = size_t(64) << 20;
                    for (size_t off = 0; off < bytes; off += Step)
                        ranges.push_back({const_cast<Byte*>(bank->host + off), std::min(Step, bytes-off)});
                }
            read_ahead.worker = std::thread([this, ranges] {
                MEMORYSTATUSEX status{};
                status.dwLength = sizeof(status);
                size_t prefetched = 0;
                for (auto range : ranges) {
                    if (read_ahead.stop.load() || !GlobalMemoryStatusEx(&status)
                        || status.ullAvailPhys < Reserve + range.NumberOfBytes) break;
                    if (!PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0)) break;
                    prefetched += range.NumberOfBytes;
                }
                std::fprintf(stderr, "Nano mapped prefetch submitted: %zu MiB\n", prefetched >> 20);
            });
        }
#endif
    }

    void pin_mx() {
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr, nano_mx_tc<Latent>));
        require(attr.binaryVersion >= 80 && attr.ptxVersion >= 80, "--mx-prefill requires an SM80+ CUDA build");
        size_t bytes = 0;
        std::vector<ExpertBank*> banks;
        for (auto& layer : layers) {
            for (auto* bank : {&layer.up_experts, &layer.down_experts}) {
                if (!bank->stride) continue;
                require(bank->type == 39, "--mx-prefill requires MXFP4 experts");
                if (bank->resident) continue;
                bytes += bank->stride * Experts;
                banks.push_back(bank);
            }
        }
        require(bytes <= (size_t(24) << 30), "--mx-prefill exceeds 24 GiB pinned memory budget");
        pinned.ranges.reserve(banks.size());
        // Read into the pinned destination instead of faulting another
        // full copy of the cold banks into the mapped working set.
        size_t pinned_bytes = 0;
        strata::poly::DirectIoReader reader;
        size_t shard = model.size();
        for (auto* bank : banks) {
            const auto& file = model.shard(bank->shard);
            size_t len = bank->stride * Experts;
            if (!MxPin::room(len + (1 << 20))) break;
            std::string err;
            if (shard != bank->shard) {
                reader.close();
                if (!reader.open(file.path(), err, 8, true)) throw std::runtime_error(err);
                shard = bank->shard;
            }
            size_t off = bank->host - file.mapped_base();
            Byte* dst = pinned.allocate(len, off, reader.alignment());
            if (!reader.read_at(off, dst, len, err)) throw std::runtime_error(err);
            bank->host = dst;
            pinned_bytes += len;
        }
        if (pinned_bytes < bytes) std::fprintf(stderr, "Nano MX: %zu MiB remain mapped for RAM reserve\n",
                                               (bytes-pinned_bytes) >> 20);
        check(cudaStreamCreateWithFlags(&copies.handle, cudaStreamNonBlocking));
        for (auto& u : uploads) {
            check(cudaEventCreateWithFlags(&u.done, cudaEventDisableTiming));
            check(cudaEventCreateWithFlags(&u.consumed, cudaEventDisableTiming));
        }
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        // Only the fully pinned MX path can transfer a miss directly without
        // blocking the submitter or borrowing the CPU workers for staging.
        if (strata::poly::nano_auto::stream_mx() && cpu && cpu->fused &&
            !cpu->adaptive && !cpu->limit && !depth && early.done &&
            bytes && pinned_bytes == bytes && uploads[1].device) {
            static_assert(kMmvqSlotsMax >= 2*Top);
            pinned_decode = true;
            cpu->direct = uploads[1].device;
            cpu->transfer = copies.handle;
            cpu->transferred = uploads[1].done;
            route_invalid = gpu.alloc<int>(1);
            std::fprintf(stderr, "Nano MX decode: direct uploads from pinned banks\n");
        }
#endif
        std::fprintf(stderr, "Nano MX: %zu MiB pinned, batch=%d\n", pinned_bytes >> 20, capacity);
    }

    bool packed_dense(int cols, int n) const {
        static_assert(2*12288 <= Top*Wide);
        return iq_prefill && !decoding && n >= 32 && n % 16 == 0 &&
               (cols == D || cols == Wide || cols == 12288 || cols == Latent || cols == Inner);
    }

    void dense_input(const float* src, int cols, int n) {
        native_quantize_q8_1(src, quant, n*cols, 1, stream);
        if (packed_dense(cols, n)) {
            auto* pack = quant + n*native_q8_1_bytes(cols);
            pack_dense<<<n*cols/2048,256,0,stream>>>(reinterpret_cast<const block_q8_1*>(quant),
                reinterpret_cast<int2*>(pack), reinterpret_cast<float*>(pack+n*cols), cols/32);
        }
        if (!decoding && mx_act && n >= 32) {
            const int ld = q8gemm::act_scale_ld(n);
            nano_unpack<<<(ld*cols/4+255)/256,256,0,stream>>>(
                reinterpret_cast<const block_q8_1*>(quant), reinterpret_cast<int*>(mx_act),
                q8gemm::act_scales(mx_act,n,cols), n, cols/32, ld);
        }
    }

    void multiply(const Matrix& w, float* dst, int n) {
        if (packed_dense(w.in, n) && w.type == 8 && w.out % 16 == 0) {
            auto* pack = quant + n*native_q8_1_bytes(w.in);
            auto* code = reinterpret_cast<const int2*>(pack);
            auto* scale = reinterpret_cast<const float*>(pack+n*w.in);
            const dim3 grid(n/16,w.out/16);
            if (w.in == D) dense_16<D><<<grid,256,0,stream>>>(w.data, code, scale, dst, w.out);
            else if (w.in == Wide) dense_16<Wide><<<grid,256,0,stream>>>(w.data, code, scale, dst, w.out);
            else if (w.in == Latent) dense_16<Latent><<<grid,256,0,stream>>>(w.data, code, scale, dst, w.out);
            else if (w.in == Inner) dense_16<Inner><<<grid,256,0,stream>>>(w.data, code, scale, dst, w.out);
            else dense_16<12288><<<grid,256,0,stream>>>(w.data, code, scale, dst, w.out);
            check(cudaGetLastError());
            return;
        }
        // One masked MMA launch replaces the complete eight-row Q8_0
        // groups. Keep the native layout for tails and small batches.
        if (wide_prefill && !decoding && n >= 32 && n % 8 == 0 && w.type == 8 &&
            strata::poly::wide_mmvq::run(w.type, w.data, quant, dst, w.in, w.out, n, stream)) return;
        if (!decoding && mx_act && n >= 32 && w.type == 8 &&
            q8gemm::gemm_q8_0(w.data, w.out, w.in, mx_act, n, dst, w.out, q8gemm::Epilogue::Store, stream)) return;
        for (int t = 0; t < n; t += 8)
            project_quantized(w, quant + t*native_q8_1_bytes(w.in), dst + t*w.out, std::min(n-t, 8), stream);
    }

    void project(const Matrix& w, const float* src, float* dst, int n = 1) {
        dense_input(src, w.in, n);
        multiply(w, dst, n);
    }

    // A single token's input projections all read quant before any of their
    // outputs are consumed. The indexer's query uses a different normalized x.
    bool merge_projections(const Layer& l, int pos) {
        NativeMmvqMany m{};
        auto add = [&](const Matrix& w, float* dst) {
            if (w.type != 8 || w.in != D) return false;
            const int i = m.count++;
            m.w[i] = w.data;
            m.x_q8_1[i] = quant;
            m.y[i] = dst;
            m.n_out[i] = w.out;
            return true;
        };
        if (!add(l.q, qkv)) return false;
        if (l.keys) {
            if (!add(l.k, l.keys + size_t(pos)*256) || !add(l.v, l.values + size_t(pos)*256)) return false;
            if (l.idx_keys && (!add(l.idx_k, l.idx_keys + size_t(pos)*IndexDim) ||
                               (pos >= Context && !add(l.idx_proj, index_weights)))) return false;
        } else {
            if (!add(l.k, qkv + D) || !add(l.v, qkv + D*(Steps+1)) ||
                !add(l.gate, gated) || !add(l.alpha, alpha) || !add(l.beta, beta)) return false;
        }
        // Only launch when every matrix uses the same per-row reduction
        // as its standalone kernel. Otherwise the caller runs all of them.
        if (!native_mmvq_many_fits(8, m, D)) return false;
        native_mmvq_many(8, m, D, stream);
        return true;
    }

    // Q, K, V and the indexer's K and head weights use the same quantized x.
    // Reuse the routed FFN scratch for scores and temporary GEMM products.
    template<bool Tree>
    void index(const Layer& l, int pos, int n, VerifyPaths paths, bool merged) {
        float* keys = l.idx_keys + size_t(pos)*IndexDim;
        if (!merged) multiply(l.idx_k, keys, n);
        index_norm<IndexDim><<<n,128,0,stream>>>(keys, l.idx_kn, l.idx_kb, keys);
        const int stride = pos+n;
        if (stride <= Context) return;
        if (!merged) multiply(l.idx_proj, index_weights, n);
        index_norm<D><<<n,256,0,stream>>>(x, l.idx_qn, l.idx_qb, shared);
        project(l.idx_q, shared, index_query, n);
        // Tile queries only. Every row still sees its entire causal prefix.
        // Selection runs on the same stream before the next tile reuses hidden.
        const int tile = strata::poly::nano_auto::score_rows(capacity,context_limit,depth,stride);
        const size_t work = size_t(capacity)*Top*native_q8_1_bytes(Wide)/sizeof(float);
        for (int first = 0; first < n; first += tile) {
            const int count = std::min(tile,n-first);
            auto* q = index_query + first*IndexHeads*IndexDim;
            auto* w = index_weights + first*IndexHeads;
            if (mx_blas.handle && n >= 32 && work >= size_t(stride)*IndexHeads) {
                strata::poly::idx_score_batch(mx_blas.handle, q, w, l.idx_keys, hidden,
                    stride, IndexDim, IndexHeads, 1, pos+first, count, reinterpret_cast<float*>(quant),
                    work, stream);
            } else {
                strata::poly::idx_score(q, w, l.idx_keys, hidden, stride,
                                        IndexDim, IndexHeads, 1, pos+first, count, stream);
            }
            if constexpr (Tree) {
                // n <= depth+1, so a verification tree always fits a single tile.
                index_paths<<<1,n,0,stream>>>(hidden, stride, pos, paths);
                for (int t = 0; t < n; ++t)
                    strata::poly::dsv4_select(hidden+size_t(t)*stride, stride, selected+t*Context, Context, Context,
                                              1, pos+paths.length[t]-1, 1, stream);
            } else {
                strata::poly::dsv4_select(hidden, stride, selected+first*Context, Context, Context,
                                          1, pos+first, count, stream);
            }
        }
    }

    template<bool Tree, bool Sparse>
    void mqa(const Layer& l, int pos, int n, VerifyPaths paths) {
        const auto* indices = Sparse ? selected : nullptr;
        if (!Tree && n == 1) {
            // The indexer is finished with the routed FFN scratch.
            static_assert(Top*Wide >= 16*Context);
            const int keys = Sparse ? Context : pos+1;
            decode_scores<<<dim3((keys+7)/8,4),256,0,stream>>>(qkv, l.keys, keys, hidden, indices);
            decode_values<Sparse><<<dim3(16,4),256,0,stream>>>(hidden, l.values, keys, gated, indices);
        } else if (!Tree && n >= 32) {
            // Enough rows to keep the GPU busy with four heads per block.
            attention<false,Sparse,4><<<dim3(4,n),256,0,stream>>>(qkv, l.keys, l.values, pos, gated, paths, indices);
        } else {
            attention<Tree,Sparse,1><<<dim3(16,n),256,0,stream>>>(qkv, l.keys, l.values, pos, gated, paths, indices);
        }
    }

    template<bool Tree>
    void attend(const Layer& l, int pos, int n, bool save, VerifyPaths paths) {
        dense_input(x, D, n);
        const bool merged = n == 1 && merge_projections(l, pos);
        if (l.keys) {
            if (!merged) {
                multiply(l.q, qkv, n);
                multiply(l.k, l.keys + size_t(pos)*256, n);
                multiply(l.v, l.values + size_t(pos)*256, n);
            }
            if (l.idx_keys) index<Tree>(l, pos, n, paths, merged);
            if (pos+n > Context) {
                mqa<Tree,true>(l, pos, n, paths);
            } else if (mx_blas.handle && !decoding && !Tree && n >= 128) {
                // All heads share K/V. The routed FFN scratch can hold
                // [n,16,pos+n] attention scores during this projection.
                static_assert(Top*Wide >= 16*Context);
                auto blas = static_cast<cublasHandle_t>(mx_blas.handle);
                const float scale = 1.f/16, zero = 0, one = 1;
                // Limit the score matrix to each query tile's visible
                // prefix. The kernel masks the remaining triangle.
                for (int first = 0; first < n; first += 256) {
                    const int count = std::min(n-first, 256);
                    const int keys = pos+first+count;
                    require(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, keys, count*16, 256, &scale,
                                        l.keys, 256, qkv + first*4096, 256, &zero, hidden, keys)
                                == CUBLAS_STATUS_SUCCESS, "Nano attention scores failed");
                    mx_softmax<<<count*16,256,0,stream>>>(hidden, keys, pos+first);
                    require(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, 256, count*16, keys, &one,
                                        l.values, 256, hidden, keys, &zero, gated + first*4096, 256)
                                == CUBLAS_STATUS_SUCCESS, "Nano attention values failed");
                }
            } else {
                mqa<Tree,false>(l, pos, n, paths);
            }
        } else {
            const bool parallel = (mx_prefill || iq_prefill) && !decoding && !Tree && !save && n >= 32;
            // Projections have contiguous columns. Interleave Q/K/V by token
            // for the temporal convolution, which owns one channel per thread.
            if (!merged) {
                if (n == 1) {
                    multiply(l.q, qkv, n);
                    multiply(l.k, qkv + D, n);
                    multiply(l.v, qkv + D*(Steps+1), n);
                } else {
                    multiply(l.q, hidden, n);
                    multiply(l.k, hidden + n*D, n);
                    multiply(l.v, hidden + n*D*(Steps+1), n);
                    if (!parallel) interleave<<<dim3(Channels/256,n),256,0,stream>>>(hidden, qkv);
                }
                multiply(l.gate, gated, n);
                multiply(l.alpha, alpha, n);
                multiply(l.beta, beta, n);
            }
            if (parallel) {
                mx_convolve<<<dim3(Channels/256,n),256,0,stream>>>(hidden, qkv, l.history, l.conv, n);
                mx_history<<<Channels/256,256,0,stream>>>(hidden, l.history, n);
            } else {
                convolve<Tree><<<Channels/256,256,0,stream>>>(qkv, l.history, l.conv, n,
                                                           save ? l.histories : nullptr, paths);
            }
            normalize_keys<<<dim3(Groups*(1+Steps),n),Key,0,stream>>>(qkv);
            if (parallel) {
                mx_coefficients<<<(n*Groups+255)/256,256,0,stream>>>(alpha, beta, l.decay, l.dt, n);
                if (iq_prefill) mx_delta<true><<<Inner/4,dim3(32,4),0,stream>>>(l.state, qkv, alpha, beta, gated, n);
                else mx_delta<false><<<Inner/4,dim3(32,4),0,stream>>>(l.state, qkv, alpha, beta, gated, n);
            } else
                delta<Tree><<<Inner,Key,0,stream>>>(l.state, qkv, alpha, beta, l.decay, l.dt, gated, n,
                                                       save ? l.states : nullptr, paths);
            norm_groups<<<dim3(Groups,n),Value,0,stream>>>(gated, l.scale);
        }
        project(l.out, gated, update, n);
    }

    // select_experts has synchronized the previous layer. The next
    // layer needs its first cold projection only after the dense work.
    void start_mx_uploads(const Layer& layer, int n) {
        early_bank = nullptr;
        if (!early_slots || n < 32) return;
        const auto& bank = layer.up_experts.resident ? layer.down_experts : layer.up_experts;
        if (bank.resident) return;
        std::array<bool, Experts> active{};
        for (int j = 0; j < n*Top; ++j) active[mx_picks[j].id] = true;
        early_weights.fill(nullptr);
        const int limit = std::min(early_slots, 12 + n/12);
        int slots = 0;
        for (int id = 0; id < Experts && slots < limit; ++id) {
            if (!active[id] || (bank.cache && bank.cache->ready[id])) continue;
            auto* dst = early.device + slots++ * bank.stride;
            check(cudaMemcpyAsync(dst, bank.host + id*bank.stride, bank.stride,
                                  cudaMemcpyHostToDevice, copies.handle));
            early_weights[id] = dst;
            mx_bytes += bank.stride;
        }
        if (slots) {
            check(cudaEventRecord(early.done, copies.handle));
            early_bank = &bank;
        }
    }

    // Bound a transfer by distinct matrices, not tokens. Two device
    // buffers alternate so the copy engine can run ahead of computation.
    void mx_experts(const ExpertBank& bank, const Selection* selected, int n, bool down) {
        const int in = down ? Wide : Latent, out = down ? Latent : Wide;
        auto* cache = bank.cache.get();
        if (cache) {
            cache->plan(selected, n, pinned_decode);
            // A long prompt should not dominate the decode ranking.
            if (pinned_decode && n > 32)
                for (float& f : cache->frequency) f *= 32.f/n;
        }
        quantize_q8_1_rows(down ? hidden : latent, down ? n*Top : n, in, quant, stream);
        if (early_bank == &bank) check(cudaStreamWaitEvent(stream, early.done, 0));
        const Byte* matrix[Experts];
        mx_rows += n*Top;
        for (int first = 0; first < n*Top; ) {
            int stop = first, cold = 0;
            auto& u = uploads[next_upload];
            while (stop < n*Top && cold < 12) {
                const int id = selected[stop].id;
                ++mx_unique;
                const size_t offset = id * bank.stride;
                if (bank.resident) matrix[id] = bank.resident + offset;
                else if (cache && cache->ready[id]) matrix[id] = cache->ready[id];
                else if (early_bank == &bank && early_weights[id]) matrix[id] = early_weights[id];
                else {
                    if (!cold) check(cudaStreamWaitEvent(copies.handle, u.consumed, 0));
                    Byte* dst = u.device + cold++ * bank.stride;
                    check(cudaMemcpyAsync(dst, bank.host+offset, bank.stride, cudaMemcpyHostToDevice, copies.handle));
                    matrix[id] = dst;
                    mx_bytes += bank.stride;
                }
                do { ++stop; } while (stop < n*Top && selected[stop].id == id);
            }
            if (cold) {
                check(cudaEventRecord(u.done, copies.handle));
                check(cudaStreamWaitEvent(stream, u.done, 0));
            }
            for (int at = first; at < stop; ) {
                MxTiles tiles{};
                int count = 0;
                while (at < stop && count < MxTiles::Count) {
                    const int id = selected[at].id;
                    auto& tile = tiles.tiles[count++];
                    tile.w = reinterpret_cast<const block_mxfp4*>(matrix[id]);
                    do {
                        tile.row[tile.cols++] = uint16_t(selected[at++].row);
                    } while (at < stop && selected[at].id == id && tile.cols < 16);
                    if (cache && cache->fill[id]) {
                        Byte* dst = cache->fill[id];
                        check(cudaMemcpyAsync(dst, matrix[id], bank.stride, cudaMemcpyDeviceToDevice, stream));
                        cache->ready[id] = dst;
                        cache->fill[id] = nullptr;
                    }
                }
                const auto* xq = reinterpret_cast<const block_q8_1*>(quant);
                dim3 grid(out/16, count), block(32,4);
                if (down) nano_mx_tc<Wide><<<grid,block,0,stream>>>(tiles, xq, expert_out);
                else nano_mx_tc<Latent><<<grid,block,0,stream>>>(tiles, xq, hidden);
                check(cudaGetLastError());
            }
            if (cold) {
                check(cudaEventRecord(u.consumed, stream));
                next_upload ^= 1;
            }
            first = stop;
        }
    }

    // During attention and the shared FFN, the routed output buffer and
    // the tail of the Q8 workspace are idle. Both can hold up weights
    // through the up projection. Down only reuses them in stream order.
    void prefetch_up(const ExpertBank& bank, int n, int device) {
        check(cudaSetDevice(device));
        std::array<bool, Experts> active{};
        for (int j = 0; j < n*Top; ++j) active[mx_picks[j].id] = true;
        const size_t a = size_t(capacity)*Top*Latent*sizeof(float)/bank.stride;
        const size_t first = capacity*native_q8_1_bytes(12288);
        const size_t b = (capacity*Top*native_q8_1_bytes(Wide) - first)/bank.stride;
        size_t used = 0;
        early_weights.fill(nullptr);
        for (int id = 0; id < Experts && used < a+b+early_slots; ++id) {
            if (!active[id] || (bank.cache && bank.cache->ready[id])) continue;
            auto* dst = used < a ? reinterpret_cast<Byte*>(expert_out) + used*bank.stride :
                        used < a+b ? quant + first + (used-a)*bank.stride :
                                     early.device + (used-a-b)*bank.stride;
            check(cudaMemcpyAsync(dst, bank.host + id*bank.stride, bank.stride,
                                  cudaMemcpyHostToDevice, copies.handle));
            early_weights[id] = dst;
            ++used;
        }
        check(cudaEventRecord(early.done, copies.handle));
        early_bank = &bank;
        mx_bytes += used*bank.stride;
    }

    // The host buffer is free once its previous DMA finishes. The device
    // buffer must also wait for the previous product to finish reading it.
    void upload_cold(Upload& u, const Byte* const* source, int cold, size_t stride) {
        if (!copies.handle) check(cudaStreamCreateWithFlags(&copies.handle, cudaStreamNonBlocking));
        if (!u.ptr) {
            if (!u.done) check(cudaEventCreateWithFlags(&u.done, cudaEventDisableTiming));
            if (!u.consumed) check(cudaEventCreateWithFlags(&u.consumed, cudaEventDisableTiming));
            check(cudaHostAlloc(&u.ptr, stage_bytes, cudaHostAllocWriteCombined));
        }
        check(cudaEventSynchronize(u.done));
        auto copy = [&](int i) {
            const size_t size = stride / 4;
            std::memcpy(u.ptr + i*size, source[i/4] + (i%4)*size, size);
        };
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        if (cpu) cpu->workers.run(4*cold, copy);
        else
#endif
            for (int i = 0; i < 4*cold; ++i) copy(i);
        check(cudaStreamWaitEvent(copies.handle, u.consumed, 0));
        check(cudaMemcpyAsync(u.device, u.ptr, cold*stride, cudaMemcpyHostToDevice, copies.handle));
        check(cudaEventRecord(u.done, copies.handle));
        check(cudaStreamWaitEvent(stream, u.done, 0));
    }

    // Batch transfers by distinct expert, independently of the 32-row
    // MMVQ launch bound. Each repeated matrix stays valid through its last
    // product. The two existing upload buffers alternate in stream order.
    void stream_experts(const ExpertBank& bank, const Selection* selected, int n, bool down) {
        const int in = down ? Wide : Latent, out = down ? Latent : Wide;
        auto* cache = bank.cache.get();
        // Consume all hits before reassigning their slots. The next ranking
        // can evict an expert that the current request still needs.
        std::array<Byte*, Experts> hit{};
        if (cache) {
            hit = cache->ready;
            cache->plan(selected, n);
        }
        // Cap prompt history at the same effective 32-token window used in decode.
        if (cache && n > 32)
            for (float& f : cache->frequency) f *= 32.f/n;
        quantize_q8_1_rows(down ? hidden : latent, down ? n*Top : n, in, quant, stream);
        const Byte* matrix[Experts];
        auto launch = [&](int first, int stop, bool cached) {
            for (int at = first; at < stop; ) {
                StreamTiles tiles{};
                int count = 0;
                while (at < stop && count < StreamTiles::Count) {
                    const int id = selected[at].id;
                    if (bool(hit[id]) != cached) {
                        do { ++at; } while (at < stop && selected[at].id == id);
                        continue;
                    }
                    auto& tile = tiles.tiles[count++];
                    tile.w = reinterpret_cast<const block_mxfp4*>(cached ? hit[id] : matrix[id]);
                    do {
                        tile.row[tile.cols++] = uint16_t(selected[at++].row);
                    } while (at < stop && selected[at].id == id && tile.cols < 4);
                    if (!cached && cache && cache->fill[id]) {
                        auto* dst = cache->fill[id];
                        check(cudaMemcpyAsync(dst, matrix[id], bank.stride, cudaMemcpyDeviceToDevice, stream));
                        cache->ready[id] = dst;
                        cache->fill[id] = nullptr;
                    }
                }
                if (!count) break;
                const auto* xq = reinterpret_cast<const block_q8_1*>(quant);
                dim3 grid(out/4, count);
                if (down) mx_stream_mmvq<Wide><<<grid,dim3(32,4),0,stream>>>(tiles, xq, expert_out);
                else mx_stream_mmvq<Latent><<<grid,dim3(32,2),0,stream>>>(tiles, xq, hidden);
                check(cudaGetLastError());
            }
        };
        if (cache) launch(0, n*Top, true);
        if (early_bank == &bank) check(cudaStreamWaitEvent(stream, early.done, 0));
        for (int first = 0; first < n*Top; ) {
            int stop = first, cold = 0;
            auto& u = uploads[next_upload];
            constexpr int Limit = kMmvqSlotsMax;
            const Byte* source[Limit];
            while (stop < n*Top && cold < Limit) {
                const int id = selected[stop].id;
                if (hit[id]) { /* already computed */ }
                else if (early_bank == &bank && early_weights[id]) matrix[id] = early_weights[id];
                else {
                    matrix[id] = u.device + cold*bank.stride;
                    source[cold++] = bank.host + id*bank.stride;
                }
                do { ++stop; } while (stop < n*Top && selected[stop].id == id);
            }
            if (cold) {
                upload_cold(u, source, cold, bank.stride);
                mx_bytes += cold*bank.stride;
            }
            launch(first, stop, false);
            if (cold) {
                check(cudaEventRecord(u.consumed, stream));
                next_upload ^= 1;
            }
            first = stop;
        }
    }

#ifdef STRATA_POLY_HAVE_CPU_IQ8
    // Warm the cache from decode traffic too. Both projections use the same
    // ranking. The CPU stages its existing tiles while they are still hot.
    void stream_decode(const Layer& l, const Selection* jobs, int n) {
        const auto& up = l.up_experts;
        const auto& down = l.down_experts;
        auto& u = uploads[next_upload];
        int id = -1;
        if (n == 1 && up.cache && down.cache && u.ptr && !cpu->adaptive && !cpu->limit) {
            auto& rank = up.cache->frequency;
            for (float& f : rank) f *= 0.96875f;
            // Require repeated demand before spending bandwidth on promotion.
            float best = 2.25f;
            for (int j = 0; j < Top; ++j) {
                int e = jobs[j].id;
                if (++rank[e] > best && !up.cache->ready[e] && !down.cache->ready[e]) {
                    best = rank[e];
                    id = e;
                }
            }
            down.cache->frequency = rank;
            if (id >= 0) {
                auto status = cudaEventQuery(u.done);
                if (status == cudaErrorNotReady) id = -1;
                else check(status);
            }
        }
        cpu->promote_id = id;
        cpu->promote_buffer = u.ptr;
        cpu->evaluate(up, down, jobs, n, quant, hidden, expert_out, uploads[0].device);
        cpu->promote_id = -1;
        if (id < 0) return;
        for (auto* bank : {&up, &down}) {
            if (auto* dst = ColdPool::promote(*bank->cache, id, jobs)) {
                auto* src = u.ptr + (bank == &down ? bank->stride : 0);
                check(cudaMemcpyAsync(dst, src, bank->stride, cudaMemcpyHostToDevice, copies.handle));
                ++cpu->uploaded;
            }
        }
        check(cudaEventRecord(u.done, copies.handle));
        next_upload ^= 1;
    }
#endif

    // Fill each launch with complete 8-row groups. Gather shorter tails
    // separately so one small tail cannot force a mostly empty MMVQ launch.
    void iq_products(const ExpertBank& bank, const Selection* jobs, int rows, const Byte* const* matrix,
                     bool down, int n) {
        const int in = down ? Wide : Latent, out = down ? Latent : Wide;
        if (iq_prefill && n >= 32) {
            if (!down) batched_iq<Latent>(bank.resident, matrix, quant, hidden, jobs, rows, stream);
            else if (bank.type == 21) batched_iq<Wide,block_iq3_s>(bank.resident, matrix, quant, expert_out, jobs, rows, stream);
            else batched_iq<Wide>(bank.resident, matrix, quant, expert_out, jobs, rows, stream);
            grouped += rows;
            eligible += rows;
            return;
        }
        static_assert(kMmvqSlotsMax % 8 == 0);
        MmvqSlots full{}, tail{};
        int used = 0, left = 0;
        const bool group = bank.type == 22 && n >= 32;
        auto flush = [&](MmvqSlots& slots, int& count) {
            if (group) {
                grouped += grouped_iq2s(slots, count, in, out, stream);
                eligible += count;
            } else require(native_mmvq_slots(bank.type, slots, count, in, out, stream), "unsupported IQ product");
            count = 0;
        };
        auto add = [&](MmvqSlots& slots, int& count, const Selection& item) {
            slots.w[count] = matrix ? matrix[item.id] : bank.resident + item.id*bank.stride;
            slots.x[count] = quant + (down ? item.row : item.row/Top)*native_q8_1_bytes(in);
            slots.y[count] = (down ? expert_out : hidden) + item.row*out;
            if (++count == kMmvqSlotsMax) flush(slots, count);
        };
        for (int j = 0; j < rows; ) {
            int end = j+1;
            while (end < rows && jobs[end].id == jobs[j].id) ++end;
            while (end-j >= 8) for (int t = 0; t < 8; ++t) add(full, used, jobs[j++]);
            if (left && left+end-j > kMmvqSlotsMax) flush(tail, left);
            while (j < end) add(tail, left, jobs[j++]);
        }
        if (used) flush(full, used);
        if (left) flush(tail, left);
    }

    // A transfer covers distinct matrices, not MMVQ rows. An expert can
    // span several launches before the consumed event releases its slot.
    void iq_experts(const ExpertBank& bank, const Selection* selected, int n, bool down) {
        auto* cache = bank.cache.get();
        if (cache) cache->plan(selected, n);
        const Byte* matrix[Experts];
        for (int first = 0; first < n*Top; ) {
            int stop = first, cold = 0;
            auto& u = uploads[next_upload];
            constexpr int Limit = kMmvqSlotsMax;
            int ids[Limit];
            while (stop < n*Top && cold < Limit) {
                const int id = selected[stop].id;
                if (cache && cache->ready[id]) matrix[id] = cache->ready[id];
                else {
                    matrix[id] = u.device + cold*bank.stride;
                    ids[cold++] = id;
                }
                do { ++stop; } while (stop < n*Top && selected[stop].id == id);
            }
            if (cold) {
                const Byte* source[Limit];
                for (int j = 0; j < cold; ++j) source[j] = bank.host + ids[j]*bank.stride;
                upload_cold(u, source, cold, bank.stride);
                iq_bytes += cold*bank.stride;
            }
            // All rows for an uploaded expert share its weight pointer.
            // Fill the cache once, irrespective of how many launches use it.
            if (cache)
                for (int j = 0; j < cold; ++j) {
                    const int id = ids[j];
                    if (auto* dst = cache->fill[id]) {
                        check(cudaMemcpyAsync(dst, matrix[id], bank.stride, cudaMemcpyDeviceToDevice, stream));
                        cache->ready[id] = dst;
                        cache->fill[id] = nullptr;
                    }
                }
            iq_products(bank, selected+first, stop-first, matrix, down, n);
            if (cold) {
                check(cudaEventRecord(u.consumed, stream));
                if (!retired_upload) next_upload ^= 1;
            }
            first = stop;
        }
    }

    // Sorted selections for the same expert share a weight pointer. Keep
    // activation and result row indices in the original token/top-k order.
    void experts(const ExpertBank& bank, const Selection* selected, int n, bool down) {
        const int in = down ? Wide : Latent, out = down ? Latent : Wide;
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        if (cpu && decoding && !bank.resident &&
            (bank.type == 12 || bank.type == 14 || bank.type == 22 || bank.type == 21 || bank.type == 39)) {
            cpu->split(bank, selected, n, down, down ? hidden : latent, quant,
                       down ? expert_out : hidden, uploads[0].device);
            return;
        }
#endif
        if (mx_prefill && !decoding && n > 1) {
            mx_experts(bank, selected, n, down);
            return;
        }
        if (stream_mx && !bank.resident && !decoding && n > 1) {
            stream_experts(bank, selected, n, down);
            return;
        }
        if (stream_iq && !decoding && n > 1) {
            quantize_q8_1_rows(down ? hidden : latent, down ? n*Top : n, in, quant, stream);
            if (bank.resident) iq_products(bank, selected, n*Top, nullptr, down, n);
            else iq_experts(bank, selected, n, down);
            return;
        }
        const bool group = tensor_cores && !decoding && n >= 32 && bank.type == 22;
        auto* cache = bank.cache.get();
        if (cache) cache->plan(selected, n);
        quantize_q8_1_rows(down ? hidden : latent, down ? n*Top : n, in, quant, stream);
        if (iq_prefill && !decoding && n >= 32 && bank.resident) {
            iq_products(bank, selected, n*Top, nullptr, down, n);
            return;
        }
        for (int start = 0; start < n*Top; ) {
            int count = std::min(n*Top - start, kMmvqSlotsMax);
            // Do not split runs of a repeated expert unless a single run
            // exceeds the kernel's slot count.
            if ((!bank.resident || group) && start + count < n*Top) {
                int end = count;
                while (end && selected[start+end-1].id == selected[start+count].id) --end;
                if (end) count = end;
            }
            Upload* upload = nullptr;
            if (!bank.resident && (n > 1 || staged)) {
                if (!copies.handle) check(cudaStreamCreateWithFlags(&copies.handle, cudaStreamNonBlocking));
                upload = &uploads[next_upload];
                if (!retired_upload) next_upload ^= 1;
                if (!upload->ptr) {
                    if (!upload->done) {
                        check(cudaEventCreateWithFlags(&upload->done, cudaEventDisableTiming));
                        check(cudaEventCreateWithFlags(&upload->consumed, cudaEventDisableTiming));
                    }
                    check(cudaMallocHost(&upload->ptr, stage_bytes));
                }
                check(cudaEventSynchronize(upload->done));
            }
            Byte* stage = upload ? upload->device : uploads[0].device;
            MmvqSlots slots{};
            size_t bytes = 0;
            for (int j = 0; j < count; ++j) {
                const auto& item = selected[start+j];
                size_t offset = item.id * bank.stride;
                if (bank.resident) slots.w[j] = bank.resident + offset;
                else if (cache && cache->ready[item.id]) slots.w[j] = cache->ready[item.id];
                else if (j && item.id == selected[start+j-1].id) slots.w[j] = slots.w[j-1];
                else {
                    slots.w[j] = stage + bytes;
                    if (upload) std::memcpy(upload->ptr + bytes, bank.host + offset, bank.stride);
                    else check(cudaMemcpyAsync(stage + bytes, bank.host + offset, bank.stride,
                                               cudaMemcpyHostToDevice, stream));
                    bytes += bank.stride;
                }
                slots.x[j] = quant + (down ? item.row : item.row/Top)*native_q8_1_bytes(in);
                slots.y[j] = (down ? expert_out : hidden) + item.row*out;
            }
            if (upload && bytes) {
                check(cudaStreamWaitEvent(copies.handle, upload->consumed, 0));
                check(cudaMemcpyAsync(stage, upload->ptr, bytes, cudaMemcpyHostToDevice, copies.handle));
                check(cudaEventRecord(upload->done, copies.handle));
                check(cudaStreamWaitEvent(stream, upload->done, 0));
            }
            if (group) {
                grouped += grouped_iq2s(slots, count, in, out, stream);
                eligible += count;
            } else require(native_mmvq_slots(bank.type, slots, count, in, out, stream), "unsupported expert product");
            // The product and cache fills run on the same stream. A subsequent
            // launch may use the new pointer only after this copy is queued.
            if (cache) {
                for (int j = 0; j < count; ++j) {
                    int id = selected[start+j].id;
                    if (!cache->fill[id]) continue;
                    check(cudaMemcpyAsync(cache->fill[id], slots.w[j], bank.stride, cudaMemcpyDeviceToDevice, stream));
                    cache->ready[id] = cache->fill[id];
                    cache->fill[id] = nullptr;
                }
            }
            if (upload && bytes) check(cudaEventRecord(upload->consumed, stream));
            start += count;
        }
    }

    void select_experts(const Layer& l, int n) {
        // Bias affects selection only. The mixture uses the original sigmoid.
        if (mx_prefill && !decoding && n > 1) {
            const float one = 1.f, zero = 0.f;
            require(cublasSgemm(static_cast<cublasHandle_t>(mx_blas.handle), CUBLAS_OP_T, CUBLAS_OP_N,
                                Experts, n, D, &one, l.router, D, skip, D, &zero, scores, Experts)
                        == CUBLAS_STATUS_SUCCESS, "Nano expert router failed");
            MxBias bias;
            std::memcpy(bias.value, l.bias.data(), sizeof(bias.value));
            mx_select<true><<<n,32,0,stream>>>(scores, bias, mx_route);
            check(cudaMemcpyAsync(mx_picks.data(), mx_route, n*Top*sizeof(Pick), cudaMemcpyDeviceToHost, stream));
        } else if ((stream_mx || stream_iq || iq_prefill) && !decoding && n > 1) {
            if (iq_prefill && n >= 32 && n % 8 == 0)
                route_eight<<<dim3(Experts/2,n/8),256,0,stream>>>(skip, l.router, scores);
            else route<<<dim3(Experts,n),256,0,stream>>>(skip, l.router, scores);
            MxBias bias;
            std::memcpy(bias.value, l.bias.data(), sizeof(bias.value));
            mx_select<false><<<n,32,0,stream>>>(scores, bias, mx_route);
            check(cudaMemcpyAsync(mx_picks.data(), mx_route, n*Top*sizeof(Pick), cudaMemcpyDeviceToHost, stream));
        } else {
            route<<<dim3(Experts,n),256,0,stream>>>(skip, l.router, scores);
            check(cudaMemcpyAsync(probabilities.data(), scores, n*Experts*sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        check(cudaStreamSynchronize(stream));
        if (mx_prefill && !decoding && n > 1) start_mx_uploads(l, n);
    }

    bool fuse_layer(const Layer& l) const {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        const int up = l.up_experts.type, down = l.down_experts.type;
        return cpu && cpu->fused && decoding &&
               ((up == 22 && (down == 22 || down == 21)) || (up == 39 && down == 39) ||
                (up == 12 && (down == 12 || down == 14))) &&
               (!l.up_experts.resident || !l.down_experts.resident);
#else
        return false;
#endif
    }

    template<int N> void moe(const Layer& l, int n) {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        if ((stream_mx || stream_iq || pinned_decode) && fuse_layer(l)) {
            cpu->finish_prepare(n, probabilities.data(), early.done);
            // Attention and the shared FFN reused quant, but not latent.
            quantize_q8_1_rows(latent, n, Latent, quant, stream);
        } else
#endif
        {
            project(l.compress, skip, latent, n);
#ifdef STRATA_POLY_HAVE_CPU_IQ8
            if (fuse_layer(l))
                cpu->prepare(latent, skip, l.router, n, quant, uploads[0].device, probabilities.data());
#endif
        }
        std::array<Selection, N*Top> selected;
        // Keep the by-value CUDA arguments below 4 KiB even for long prompts.
        constexpr int Chunk = N < 64 ? N : 64;
        Weights<Chunk> weights[(N+Chunk-1)/Chunk]{};
        if ((mx_prefill || stream_mx || stream_iq || iq_prefill) && !decoding && n > 1) {
            // Counting sort by expert in linear time. Keep the token and
            // original rank together so the mixture order is unchanged.
            std::array<int, Experts+1> offsets{};
            for (int t = 0; t < n; ++t) {
                const auto* picks = mx_picks.data() + t*Top;
                float sum = 0;
                for (int j = 0; j < Top; ++j) {
                    if (!std::isfinite(picks[j].score)) throw std::runtime_error("non-finite expert score");
                    ++offsets[picks[j].id+1];
                    sum += picks[j].score;
                }
                for (int j = 0; j < Top; ++j)
                    weights[t/Chunk].p[t%Chunk][j] = expert_scale*picks[j].score / std::max(sum, 6.103515625e-5f);
            }
            std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
            for (int i = 0; i < n*Top; ++i) {
                int id = mx_picks[i].id;
                selected[offsets[id]++] = {id, i};
            }
        } else {
            for (int t = 0; t < n; ++t) {
                const float* p = probabilities.data() + t*Experts;
                std::array<int, Experts> ids;
                std::iota(ids.begin(), ids.end(), 0);
                for (int i = 0; i < Experts; ++i)
                    if (!std::isfinite(p[i] + l.bias[i])) throw std::runtime_error("non-finite expert score");
                std::partial_sort(ids.begin(), ids.begin()+Top, ids.end(), [&](int a, int b) {
                    float x = p[a] + l.bias[a], y = p[b] + l.bias[b];
                    return x == y ? a < b : x > y;
                });
                float sum = 0;
                for (int j = 0; j < Top; ++j) sum += p[ids[j]];
                for (int j = 0; j < Top; ++j) {
                    weights[t/Chunk].p[t%Chunk][j] = expert_scale * p[ids[j]] / std::max(sum, 6.103515625e-5f);
                    selected[t*Top+j] = {ids[j], t*Top+j};
                }
            }
            if (n > 1 && (!l.up_experts.resident || !l.down_experts.resident ||
                          (tensor_cores && !decoding && n >= 32)))
                std::sort(selected.begin(), selected.begin()+n*Top,
                          [](Selection a, Selection b) { return a.id < b.id; });
        }
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        if (fuse_layer(l)) {
            if (stream_mx) stream_decode(l, selected.data(), n);
            else cpu->evaluate(l.up_experts, l.down_experts, selected.data(), n, quant,
                          hidden, expert_out, uploads[0].device);
        } else
#endif
        {
            experts(l.up_experts, selected.data(), n, false);
            activate<<<n*Top*Wide/256,256,0,stream>>>(hidden);
            experts(l.down_experts, selected.data(), n, true);
        }
        for (int t = 0; t < n; t += Chunk)
            combine<Chunk><<<std::min(n-t, Chunk),Latent,0,stream>>>(
                expert_out + t*Top*Latent, weights[t/Chunk], l.routed_norm, latent + t*Latent);
        project(l.expand, latent, update, n);
    }

#ifdef STRATA_POLY_HAVE_CPU_IQ8
    void resident_moe(const Layer& l) {
        ++resident_routes;
        auto& up = l.up_experts;
        auto& down = l.down_experts;
        auto* task = reinterpret_cast<ResidentRoute*>(uploads[0].device);
        ResidentBias bias;
        std::memcpy(bias.value, l.bias.data(), sizeof(bias.value));
        route<<<Experts,256,0,stream>>>(skip, l.router, scores);
        select_resident<<<1,32,0,stream>>>(scores, bias, expert_scale, up.resident, up.stride,
                                           down.resident, down.stride, task, route_invalid);
        project(l.compress, skip, latent);
        quantize_q8_1_rows(latent, 1, Latent, quant, stream);
        MmvqIds a{task->up, task->slot, 0, quant, native_q8_1_bytes(Latent), Top, hidden, Wide};
        require(native_mmvq_ids(up.type, a, Top, Latent, Wide, stream), "unsupported resident up");
        activate<<<Top*Wide/256,256,0,stream>>>(hidden);
        quantize_q8_1_rows(hidden, Top, Wide, quant, stream);
        MmvqIds b{task->down, task->slot, 0, quant, native_q8_1_bytes(Wide), 1, expert_out, Latent};
        require(native_mmvq_ids(down.type, b, Top, Wide, Latent, stream), "unsupported resident down");
        combine_resident<<<1,Latent,0,stream>>>(expert_out, task, l.routed_norm, latent);
        project(l.expand, latent, update);
    }
#endif

    void forward(const int* ids, int pos, int n, bool save = false, const VerifyPaths* paths = nullptr) {
        const size_t row = embedding.stride;
        for (int t = 0; t < n; ++t) {
            require(ids[t] >= 0 && ids[t] < Vocab, "token out of range");
            check(cudaMemcpyAsync(quant + t*row, embedding.data + ids[t]*row, row, cudaMemcpyHostToDevice, stream));
        }
        iq_dequant_f32(embedding.type, quant, n*D, x, stream);
        start_streams<<<dim3(D/256,n),256,0,stream>>>(streams, x);
        for (const auto& l : layers) {
            const auto& a = l.attn;
            read_norm<<<n,NormThreads,0,stream>>>(streams, a.read, a.norm, x);
            if (l.shortcut) read_norm<<<n,NormThreads,0,stream>>>(streams, l.shortcut, l.pre_norm, skip);
            // The shortcut depends only on the input streams. Get the routes
            // early so host sorting and the first DMA can overlap attention.
            bool on_device = false;
#ifdef STRATA_POLY_HAVE_CPU_IQ8
            // Launch the shortcut first. Waiting for its event lets cold
            // experts run on CPU while the GPU finishes attention and FFN.
            if ((stream_mx || stream_iq || pinned_decode) && l.shortcut && fuse_layer(l)) {
                project(l.compress, skip, latent, n);
                cpu->prepare(latent, skip, l.router, n, quant, uploads[0].device, probabilities.data(), early.done);
            }
            on_device = route_invalid && decoding && n == 1 && !save &&
                        l.up_experts.resident && l.down_experts.resident;
#endif
            if (l.shortcut && !on_device && (n > 1 || staged) && !fuse_layer(l)) select_experts(l, n);
            std::future<void> prefetch;
            if (stream_mx && l.shortcut && !decoding) {
                early_bank = nullptr;
                if (n >= 256 && !l.up_experts.resident) {
                    int device;
                    check(cudaGetDevice(&device));
                    if (!copies.handle) check(cudaStreamCreateWithFlags(&copies.handle, cudaStreamNonBlocking));
                    prefetch = std::async(std::launch::async, [this, &l, n, device] {
                        prefetch_up(l.up_experts, n, device);
                    });
                }
            }
            if (paths) attend<true>(l, pos, n, save, *paths);
            else attend<false>(l, pos, n, save, {});
            write_streams<<<dim3(D/256,n),256,0,stream>>>(streams, a.mix, a.write, update, nullptr);
            const auto& f = l.ffn;
            if (f.read) {
                read_norm<<<n,NormThreads,0,stream>>>(streams, f.read, f.norm, x);
                project(l.up, x, hidden, n);
                activate<<<n*l.up.out/256,256,0,stream>>>(hidden);
                project(l.down, hidden, shared, n);
                if (l.shortcut) {
                    if (prefetch.valid()) prefetch.get();
#ifdef STRATA_POLY_HAVE_CPU_IQ8
                    if (on_device) resident_moe(l);
                    else
#endif
                    if (n == 1) {
                        if (!staged && !fuse_layer(l)) select_experts(l, n);
                        moe<1>(l, n);
                    } else if (n <= 64) moe<64>(l, n);
                    else if (n <= 256) moe<256>(l, n);
                    else if (n <= Batch) moe<Batch>(l, n);
                    else moe<StreamBatch>(l, n);
                }
                write_streams<<<dim3(D/256,n),256,0,stream>>>(streams, f.mix, f.write, shared, l.shortcut ? update : nullptr);
            }
            if (drafter) {
                int layer = int(&l - layers.data());
                for (int k = 0; k < draft::Taps; ++k)
                    if (layer == draft::LayersTapped[k])
                        draft::capture<<<dim3(D/256,n),256,0,stream>>>(streams, read_head, drafter->features, k);
            }
        }
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        // Do not charge sampling or time between requests to the last routed layer.
        if (cpu && (cpu->adaptive || pinned_decode)) cpu->balance.cancel();
#endif
        // A promoted weight is first consumed by a later forward pass.
        if (stream_mx && decoding && copies.handle)
            for (auto& u : uploads) if (u.done) check(cudaStreamWaitEvent(stream, u.done, 0));
        output_streams = streams + (n-1)*3*D;
        check(cudaGetLastError());
    }

public:
    Nano(const std::string& path, int batch, int lookahead, const std::string& draft_path, bool stage_decode, bool cache, CpuOptions opts, PrefillOptions options)
        : model(strata::gguf_split_paths(path)), file(model.meta()), context_limit(options.context_length), capacity(batch), depth(lookahead), staged(stage_decode), gpu(options.working_set_limit), host_logits(Vocab) {
        require(depth >= 0 && depth <= max_depth && depth < batch, "bad Nano lookahead");
        require(batch >= 1 && batch <= StreamBatch, "bad Nano batch capacity");
        require(context_limit >= 2 && context_limit <= max_context, "bad Nano context length");
        mx_prefill = options.mx_prefill;
        validate();
        const auto emb = tensor("token_embd.weight", D, Vocab, 1, -1);
        require(emb.type == 8 || emb.type == 12, "expected Q8_0 or Q4_K embedding");
        embedding = {emb.data, emb.bytes / Vocab, emb.type};
        head = matrix("output.weight", D, Vocab);
        norm_head = vector_f32("output_norm.weight", D);
        read_head = vector_f32("hc_head_read.weight", 3);
        const bool pack = options.auto_iq && gpu.iq_budget && opts.threads &&
                          !options.deterministic && strata::poly::memory_auto();
        for (int i = 0; i < Layers; ++i) {
            if (pack) load_packed(i);
            else load(i);
        }
        stream_mx = !mx_prefill && !depth && draft_path.empty() && strata::poly::nano_auto::stream_mx() &&
            std::all_of(layers.begin(), layers.end(), [](const Layer& l) {
                return !l.shortcut || (l.up_experts.type == 39 && l.down_experts.type == 39);
            });
        const bool iq_banks = std::all_of(layers.begin(), layers.end(), [](const Layer& l) {
            return !l.shortcut || (l.up_experts.type == 22 &&
                (l.down_experts.type == 22 || l.down_experts.type == 21));
        });
        // A deterministic offload can stream every miss without a hot cache or CPU workers.
        // Auto can keep the implicit lookup verifier: its rows run after
        // decoding becomes true. No external draft state is staged here.
        const bool automatic_iq = options.auto_iq && batch > 256 && draft_path.empty();
        stream_iq = (cache || opts.threads || options.deterministic) && batch > 256 &&
            !mx_prefill && draft_path.empty() && options.iq2s_tc && iq_banks &&
            (automatic_iq || (!depth && strata::poly::nano_auto::stream_iq()));
        // Lookup verification uses the ordinary IQ upload events, including
        // multi-row checks. It does not own or retain a pointer to slot one.
        idle_iq = iq_banks && !mx_prefill && !stream_mx &&
                  draft_path.empty() && !opts.adaptive;
        require(batch <= Batch || stream_mx, "bad Nano batch capacity");
        const bool iq_requested = options.iq2s_tc &&
            (automatic_iq || strata::poly::nano_auto::iq_prefill_enabled());
        require(batch <= 256 || mx_prefill || stream_mx || stream_iq || (iq_requested && !depth && draft_path.empty()),
                "batches over 256 require MX prefill or IQ/MX streaming");
        streams = gpu.alloc<float>(capacity*3*D);
        x = gpu.alloc<float>(capacity*D);
        skip = gpu.alloc<float>(capacity*D);
        qkv = gpu.alloc<float>(capacity*Channels);
        gated = gpu.alloc<float>(capacity*4096);
        alpha = gpu.alloc<float>(capacity*Groups);
        beta = gpu.alloc<float>(capacity*Groups*Steps);
        update = gpu.alloc<float>(capacity*D);
        shared = gpu.alloc<float>(capacity*D);
        if (context_limit > Context) {
            index_query = gpu.alloc<float>(capacity*IndexHeads*IndexDim);
            index_weights = gpu.alloc<float>(capacity*IndexHeads);
            selected = gpu.alloc<int32_t>(capacity*Context);
        }
        scores = gpu.alloc<float>(capacity*Experts);
        if (mx_prefill || stream_mx || stream_iq) {
            mx_picks.resize(capacity*Top);
            mx_route = gpu.alloc<Pick>(capacity*Top);
        }
        latent = gpu.alloc<float>(capacity*Latent);
        static_assert(Top*Wide == strata::poly::nano_auto::expert_row);
        hidden = gpu.alloc<float>(strata::poly::nano_auto::scratch_floats(capacity,context_limit,depth));
        expert_out = gpu.alloc<float>(capacity*Top*Latent);
        probabilities.resize(capacity*Experts);
        host_logits.resize((depth+1)*Vocab);
        device_logits = gpu.alloc<float>((depth+1)*Vocab);
        if (options.gpu_pick) picks = std::make_unique<GpuPicks>(gpu, depth+1);
        quant = gpu.alloc<Byte>(capacity*Top*native_q8_1_bytes(Wide));
        if (mx_prefill && q8gemm::q8_tc_enabled()) mx_act = gpu.alloc<Byte>(q8gemm::act_bytes(capacity, 12288));
        if (!draft_path.empty()) {
            require(depth > 0, "missing draft depth");
            size_t before = gpu.available;
            drafter = std::make_unique<draft::TensorFold>(gpu, draft_path, capacity, depth, context_limit);
            std::fprintf(stderr, "TensorFold Nano DFlash2 Q4_0: %zu MiB device, %d proposals, BF16 host selector\n",
                         (before-gpu.available) >> 20, depth);
        }
        const int threads = opts.threads;
        if (threads) {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
            require(threads > 0 && threads <= 64 && strata::quant::isa_ok(strata::quant::Isa::Avx2),
                    "CPU experts need AVX2, FMA, F16C and 1..64 threads");
            require(!opts.adaptive || (opts.fused && !opts.limit), "invalid adaptive CPU options");
            require(opts.limit >= 0 && opts.limit <= Top, "invalid CPU expert limit");
            if (opts.vnni) {
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
                require(strata::quant::isa_ok(strata::quant::Isa::AvxVnni), "AVX-VNNI unavailable on this CPU");
#else
                throw std::runtime_error("Nano was built without AVX-VNNI");
#endif
            }
            cpu = std::make_unique<ColdPool>(opts, stream);
            const bool mx = std::any_of(layers.begin(), layers.end(), [](const Layer& l) {
                return l.up_experts.type == 39 || l.down_experts.type == 39;
            });
            const bool kquant = std::any_of(layers.begin(), layers.end(), [](const Layer& l) {
                return l.up_experts.type == 12 || l.down_experts.type == 14;
            });
            if (kquant) std::fprintf(stderr, "Nano CPU experts: %d threads, K-quants AVX2 Q8_1\n", threads);
            else if (mx) std::fprintf(stderr, "Nano CPU experts: %d threads, MXFP4 AVX2 Q8_1\n", threads);
            else std::fprintf(stderr, "Nano CPU experts: %d threads, IQ2_S %s Q8_1, skip_zero=%d\n",
                              threads, opts.vnni ? "AVX-VNNI" : "AVX2", int(opts.skip_zero));
#else
            throw std::runtime_error("Nano CPU experts require the AVX2 IQ build");
#endif
        }
        if (options.iq2s_tc) {
            cudaFuncAttributes attr{};
            check(cudaFuncGetAttributes(&attr, nano_iq2s_tc<Latent>));
            require(attr.binaryVersion >= 80 && attr.ptxVersion >= 80, "IQ2_S Tensor Cores require an SM80+ CUDA build");
            tensor_cores = true;
            wide_prefill = !mx_prefill && !stream_mx && capacity >= 32 && iq_wide_supported();
            if (wide_prefill) std::fprintf(stderr, "Nano Q8_0 prefill: wide MMA\n");
        }
        // CPU workers normally imply a hot cache. A hit changes which device
        // computes a projection, and the MX cache pool can enable timed splits.
        place_experts(!options.deterministic && (cache || threads), options.async_load && !mx_prefill);
        if (stream_iq) check(cudaEventCreateWithFlags(&early.done, cudaEventDisableTiming));
        if (iq_requested && wide_prefill && (!depth || automatic_iq) && draft_path.empty() &&
            (stream_iq || std::all_of(layers.begin(), layers.end(), [](const Layer& l) {
                return !l.shortcut || (l.up_experts.resident && l.down_experts.resident &&
                    l.up_experts.type == 22 && (l.down_experts.type == 22 || l.down_experts.type == 21));
            }))) {
            iq_prefill = true;
#ifdef STRATA_POLY_HAVE_CPU_IQ8
            if (!route_invalid && std::any_of(layers.begin(), layers.end(), [](const Layer& l) {
                    return l.up_experts.resident && l.down_experts.resident;
                })) {
                require(stage_bytes >= sizeof(ResidentRoute), "insufficient resident route scratch");
                route_invalid = gpu.alloc<int>(1);
            }
#endif
            if (!stream_iq) {
                mx_picks.resize(capacity*Top);
                // Routing finishes before the first write to expert_out.
                mx_route = reinterpret_cast<Pick*>(expert_out);
            }
            std::fprintf(stderr, "Nano IQ prefill: %s, exact reductions\n", stream_iq ? "streamed" : "resident");
        }
        require(batch <= 256 || mx_prefill || stream_mx || stream_iq || iq_prefill,
                "large resident IQ batches require IQ2_S banks and exact SM80+ wide MMA");
        if (stream_mx) {
            wide_prefill = capacity >= 32 && native_mmvq_multi_exact() &&
                           strata::poly::wide_mmvq::enabled() && strata::poly::wide_mmvq::device_supported();
            check(cudaEventCreateWithFlags(&early.done, cudaEventDisableTiming));
            std::fprintf(stderr, "Nano MX streaming: batch=%d early_slots=%d\n", capacity, early_slots);
        }
        if (mx_prefill) {
            pin_mx();
            if (capacity > 1) {
                mx_blas.handle = strata::poly::blas_create(stream);
                // Initialize the single-precision BLAS path before READY.
                // Reuse temporary tensors. They are overwritten by prefill.
                const float one = 1.f, zero = 0.f;
                check(cudaMemsetAsync(x, 0, D*sizeof(float), stream));
                require(cublasSgemm(static_cast<cublasHandle_t>(mx_blas.handle), CUBLAS_OP_T, CUBLAS_OP_N,
                                    32, 32, 32, &one, x, 32, x, 32, &zero, hidden, 32)
                            == CUBLAS_STATUS_SUCCESS, "Nano BLAS initialization failed");
                check(cudaStreamSynchronize(stream));
            }
        }
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        if (cpu) require(stage_bytes >= MaxJobs*Wide*sizeof(float), "insufficient CPU staging space");
#endif
    }

private:
    // Only immutable GGUF ranges already copied by place_experts/load. The
    // load stream was synchronized before READY. Never trim a cold bank,
    // pinned upload, token embedding or other live CPU source.
    bool trim_uploaded_sources(uint64_t target) {
#ifdef _WIN32
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        const long page_size = info.dwPageSize;
#else
        const long page_size = sysconf(_SC_PAGESIZE);
#endif
        if (page_size <= 0) return false;
        const size_t page = size_t(page_size);
        bool advised = false;
        while (target && !uploaded_sources.empty()) {
            auto& src = uploaded_sources.back();
            const size_t skip = (page - uintptr_t(src.data) % page) % page;
            const size_t pages = src.bytes > skip ? (src.bytes - skip) / page : 0;
            if (!pages) {
                uploaded_sources.pop_back();
                continue;
            }
            const size_t bytes = size_t(std::min<uint64_t>(pages, 1 + (target - 1) / page)) * page;
            auto* start = const_cast<Byte*>(src.data + skip);
#ifdef _WIN32
            // Unlocked file pages leave the working set with ERROR_NOT_LOCKED.
            const bool ok = VirtualUnlock(start, bytes) || GetLastError() == ERROR_NOT_LOCKED;
#else
            const bool ok = madvise(start, bytes, MADV_DONTNEED) == 0;
#endif
            if (!ok) {
                uploaded_sources.pop_back();
                continue;
            }
            advised = true;
            target -= std::min<uint64_t>(target, bytes);
            src.data += skip + bytes;
            src.bytes -= skip + bytes;
            if (src.bytes < page) uploaded_sources.pop_back();
        }
        return advised;
    }

public:
    bool memory_balance(uint64_t host_need, uint64_t gpu_need, bool allow_growth) override {
        if (!strata::poly::memory_auto()) return false;
        if (!gpu_need) {
            if (idle_iq && host_need) return trim_uploaded_sources(host_need);
            if (host_need || !allow_growth) return false;
            if (retired_upload) {
                uploads[1].device = gpu.restore(stage_bytes, true);
                if (!uploads[1].device) return false;
                retired_upload = false;
                return true;
            }
            // Restore one original allocation per quiet boundary. Cache entries
            // refill on demand, without uploading weights here.
            for (auto& l : layers) for (auto* bank : {&l.up_experts, &l.down_experts}) {
                if (!bank->retired) continue;
                auto* p = gpu.restore(bank->stride * bank->retired->capacity);
                if (!p) return false;
                bank->retired->bind(p, bank->stride);
                bank->cache = std::move(bank->retired);
                return true;
            }
            if (!retired_early_slots) return false;
            early.device = gpu.restore(retired_early_slots * max_stride);
            if (!early.device) return false;
            early_slots = std::exchange(retired_early_slots, 0);
            return true;
        }

        // In mixed stream_mx decode, upload slot availability also decides
        // whether to promote a CPU expert. Keep that transfer schedule intact.
        if (stream_mx && !can_drop_cache()) return false;
        const bool drop_upload = idle_iq && uploads[1].device;
        if (!drop_upload && !early.device && (!can_drop_cache() || std::none_of(layers.begin(), layers.end(),
                [](const Layer& l) { return l.up_experts.cache || l.down_experts.cache; }))) return false;
        // Both DMA and cache fills must be finished, including after STOP.
        check(cudaStreamSynchronize(stream));
        if (copies.handle) check(cudaStreamSynchronize(copies.handle));
        uint64_t freed = 0;
        // Keep placement, CPU/GPU routes and launch boundaries fixed. IQ
        // transfers can serialize on slot zero: both upload paths already
        // wait for consumed before DMA and done before using the weights.
        if (drop_upload && gpu.release(uploads[1].device, stage_bytes)) {
            uploads[1].device = nullptr;
            retired_upload = true;
            next_upload = 0;
            freed += stage_bytes;
        }
        if (early.device) {
            const size_t bytes = early_slots * max_stride;
            if (!gpu.release(early.device, bytes)) return false;
            early.device = nullptr;
            early_bank = nullptr;
            early_weights.fill(nullptr);
            retired_early_slots = std::exchange(early_slots, 0);
            freed += bytes;
        }
        if (can_drop_cache()) {
            for (auto& l : layers) for (auto* bank : {&l.up_experts, &l.down_experts}) {
                if (freed >= gpu_need) return true;
                if (!bank->cache || !bank->host || bank->resident) continue;
                const size_t bytes = bank->stride * bank->cache->capacity;
                if (!gpu.release(bank->cache->base, bytes)) return freed != 0;
                bank->cache->bind(nullptr, bank->stride);
                bank->retired = std::move(bank->cache);
                freed += bytes;
            }
        }
        return freed != 0;
    }

    void memory_snapshot(strata::poly::MemorySnapshot& s) const override {
        if (!strata::poly::memory_enabled()) return;
        int device = -1, integrated = 0;
        if (cudaGetDevice(&device) == cudaSuccess) {
            s.device = device;
            if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device) == cudaSuccess)
                s.unified = integrated != 0;
            else s.incomplete = true;
        } else s.incomplete = true;
        size_t free = 0, total = 0;
        if (cudaMemGetInfo(&free, &total) == cudaSuccess) {
            // Use the same local headroom for idle decisions as for placement.
            // When the OS query fails, physical pressure can still trigger a
            // release, but restore() requires a successful recheck.
            iq_memory_room(free, 0, &s);
            s.gpu_free = free;
            s.gpu_total = total;
        } else s.incomplete = true;
        s.gpu_reserve = Device::Reserve;
        // Device credits its budget again when a buffer is released.
        s.gpu_tracked = gpu.initial_available - gpu.available;
        s.host_expert_pool = pinned.allocated;
        uint64_t mapped = 0, kv = 0, experts = 0;
        for (size_t i = 0; i < model.size(); ++i) mapped += model.shard(i).file_size();
        s.mapped_model = mapped;
        uint64_t reclaimable = 0;
        for (const auto& l : layers) {
            if (l.keys) kv += uint64_t(context_limit) * (512 + (l.idx_keys ? IndexDim : 0)) * sizeof(float);
            for (const auto* bank : {&l.up_experts, &l.down_experts}) {
                // Even empty cache slots own device memory.
                if (bank->resident) experts += bank->stride * Experts;
                else if (bank->cache) {
                    const size_t bytes = bank->stride * bank->cache->capacity;
                    experts += bytes;
                    if (can_drop_cache() && bank->host) reclaimable += bytes;
                }
            }
        }
        if (drafter) {
            // TensorFold has four local rings and one full-context layer.
            const int span = context_limit + draft::Block;
            const uint64_t slots = 4 * std::min(span, draft::Ring) + uint64_t(span);
            kv += slots * 2 * draft::KV * sizeof(float);
        }
        s.gpu_kv = kv;
        s.gpu_experts = experts;
        s.elastic = reclaimable != 0;
        s.gpu_expert_reclaimable = reclaimable;
        s.gpu_stage = stage_bytes * (uploads[1].device ? 2 : 1) + early_slots * max_stride;
        s.gpu_stage_reclaimable = idle_iq && uploads[1].device ? stage_bytes : 0;
        if (retired_upload) s.gpu_stage_retired = stage_bytes;
    }

    void report() override {
        if (mx_prefill) std::fprintf(stderr, "Nano MX: h2d_MiB=%zu unique=%zu rows=%zu\n",
                                    mx_bytes >> 20, mx_unique, mx_rows);
        if (stream_mx) std::fprintf(stderr, "Nano MX streamed: h2d_MiB=%zu\n", mx_bytes >> 20);
        if (stream_iq) std::fprintf(stderr, "Nano IQ streamed: h2d_MiB=%zu\n", iq_bytes >> 20);
        if (tensor_cores) std::fprintf(stderr, "Nano TC: grouped=%lld eligible=%lld\n", grouped, eligible);
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        if (cpu && cpu->profile)
            std::fprintf(stderr, "Nano fused timings: wait_ms=%.3f cold_ms=%.3f\n", cpu->wait_ms, cpu->cold_ms);
        if (cpu) std::fprintf(stderr, "Nano split: cpu=%lld cached=%lld mixed=%lld uploaded=%lld fused_layers=%lld\n",
                              cpu->misses, cpu->hits, cpu->mixed, cpu->uploaded, cpu->joined);
        if (cpu && (cpu->adaptive || pinned_decode)) cpu->balance.report();
        if (route_invalid) std::fprintf(stderr, "Nano GPU routes: %lld\n", resident_routes);
        if (cpu && (cpu->vnni || cpu->skip_zero))
            std::fprintf(stderr, "Nano IQ2_S: vnni_rows=%lld skipped8=%lld total8=%lld\n",
                         cpu->vnni_rows, cpu->skipped8, cpu->total8);
#endif
    }

    void reset() override {
        decoding = false;
        grouped = eligible = 0;
        iq_bytes = 0;
        mx_bytes = mx_unique = mx_rows = 0;
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        if (cpu) cpu->wait_ms = cpu->cold_ms = 0;
        if (cpu) cpu->misses = cpu->hits = cpu->mixed = cpu->uploaded = cpu->joined = 0;
        if (cpu && (cpu->adaptive || pinned_decode)) cpu->balance.reset_counts();
        resident_routes = 0;
        if (route_invalid) check(cudaMemsetAsync(route_invalid, 0, sizeof(int), stream));
        if (cpu) cpu->vnni_rows = cpu->skipped8 = cpu->total8 = 0;
#endif
        // MQA only reads rows 0..pos, which the new request overwrites before use.
        for (const auto& l : layers) {
            if (!l.state) continue;
            check(cudaMemsetAsync(l.state, 0, Inner*Key*sizeof(float), stream));
            check(cudaMemsetAsync(l.history, 0, 3*Channels*sizeof(float), stream));
        }
    }

    int prefill(const int* ids, int count, int batch,
                const std::atomic<uint64_t>* stops, uint64_t epoch) override {
        require(ids && count > 0 && count <= context_limit && batch >= 1 && batch <= capacity, "bad Nano prompt");
        // Finish a batch before abandoning its state. The next GEN resets
        // recurrent state on this stream and rewrites every visible KV row.
        for (int pos = 0; pos < count; ) {
            if (stops && stops->load() != epoch) return pos;
            int n = std::min(batch, count-pos);
            forward(ids + pos, pos, n);
            if (drafter) drafter->commit(pos, n);
            // Give long-running workers a heartbeat without synchronizing CUDA.
            if (count > 32768 && (pos+n)/8192 != pos/8192)
                std::fprintf(stderr, "Nano prefill: submitted %d/%d tokens\n", pos+n, count);
            // A full streaming batch can exceed the padding in max_context.
            pos += n;
        }
        decoding = true;
        return count;
    }

    void step(int id, int pos) override {
        require(pos >= 0 && pos < context_limit, "position out of range");
        forward(&id, pos, 1);
        if (drafter) drafter->commit(pos, 1);
    }

    void propose(int anchor, int pos, int count, int* ids, DraftTree* tree) override {
        require(drafter && anchor >= 0 && anchor < Vocab && pos >= 0 && pos < context_limit &&
                count > 0 && count <= depth, "bad TensorFold request");
        drafter->propose(anchor, pos, embedding, head, count, ids, tree, picks.get());
    }

    int advance(const int* tokens, int n, int pos, int* emitted, DraftTree* tree) override {
        require(n > 0 && n <= depth+1 && pos >= 0 && pos <= context_limit-n, "bad verification window");
        VerifyPaths paths{};
        paths.length[0] = 1;
        if (tree) {
            for (int i = 1; i < n; ++i) {
                int parent = tree->parent[i];
                require(parent >= 0 && parent < i, "invalid draft parent");
                paths.parent[i] = parent;
                int len = paths.length[parent];
                std::copy_n(paths.path[parent], len, paths.path[i]);
                paths.path[i][len] = i;
                paths.length[i] = len+1;
            }
        }
        forward(tokens, pos, n, true, tree && tree->branches ? &paths : nullptr);
        read_norm<<<n,NormThreads,0,stream>>>(streams, read_head, norm_head, x);
        project(head, x, device_logits, n);
        if (picks) picks->collect(device_logits, n, stream);
        else check(cudaMemcpyAsync(host_logits.data(), device_logits, n*Vocab*sizeof(float), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        int keep = 0, last = 0;
        while (keep < n) {
            int id;
            if (picks) id = picks->row(last)->id;
            else {
                const float* row = host_logits.data() + last*Vocab;
                id = int(std::max_element(row, row+Vocab)-row);
                for (int j = 0; j < Vocab; ++j)
                    if (!std::isfinite(row[j])) throw std::runtime_error("non-finite verification logits");
            }
            emitted[keep++] = id;
            if (!tree) {
                if (id == eos || keep == n || id != tokens[keep]) break;
                last = keep;
                continue;
            }
            int child = last+1;
            while (child < n && (paths.parent[child] != last || tokens[child] != id)) ++child;
            if (child == n) break;
            if (id == eos) {
                tree->matched_eos = true;
                break;
            }
            tree->side_hits += child != last+1;
            last = child;
        }
        // Path indices increase strictly. Moving rows towards the front
        // in order cannot overwrite a later source. Recurrent snapshots
        // already contain the state for their own parent chain.
        if (tree && tree->branches) {
            for (int dst = 1; dst < keep; ++dst) {
                int src = paths.path[last][dst];
                if (src == dst) continue;
                auto compact = [&](float* p, int width) {
                    check(cudaMemcpyAsync(p+dst*width, p+src*width, width*sizeof(float),
                                          cudaMemcpyDeviceToDevice, stream));
                };
                for (const auto& l : layers) if (l.keys) {
                    compact(l.keys + size_t(pos)*256, 256);
                    compact(l.values + size_t(pos)*256, 256);
                    if (l.idx_keys) compact(l.idx_keys + size_t(pos)*IndexDim, IndexDim);
                }
                compact(drafter->features, draft::Taps*D);
            }
        }
        // Every emitted token except the last is a confirmed proposal. The
        // last token is the next pending anchor, not part of committed state.
        // Future MQA positions are overwritten before they can be attended to.
        if (last != n-1) {
            for (const auto& l : layers) if (l.state) {
                check(cudaMemcpyAsync(l.state, l.states+last*Inner*Key, Inner*Key*sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream));
                check(cudaMemcpyAsync(l.history, l.histories+last*3*Channels, 3*Channels*sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream));
            }
        }
        if (drafter) drafter->commit(pos, keep);
        return keep;
    }

    void output(bool greedy) {
        read_norm<<<1,NormThreads,0,stream>>>(output_streams, read_head, norm_head, x);
        project(head, x, device_logits);
        if (greedy) picks->collect(device_logits, 1, stream);
        else check(cudaMemcpyAsync(host_logits.data(), device_logits, Vocab*sizeof(float), cudaMemcpyDeviceToHost, stream));
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        int invalid = 0;
        if (resident_routes)
            check(cudaMemcpyAsync(&invalid, route_invalid, sizeof(int), cudaMemcpyDeviceToHost, stream));
#endif
        check(cudaStreamSynchronize(stream));
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        if (invalid) throw std::runtime_error("non-finite expert score");
#endif
    }

    int greedy_pick() override {
        require(bool(picks), "GPU token selection is disabled");
        output(true);
        return picks->row(0)->id;
    }

    const float* logits() override {
        output(false);
        for (float v : host_logits) if (!std::isfinite(v)) throw std::runtime_error("non-finite output");
        return host_logits.data();
    }
};

}  // namespace

std::unique_ptr<strata::poly::NemoChonk> strata::poly::NemoChonk::open(
        const std::string& path, int capacity, int depth, const std::string& draft_path, bool staged, bool cache, CpuOptions opts, PrefillOptions options) {
    return std::make_unique<Nano>(path, capacity, depth, draft_path, staged, cache, opts, options);
}

// Inspect only GGUF headers. No tensor payloads or expert banks are copied.
strata::poly::nano_auto::Inputs strata::poly::NemoChonk::inspect(const std::string& path) {
    auto model = strata::GgufModel::open(path);
    auto arch = model.meta().get("general.architecture");
    require(arch && arch->s == "nemochonk", "--auto requires a NemoChonk GGUF");
    auto ctx = model.meta().get("nemochonk.context_length");
    require(ctx && ctx->num() >= 2, "missing Nano context length");
    nano_auto::Inputs hw;
    hw.iq_streamable = true;
    hw.max_context = int(std::min<double>(max_context, ctx->num()));
    for (size_t i = 0; i < model.size(); ++i) {
        for (const auto& t : model.shard(i).tensors()) {
            require(model.in_bounds(t,i), "invalid Nano tensor: " + t.name);
            const size_t bytes = strata::tensor_payload_bytes(t);
            if (t.name.find("ffn_up_exps.weight") != std::string::npos ||
                t.name.find("ffn_down_exps.weight") != std::string::npos) {
                hw.mx &= t.type == 39;
                hw.iq2s |= t.type == 22;
                hw.iq_streamable &= t.type == 22 ||
                    (t.type == 21 && t.name.find("ffn_down_exps.weight") != std::string::npos);
                hw.cpu_supported |= t.type == 12 || t.type == 14 || t.type == 21 || t.type == 22 || t.type == 39;
                hw.experts += bytes;
                hw.largest = std::max(hw.largest,bytes);
            } else if (t.name != "token_embd.weight") {
                hw.fixed += bytes;
            }
        }
    }
    size_t free, total;
    check(cudaMemGetInfo(&free,&total));
    static_assert(kMmvqSlotsMax == 32 && Experts == 512 && Top == 10);
    const bool iq = hw.iq_streamable && hw.iq2s;
    const bool upload_room = iq && iq_memory_room(free, nano_auto::upload_bytes(hw.largest));
    require(free > Device::Reserve, "Nano Auto: insufficient free VRAM");
    hw.available = free - Device::Reserve;
    cudaFuncAttributes attr{};
    if (hw.mx) check(cudaFuncGetAttributes(&attr,nano_mx_tc<Latent>));
    else if (hw.iq2s && cudaFuncGetAttributes(&attr,nano_iq2s_tc<Latent>) != cudaSuccess) {
        // Optional kernel unavailable: keep the ordinary MMVQ planner.
        (void)cudaGetLastError();
        attr = {};
    }
    hw.tc = attr.binaryVersion >= 80 && attr.ptxVersion >= 80;
    const bool wide = iq && hw.tc && iq_wide_supported();
    hw.iq_large = wide && nano_auto::iq_prefill_enabled();
    bool ram_known = false;
    hw.pin_room = MxPin::room(hw.iq_streamable ? hw.experts : std::min(hw.experts,24*nano_auto::GiB),
                              &ram_known);
    hw.auto_iq = wide && upload_room && ram_known;
#ifdef STRATA_POLY_HAVE_CPU_IQ8
    hw.avx2 = strata::quant::isa_ok(strata::quant::Isa::Avx2);
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
    hw.vnni = strata::quant::isa_ok(strata::quant::Isa::AvxVnni);
#endif
#endif
    return hw;
}
