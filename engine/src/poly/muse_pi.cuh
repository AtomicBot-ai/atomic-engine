// Included only by muse_glimmer.cu. One mask covers the anchor and seven proposals.
#include "muse_pi_fixed.hpp"
#include <cublas_v2.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

namespace strata::poly {
namespace {
constexpr int pi_d = 6656, pi_h = 128, pi_n = 19968;
struct PiScratch {
    half x[8 * pi_d];
    float hidden[8 * pi_h];
    half activated[8 * pi_h];
    float logits[8 * pi_n];
};
static_assert(sizeof(PiScratch) <= 1 << 20);

__global__ void pi_unpack(const uint8_t* q, half* x) {
    int i = 256 * blockIdx.x + threadIdx.x;
    const auto* b = q + 36 * (i / 32);
    x[i] = __float2half(__half2float(*reinterpret_cast<const half*>(b)) *
                        reinterpret_cast<const int8_t*>(b + 4)[i % 32]);
}

__global__ void pi_norm(PiScratch* s, const float* bias) {
    __shared__ float sums[4];
    const int j = threadIdx.x, i = pi_h * blockIdx.x + j;
    float v = s->hidden[i] + bias[j];
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const float total = warp_sum(pass ? v*v : v);
        if (!(j % 32)) sums[j/32] = total;
        __syncthreads();
        const float mean = ((sums[0]+sums[1]) + (sums[2]+sums[3])) / pi_h;
        __syncthreads();
        v = pass ? v * rsqrtf(mean + 1.e-5f) : v - mean;
    }
    s->activated[i] = __float2half(v / (1.f + __expf(-v)));
}

// Stable ordering keeps original indices on ties. A CPU tile is physically
// packed by eights, so charge the combined score of all eight before skipping.
template<int G>
__global__ void pi_select(const float* logits, const float* prior, float alpha,
                          uint32_t* mask, unsigned long long* counts, const uint8_t* hot, bool capture, int pct, int layer) {
    constexpr int NT = 256 / G;
    using Sort = cub::BlockRadixSort<float, NT, 1, int>;
    using Scan = cub::BlockScan<float, NT>;
    __shared__ typename Sort::TempStorage sort;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int dropped[NT];
    __shared__ float values[256];
    float key[1] = {};
    const int tid = threadIdx.x;
    int index[1] = {tid};
#pragma unroll
    for (int j = 0; j < G; ++j) {
        const int i = blockIdx.x * 256 + tid + j * NT;
        float sum = 0;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float v = logits[t * pi_n + i];
            sum += isfinite(v) ? __expf(fmaxf(-5.f, fminf(5.f, v))) : CUDART_INF_F;
        }
        if constexpr (G == 1) key[0] = sum * prior[i];
        else values[tid + j * NT] = sum * prior[i];
    }
    if constexpr (G == 8) {
        __syncwarp();
#pragma unroll
        for (int k = 0; k < G; ++k) key[0] += values[tid * G + k];
    }
    if (!(key[0] >= 0.f)) key[0] = CUDART_INF_F;
    Sort(sort).Sort(key, index);
    if (capture) {
        reinterpret_cast<uint8_t*>(mask)[blockIdx.x*NT+tid]=uint8_t(index[0]);
        return;
    }
    const bool cold = !hot || !hot[blockIdx.x*NT + index[0]];
    bool skip;
    if (G == 8 && pct) {
        // The entire warp is now sorted by this window's predicted energy.
        // Count only eligible octets preceding this lane in sorted order.
        const unsigned eligible = __ballot_sync(0xffffffff, cold && isfinite(key[0]));
        skip = muse::fixed_drop(eligible, tid, blockIdx.x, pct, layer);
    } else {
        float prefix, total;
        Scan(scan).InclusiveSum(key[0], prefix, total);
        skip = cold && tid < 64/G && alpha > 0 && total > 0 &&
               isfinite(total) && prefix <= alpha * total;
    }
    dropped[index[0]] = skip;
    const int n = __syncthreads_count(skip);
    if (!tid) {
        atomicAdd(counts, (unsigned long long)(n * G));
        atomicAdd(counts + 1, 256ULL);
    }
#pragma unroll
    for (int j = 0; j < G; ++j) {
        const int channel = tid + j * NT;
        const unsigned bits = __ballot_sync(0xffffffff, dropped[channel / G]);
        if (!(tid % 32)) mask[blockIdx.x * 8 + channel / 32] = bits;
    }
}
} // namespace

void muse_pi_select(void* blas, const void* weights, const void* q, void* scratch,
                    uint32_t* mask, unsigned long long* counts, float alpha, bool cpu, void* stream, const uint8_t* hot, bool capture, int pct, int layer) {
    auto st = static_cast<cudaStream_t>(stream);
    auto* s = static_cast<PiScratch*>(scratch);
    auto* w1 = static_cast<const half*>(weights);
    auto* w2 = w1 + pi_d*pi_h;
    auto* bias = reinterpret_cast<const float*>(w2 + pi_n*pi_h);
    auto* prior = bias + pi_h;
    const float one = 1, zero = 0;
    auto linear = [&](int m, int k, const half* w, const half* a, float* y) {
        if (cublasGemmEx(static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N,
                         m, 8, k, &one, w, CUDA_R_16F, k, a, CUDA_R_16F, k, &zero, y,
                         CUDA_R_32F, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("Muse PI256 projection failed");
    };
    pi_unpack<<<8*pi_d/256,256,0,st>>>(static_cast<const uint8_t*>(q), s->x);
    linear(pi_h, pi_d, w1, s->x, s->hidden);
    pi_norm<<<8,pi_h,0,st>>>(s, bias);
    linear(pi_n, pi_h, w2, s->activated, s->logits);
    if (cpu) pi_select<8><<<pi_n/256,32,0,st>>>(s->logits, prior, alpha, mask, counts+2, hot, capture, pct, layer);
    else pi_select<1><<<pi_n/256,256,0,st>>>(s->logits, prior, alpha, mask, counts, nullptr, false, 0, layer);
    launched("Muse PI256");
}
} // namespace strata::poly
