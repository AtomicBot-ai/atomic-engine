// CUDA storage tests from PolyStrata 25c777690869 and 461eeedf3863 (VecSzn).
// Keep the writer isolated until Atomic can read, save and restore the same layout.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "qwen4_kv_nvfp4.hpp"

namespace {
using namespace strata::poly;

void ck(cudaError_t result, const char* what) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(result));
        std::exit(1);
    }
}

__global__ void q4_kv_store_nvfp4_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                         uint8_t* __restrict__ k_nvfp4, uint8_t* __restrict__ v_nvfp4,
                                         int n_kv, int head_dim, int64_t pos, const long long* __restrict__ at,
                                         int row_off, int ring) {
    const size_t t = (size_t) blockIdx.x;
    const int h = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const int tid = (int) threadIdx.x;

    const float x = (tid < head_dim)
                        ? (is_v ? v : k)[(t * (size_t) n_kv + (size_t) h) * (size_t) head_dim + (size_t) tid]
                        : 0.0f;
    float amax = fabsf(x);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
    const uint8_t sc = kv_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float sf = kv_nvfp4_ue4m3_to_f32(sc);
    const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
    const uint8_t q = kv_nvfp4_f32_to_e2m1(x * inv);
    const uint8_t q_hi = (uint8_t) __shfl_xor_sync(0xffffffffu, (uint32_t) q, 1, 16);

    if (tid < head_dim) {
        const long long base_row = at ? *at : (long long) pos;
        long long dst_row = base_row + (long long) row_off + (long long) t;
        if (ring > 0) dst_row %= ring;
        const size_t packed_bytes = (size_t) (head_dim >> 1);
        const size_t head_bytes = packed_bytes + (size_t) (head_dim >> 4);
        uint8_t* dst = (is_v ? v_nvfp4 : k_nvfp4) + ((size_t) dst_row * (size_t) n_kv + (size_t) h) * head_bytes;
        if ((tid & 1) == 0) dst[tid >> 1] = (uint8_t) (q | (q_hi << 4));
        if ((tid & 15) == 0) dst[packed_bytes + (tid >> 4)] = sc;
    }
}

void q4_kv_store_nvfp4(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                       int n_kv, int head_dim, int64_t pos, int rows, cudaStream_t stream, int ring = 0) {
    if (rows <= 0) return;
    if (n_kv <= 0 || head_dim <= 0 || head_dim > 1024 || (head_dim % kKvNvfp4Group) != 0)
        throw std::invalid_argument("q4_kv_store_nvfp4: head_dim must be a multiple of 16 up to 1024");
    int row_off = 0;
    if (ring > 0 && rows > ring) {
        row_off = rows - ring;
        const size_t skip = (size_t) row_off * (size_t) n_kv * (size_t) head_dim;
        k += skip;
        if (v) v += skip;
        rows = ring;
    }
    const unsigned planes = (v != nullptr && v_nvfp4 != nullptr) ? 2u : 1u;
    const unsigned bdim = (unsigned) ((head_dim + 31) & ~31);
    const dim3 grid((unsigned) rows, (unsigned) n_kv, planes);
    q4_kv_store_nvfp4_kernel<<<grid, bdim, 0, stream>>>(k, v, k_nvfp4, v_nvfp4, n_kv, head_dim, pos, nullptr,
                                                            row_off, ring);
    ck(cudaGetLastError(), "q4_kv_store_nvfp4");
}

void q4_kv_store_nvfp4_at(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                          int n_kv, int head_dim, const long long* at, int rows, int ring, cudaStream_t stream) {
    if (rows <= 0) return;
    if (n_kv <= 0 || head_dim <= 0 || head_dim > 1024 || (head_dim % kKvNvfp4Group) != 0 || !at)
        throw std::invalid_argument("q4_kv_store_nvfp4_at: invalid geometry or null at");
    int row_off = 0;
    if (ring > 0 && rows > ring) {
        row_off = rows - ring;
        const size_t skip = (size_t) row_off * (size_t) n_kv * (size_t) head_dim;
        k += skip;
        if (v) v += skip;
        rows = ring;
    }
    const unsigned planes = (v != nullptr && v_nvfp4 != nullptr) ? 2u : 1u;
    const unsigned bdim = (unsigned) ((head_dim + 31) & ~31);
    const dim3 grid((unsigned) rows, (unsigned) n_kv, planes);
    q4_kv_store_nvfp4_kernel<<<grid, bdim, 0, stream>>>(k, v, k_nvfp4, v_nvfp4, n_kv, head_dim, 0, at,
                                                            row_off, ring);
    ck(cudaGetLastError(), "q4_kv_store_nvfp4_at");
}

uint8_t ref_f32_to_ue4m3_fp64(float x) {
    if (!(x > 0.0f) || !std::isfinite(x)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    int best = 0;
    double best_d = std::fabs((double) x);
    for (int c = 1; c < 0x7F; ++c) {
        const double v = (double) kv_nvfp4_ue4m3_to_f32((uint8_t) c);
        const double d = std::fabs((double) x - v);
        if (d < best_d || (d == best_d && (c & 1) == 0)) {
            best_d = d;
            best = c;
        }
    }
    return (uint8_t) best;
}

void test_kv_nvfp4(std::mt19937& rng, cudaStream_t st) {
    // [1/2] Exhaustive CPU codec + IEEE FP16 exactness vs FP64
    for (int c = 0; c < 0x7F; ++c) {
        const float v = kv_nvfp4_ue4m3_to_f32((uint8_t) c);
        if (kv_nvfp4_f32_to_ue4m3(v) != (uint8_t) c) {
            std::fprintf(stderr, "FAIL kv_nvfp4: UE4M3 round-trip mismatch at %d\n", c);
            std::exit(1);
        }
        if (c + 1 < 0x7F) {
            const float v1 = kv_nvfp4_ue4m3_to_f32((uint8_t) (c + 1));
            const float mid = 0.5f * (v + v1);
            const float tests[3] = {mid, std::nextafterf(mid, 0.0f), std::nextafterf(mid, 1000.0f)};
            for (float tv : tests) {
                if (kv_nvfp4_f32_to_ue4m3(tv) != ref_f32_to_ue4m3_fp64(tv)) {
                    std::fprintf(stderr, "FAIL kv_nvfp4: UE4M3 midpoint mismatch at c=%d tv=%g\n", c, tv);
                    std::exit(1);
                }
            }
        }
        for (int q = 0; q < 16; ++q) {
            const double p64 = (double) kv_nvfp4_e2m1_to_f32((uint8_t) q) * (double) v;
            const __half h = __float2half((float) p64);
            const double p16 = (double) __half2float(h);
            if (p64 != p16) {
                std::fprintf(stderr, "FAIL kv_nvfp4: E2M1*UE4M3 not exact in FP16 at c=%d q=%d (%.10g vs %.10g)\n",
                             c, q, p64, p16);
                std::exit(1);
            }
        }
    }
    struct E2Case { float x; uint8_t want; };
    const E2Case e2_cases[] = {
        {0.0f, 0}, {0.25f, 0}, {0.26f, 1}, {0.74f, 1}, {0.75f, 2}, {1.25f, 2}, {1.26f, 3},
        {1.74f, 3}, {1.75f, 4}, {2.50f, 4}, {2.51f, 5}, {3.49f, 5}, {3.50f, 6}, {5.00f, 6}, {5.01f, 7},
        {-0.25f, 8}, {-0.75f, 10}, {-1.75f, 12}, {-3.50f, 14}, {-6.0f, 15},
        {std::numeric_limits<float>::quiet_NaN(), 0},
    };
    for (const auto& tc : e2_cases) {
        if (kv_nvfp4_f32_to_e2m1(tc.x) != tc.want) {
            std::fprintf(stderr, "FAIL kv_nvfp4: E2M1(%g)=%u want %u\n", tc.x, kv_nvfp4_f32_to_e2m1(tc.x), tc.want);
            std::exit(1);
        }
    }
    if (kv_nvfp4_bytes_per_head(256) != 144 || kv_nvfp4_bytes_per_row(2, 256) * 2 != 576) {
        std::fprintf(stderr, "FAIL kv_nvfp4: unexpected layout byte sizes\n");
        std::exit(1);
    }

    // [2/2] GPU store (direct + _at + non-16-multiple chunks + ring wrap) bitwise exact vs CPU reference
    const int n_kv = 2, head_dim = 256;
    const size_t head_b = kv_nvfp4_bytes_per_head(head_dim);
    const size_t row_b = kv_nvfp4_bytes_per_row(n_kv, head_dim);
    const int T = 131;  // non-16-multiple, crosses 64-key and 32-key block boundaries
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> h_K((size_t) T * n_kv * head_dim), h_V((size_t) T * n_kv * head_dim);
    for (float& x : h_K) x = nd(rng);
    for (float& x : h_V) x = nd(rng);
    // Inject all-zero and large-outlier sub-blocks
    for (int i = 0; i < 16; ++i) h_K[i] = 0.0f;
    h_K[16] = 35.0f;
    h_V[32] = -28.0f;
    h_K[(size_t) (T - 1) * n_kv * head_dim + 240] = 2600.0f;  // saturates UE4M3 scale clamp

    std::vector<uint8_t> ref_k((size_t) T * row_b, 0), ref_v((size_t) T * row_b, 0);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_kv; ++h) {
            const size_t foff = ((size_t) t * n_kv + h) * head_dim;
            const size_t boff = ((size_t) t * n_kv + h) * head_b;
            kv_nvfp4_quantize_head_host(h_K.data() + foff, head_dim, ref_k.data() + boff);
            kv_nvfp4_quantize_head_host(h_V.data() + foff, head_dim, ref_v.data() + boff);
        }
    }

    float *d_K = nullptr, *d_V = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    long long* d_at = nullptr;
    ck(cudaMalloc(&d_K, h_K.size() * 4), "m");
    ck(cudaMalloc(&d_V, h_V.size() * 4), "m");
    ck(cudaMalloc(&d_knv, ref_k.size()), "m");
    ck(cudaMalloc(&d_vnv, ref_v.size()), "m");
    ck(cudaMalloc(&d_at, sizeof(long long)), "m");
    ck(cudaMemset(d_knv, 0, ref_k.size()), "z");
    ck(cudaMemset(d_vnv, 0, ref_v.size()), "z");
    ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * 4, cudaMemcpyHostToDevice), "c");

    // Multi-turn non-16-multiple append: 19 (direct) + 13 (_at) + 7 (direct) + 37 (_at) + 55 (direct) = 131
    const int chunks[5] = {19, 13, 7, 37, 55};
    int cur = 0;
    for (int ci = 0; ci < 5; ++ci) {
        const int m = chunks[ci];
        const float* kc = d_K + (size_t) cur * n_kv * head_dim;
        const float* vc = d_V + (size_t) cur * n_kv * head_dim;
        if ((ci & 1) == 0) {
            q4_kv_store_nvfp4(kc, vc, d_knv, d_vnv, n_kv, head_dim, cur, m, st);
        } else {
            const long long p = cur;
            ck(cudaMemcpyAsync(d_at, &p, sizeof(p), cudaMemcpyHostToDevice, st), "c");
            q4_kv_store_nvfp4_at(kc, vc, d_knv, d_vnv, n_kv, head_dim, d_at, m, 0, st);
        }
        cur += m;
    }
    ck(cudaStreamSynchronize(st), "sync");
    std::vector<uint8_t> got_k(ref_k.size()), got_v(ref_v.size());
    ck(cudaMemcpy(got_k.data(), d_knv, ref_k.size(), cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(got_v.data(), d_vnv, ref_v.size(), cudaMemcpyDeviceToHost), "c");
    if (got_k != ref_k || got_v != ref_v) {
        std::fprintf(stderr, "FAIL kv_nvfp4: GPU store mismatch vs CPU host reference\n");
        std::exit(1);
    }

    // Ring-wrap store check (ring = 37, storing 55 rows from pos 19)
    const int ring = 37;
    uint8_t *d_rk = nullptr, *d_rv = nullptr;
    ck(cudaMalloc(&d_rk, (size_t) ring * row_b), "m");
    ck(cudaMalloc(&d_rv, (size_t) ring * row_b), "m");
    ck(cudaMemset(d_rk, 0, (size_t) ring * row_b), "z");
    ck(cudaMemset(d_rv, 0, (size_t) ring * row_b), "z");
    const long long ring_pos = 19;
    ck(cudaMemcpyAsync(d_at, &ring_pos, sizeof(ring_pos), cudaMemcpyHostToDevice, st), "c");
    q4_kv_store_nvfp4_at(d_K + (size_t) 19 * n_kv * head_dim, d_V + (size_t) 19 * n_kv * head_dim,
                         d_rk, d_rv, n_kv, head_dim, d_at, 55, ring, st);
    ck(cudaStreamSynchronize(st), "sync");
    std::vector<uint8_t> got_rk((size_t) ring * row_b), got_rv((size_t) ring * row_b);
    ck(cudaMemcpy(got_rk.data(), d_rk, got_rk.size(), cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(got_rv.data(), d_rv, got_rv.size(), cudaMemcpyDeviceToHost), "c");
    for (int t = 19 + 55 - ring; t < 19 + 55; ++t) {
        const size_t slot = (size_t) (t % ring);
        if (std::memcmp(got_rk.data() + slot * row_b, ref_k.data() + (size_t) t * row_b, row_b) != 0 ||
            std::memcmp(got_rv.data() + slot * row_b, ref_v.data() + (size_t) t * row_b, row_b) != 0) {
            std::fprintf(stderr, "FAIL kv_nvfp4: ring-wrap store mismatch at t=%d\n", t);
            std::exit(1);
        }
    }
    cudaFree(d_rk);
    cudaFree(d_rv);

    // Non-32-multiple head_dim (48 = 3*16): exercises warp-rounded blockDim (64) without partial-warp shfl UB
    {
        const int hd48 = 48, nkv48 = 2, rows48 = 5;
        const size_t hb48 = kv_nvfp4_bytes_per_head(hd48);
        const size_t rb48 = kv_nvfp4_bytes_per_row(nkv48, hd48);
        std::vector<float> hk48((size_t) rows48 * nkv48 * hd48), hv48((size_t) rows48 * nkv48 * hd48);
        for (float& x : hk48) x = nd(rng);
        for (float& x : hv48) x = nd(rng);
        std::vector<uint8_t> rk48((size_t) rows48 * rb48, 0), rv48((size_t) rows48 * rb48, 0);
        for (int t = 0; t < rows48; ++t) {
            for (int h = 0; h < nkv48; ++h) {
                const size_t fo = ((size_t) t * nkv48 + h) * hd48;
                const size_t bo = ((size_t) t * nkv48 + h) * hb48;
                kv_nvfp4_quantize_head_host(hk48.data() + fo, hd48, rk48.data() + bo);
                kv_nvfp4_quantize_head_host(hv48.data() + fo, hd48, rv48.data() + bo);
            }
        }
        float *dk48 = nullptr, *dv48 = nullptr;
        uint8_t *dqk48 = nullptr, *dqv48 = nullptr;
        ck(cudaMalloc(&dk48, hk48.size() * 4), "m");
        ck(cudaMalloc(&dv48, hv48.size() * 4), "m");
        ck(cudaMalloc(&dqk48, rk48.size()), "m");
        ck(cudaMalloc(&dqv48, rv48.size()), "m");
        ck(cudaMemcpy(dk48, hk48.data(), hk48.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dv48, hv48.data(), hv48.size() * 4, cudaMemcpyHostToDevice), "c");
        q4_kv_store_nvfp4(dk48, dv48, dqk48, dqv48, nkv48, hd48, 0, 2, st);
        const long long p48 = 2;
        ck(cudaMemcpyAsync(d_at, &p48, sizeof(p48), cudaMemcpyHostToDevice, st), "c");
        q4_kv_store_nvfp4_at(dk48 + (size_t) 2 * nkv48 * hd48, dv48 + (size_t) 2 * nkv48 * hd48,
                             dqk48, dqv48, nkv48, hd48, d_at, rows48 - 2, 0, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<uint8_t> gk48(rk48.size()), gv48(rv48.size());
        ck(cudaMemcpy(gk48.data(), dqk48, rk48.size(), cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(gv48.data(), dqv48, rv48.size(), cudaMemcpyDeviceToHost), "c");
        cudaFree(dk48); cudaFree(dv48); cudaFree(dqk48); cudaFree(dqv48);
        if (gk48 != rk48 || gv48 != rv48) {
            std::fprintf(stderr, "FAIL kv_nvfp4: head_dim=48 GPU store mismatch vs CPU host reference\n");
            std::exit(1);
        }
    }
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_knv);
    cudaFree(d_vnv);
    cudaFree(d_at);
}
} // namespace

int main() {
    std::mt19937 rng(7983);
    cudaStream_t stream;
    ck(cudaStreamCreate(&stream), "create stream");
    test_kv_nvfp4(rng, stream);
    ck(cudaStreamDestroy(stream), "destroy stream");
    std::puts("PASS NVFP4 G16: 2032 FP16 pairs, direct and device positions, ring wrap, head dimensions 256 and 48");
}
