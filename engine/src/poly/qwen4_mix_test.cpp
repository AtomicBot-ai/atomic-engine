// The fused verification mixer must preserve both FP32 and packed Q8_1 inputs.
#include "qwen4_ops.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

namespace {
constexpr int E = 2048, H = 4 * E;
struct Data {
    float r[4 * H], scale[H], add[4 * E], inject[16], gate[4 * H], norm[4 * H], out[4 * E];
};
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void same(const void* a, const void* b, size_t bytes, const char* what) {
    if (std::memcmp(a, b, bytes)) throw std::runtime_error(what);
}
// Exercise the asymmetric output strides with finite Q5_K scales.
void check_pair(cudaStream_t stream) {
    using namespace strata::kernels;
    std::mt19937 rng(43);
    unsigned char* weights;
    float *x, *ref, *got;
    void* packed;
    const size_t bytes = native_mmvq_weight_bytes(13, H, 260);
    check(cudaMallocManaged(&weights, bytes));
    check(cudaMallocManaged(&x, 4 * H * sizeof(float)));
    for (auto p : {&ref, &got}) check(cudaMallocManaged(p, 4 * 260 * sizeof(float)));
    check(cudaMallocManaged(&packed, native_q8_1_bytes(4 * H)));
    for (size_t i = 0; i < bytes; ++i) weights[i] = static_cast<unsigned char>(rng());
    for (size_t i = 0; i < bytes; i += 176) {
        weights[i + 1] = 0x20;
        weights[i + 3] = 0x24;
    }
    for (int i = 0; i < 4 * H; ++i) x[i] = float(int(rng() % 201) - 100) / 100.f;
    auto* inject = weights + native_mmvq_weight_bytes(13, H, 256);
    native_quantize_q8_1(x, packed, H, 4, stream);
    for (int n : {2, 3, 4}) {
        native_q5_k_mmvq(weights, packed, ref, H, 256, n, stream);
        native_q5_k_mmvq(inject, packed, ref + n * 256, H, 4, n, stream);
        if (!native_mmvq_pair(13, weights, inject, packed, got, got + n * 256, H, 256, n, stream, 4))
            throw std::runtime_error("Q5_K pair declined");
        check(cudaStreamSynchronize(stream));
        same(ref, got, n * 260 * sizeof(float), "paired Q5_K differs");
    }
    check(cudaFree(weights));
    check(cudaFree(packed));
    for (auto p : {x, ref, got}) check(cudaFree(p));
    std::puts("Paired Q5_K matches separate projections for widths 2 through 4");
}
}

int main(int argc, char** argv) {
    using namespace strata::poly;
    using namespace strata::kernels;
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    if (argc == 2 && !std::strcmp(argv[1], "--gr-pack")) {
        float* low;
        void *plain, *packed;
        check(cudaMallocManaged(&low, 8 * 256 * sizeof(float)));
        for (auto p : {&plain, &packed}) check(cudaMallocManaged(p, native_q8_1_bytes(8 * 256)));
        std::mt19937 rng(44);
        std::normal_distribution<float> sample(0.f, 8.f);
        for (int n : {1, 2, 3, 8}) {
            for (int i = 0; i < n * 256; ++i) low[i] = i < 32 ? 0.f : sample(rng);
            low[32] = -512.f;
            low[n * 256 - 1] = 512.f;
            qwen4_low_silu_q8(low, packed, n, stream);
            q4_run(stream, n, {{low}, Q4Op::LowSilu, n});
            native_quantize_q8_1(low, plain, n * 256, 1, stream);
            check(cudaStreamSynchronize(stream));
            same(plain, packed, native_q8_1_bytes(n * 256), "GR SiLU packing mismatch");
            std::printf("GR SiLU Q8_1 exact n=%d\n", n);
        }
        check(cudaFree(low));
        check(cudaFree(plain));
        check(cudaFree(packed));
        check(cudaStreamDestroy(stream));
        return 0;
    }
    check_pair(stream);
    if (argc == 2 && !std::strcmp(argv[1], "--pair-only")) {
        check(cudaStreamDestroy(stream));
        return 0;
    }
    Data *a, *b;
    void *plain, *packed;
    for (auto p : {&a, &b}) check(cudaMallocManaged(p, sizeof(Data)));
    for (auto p : {&plain, &packed}) check(cudaMallocManaged(p, native_q8_1_bytes(4 * H)));
    std::mt19937 rng(42);
    std::normal_distribution<float> sample;
    auto fill = [&](auto& v) { for (float& x : v) x = sample(rng); };
    fill(a->scale);
    fill(a->gate);
    fill(a->add);
    fill(a->inject);
    for (int n : {1, 2, 3, 4}) for (bool add : {false, true}) {
        fill(a->r);
        std::memcpy(b, a, sizeof(Data));
        if (add) q4_run(stream, 4*n, {{a->r, a->inject, a->add}, Q4Op::Inject, n});
        q4_run(stream, 4*n, {{a->r, a->scale, a->norm}, Q4Op::StreamNorm, n});
        native_quantize_q8_1(a->norm, plain, n*H, 1, stream);
        qwen4_stream_q8(b->r, b->scale, add ? b->add : nullptr, b->inject, b->norm, packed, n, stream);
        check(cudaDeviceSynchronize());
        same(a->r, b->r, sizeof(a->r), "residual");
        same(a->norm, b->norm, n*H*sizeof(float), "normalized streams");
        same(plain, packed, native_q8_1_bytes(n*H), "packed streams");
        q4_run(stream, n, {{a->norm, a->gate, a->out}, Q4Op::MixStreams, n});
        native_quantize_q8_1(a->out, plain, n*E, 1, stream);
        qwen4_mix_q8(b->norm, b->gate, b->out, packed, n, stream);
        check(cudaDeviceSynchronize());
        same(a->out, b->out, n*E*sizeof(float), "mixed activations");
        same(plain, packed, native_q8_1_bytes(n*E), "packed mix");
    }
    for (void* p : {static_cast<void*>(a), static_cast<void*>(b), plain, packed}) check(cudaFree(p));
    check(cudaStreamDestroy(stream));
    std::puts("Qwen4 mixer matches FP32 and Q8_1 references for widths 1 through 4");
}
