// A rejected draft must leave the same recurrence as consuming the first token alone.
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include "qwen4_gdn_prompt.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

namespace {
constexpr int channels = 8192, state_size = 32 * 128 * 128;

struct Buffers {
    float proj[8 * channels], conv[4 * channels], past[3 * channels], qkv[8 * channels];
    float alpha[256], beta[256], dt[32], decay[32], state[state_size];
    float z[32768], norm[128], out[32768], saved_conv[7 * state_size], saved_state[7 * state_size];
};

void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

void reference(Buffers& b, int rows) {
    using namespace strata::poly;
    conv4_silu(b.proj, b.past, b.conv, b.qkv, channels, rows, nullptr, b.saved_conv, state_size, (1u << (rows - 1)) - 1);
    gdn_step(b.qkv, b.alpha, b.beta, b.dt, b.decay, b.state, b.z, b.norm, b.out, 128, 32, 16, rows,
             1.e-6f, nullptr, b.saved_state, state_size, (1u << (rows - 1)) - 1, true);
}
// Same error bounds as upstream qsa_gdn_opt_test, with the separate projections
// and scratch size used by Atomic. Exercise a full chunk and a partial final one.
void test_chunk16() {
    using namespace strata::poly;
    constexpr int max_rows = 33, hidden = 4096;
    struct Prompt {
        float proj[max_rows * channels], conv[4 * channels], past[3 * channels], work[max_rows * channels];
        float alpha[max_rows * 32], beta[max_rows * 32], dt[32], decay[32], state[state_size];
        float z[max_rows * hidden], norm[128], out[max_rows * hidden];
    };
    Prompt *ref, *got;
    check(cudaMallocManaged(&ref, sizeof(Prompt)));
    check(cudaMallocManaged(&got, sizeof(Prompt)));
    std::mt19937 rng(42);
    auto fill = [&](auto& a, float sigma) {
        std::normal_distribution<float> sample(0, sigma);
        for (auto& v : a) v = sample(rng);
    };
    auto compare = [](const float* a, const float* b, int n, bool state) {
        double dot = 0, aa = 0, bb = 0;
        float err = 0, peak = 0;
        for (int i = 0; i < n; ++i) {
            dot += double(a[i]) * b[i];
            aa += double(a[i]) * a[i];
            bb += double(b[i]) * b[i];
            err = std::max(err, std::abs(a[i] - b[i]));
            peak = std::max(peak, std::abs(a[i]));
        }
        const double cosine = dot / std::sqrt(aa * bb);
        std::printf("%s max_abs=%g cosine=%.8f\n", state ? "state" : "output", err, cosine);
        if (!(cosine >= 0.9999 && err <= (state ? 0.03f : std::max(0.05f, 0.015f * peak))))
            throw std::runtime_error("chunk16 mismatch");
    };
    for (int n : {16, 33}) {
        std::memset(ref, 0, sizeof(Prompt));
        fill(ref->proj, .5f);
        fill(ref->conv, .5f);
        fill(ref->past, .5f);
        fill(ref->state, .25f);
        fill(ref->alpha, .8f);
        fill(ref->beta, .8f);
        fill(ref->dt, .5f);
        fill(ref->norm, 1.f);
        fill(ref->z, .5f);
        for (auto& v : ref->decay) v = std::uniform_real_distribution<float>(-.5f, -.1f)(rng);
        *got = *ref;
        auto run = [&](size_t bytes) {
            return q4_gdn_prompt_fused(got->proj, channels, got->z, hidden, got->alpha, got->beta, 32,
                                       got->conv, got->past, got->dt, got->decay, got->state, got->norm,
                                       got->out, got->work, bytes, 128, 32, 16, n, 1.e-6f, true, nullptr);
        };
        if (run(0)) throw std::runtime_error("accepted missing workspace");
        conv4_silu(ref->proj, ref->past, ref->conv, ref->work, channels, n, nullptr);
        gdn_step(ref->work, ref->alpha, ref->beta, ref->dt, ref->decay, ref->state, ref->z, ref->norm,
                 ref->out, 128, 32, 16, n, 1.e-6f, nullptr, nullptr, 0, 0, true);
        if (!run(size_t(n) * channels * sizeof(float))) throw std::runtime_error("chunk16 inactive");
        check(cudaDeviceSynchronize());
        if (std::memcmp(ref->past, got->past, sizeof(ref->past))) throw std::runtime_error("history mismatch");
        std::printf("chunk16 rows=%d history exact\n", n);
        compare(ref->out, got->out, n * hidden, false);
        compare(ref->state, got->state, state_size, true);
    }
    check(cudaFree(got));
    check(cudaFree(ref));
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--chunk16")) {
        test_chunk16();
        return 0;
    }
    Buffers *original, *expected, *actual;
    for (auto p : {&original, &expected, &actual}) check(cudaMallocManaged(p, sizeof(Buffers)));
    std::mt19937 rng(42);
    std::normal_distribution<float> sample(0, 0.15f);
    auto fill = [&](auto& values) {
        for (float& x : values) x = sample(rng);
    };
    std::memset(original, 0, sizeof(Buffers));
    fill(original->proj);
    fill(original->conv);
    fill(original->past);
    fill(original->alpha);
    fill(original->beta);
    fill(original->dt);
    fill(original->decay);
    fill(original->state);
    fill(original->z);
    fill(original->norm);
    if (argc == 2 && !std::strcmp(argv[1], "--shared-fuse")) {
        using namespace strata::poly;
        cudaStream_t stream;
        check(cudaStreamCreate(&stream));
        constexpr int width = 2048;
        void *plain, *packed;
        const size_t bytes = strata::kernels::native_q8_1_bytes(8 * width);
        check(cudaMallocManaged(&plain, bytes));
        check(cudaMallocManaged(&packed, bytes));
        for (int n : {1, 2, 3, 8}) {
            const int count = n * width;
            std::memcpy(expected->out, original->z, count * sizeof(float));
            std::memcpy(actual->out, original->z, count * sizeof(float));
            gemv_f32(original->conv, original->proj, expected->alpha, width, 1, 1, n, stream);
            mul_sigmoid(expected->out, expected->alpha, width, n, 1, true, stream);
            qwen4_shared_gate(original->conv, original->proj, actual->out, n, stream);
            check(cudaStreamSynchronize(stream));
            if (std::memcmp(expected->out, actual->out, count * sizeof(float)))
                throw std::runtime_error("shared gate mismatch");
            for (float limit : {0.1f, INFINITY}) {
                swiglu_clamp(original->proj, original->z, expected->out, count, limit, stream);
                strata::kernels::native_quantize_q8_1(expected->out, plain, count, 1, stream);
                qwen4_swiglu_q8(original->proj, original->z, limit, packed, count, stream);
                check(cudaStreamSynchronize(stream));
                if (std::memcmp(packed, plain, strata::kernels::native_q8_1_bytes(count)))
                    throw std::runtime_error("shared Q8_1 packing mismatch");
            }
            std::printf("shared Q8_1 and gate exact n=%d\n", n);
        }
        check(cudaStreamDestroy(stream));
        check(cudaFree(plain));
        check(cudaFree(packed));
        for (auto p : {actual, expected, original}) check(cudaFree(p));
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--expert-q8")) {
        using namespace strata::poly;
        cudaStream_t stream;
        check(cudaStreamCreate(&stream));
        constexpr int width = 512, rows = 24;
        const size_t bytes = strata::kernels::native_q8_1_bytes(width * rows);
        void *packed, *plain;
        int32_t* ids;
        check(cudaMallocManaged(&packed, bytes));
        check(cudaMallocManaged(&plain, bytes));
        check(cudaMallocManaged(&ids, rows * sizeof(int32_t)));
        ExpertScales scales{};
        for (int i = 0; i < rows; ++i) scales.e[i] = ids[i] = (i * 7) % 17;
        for (int mode : {0, 1, 2}) {
            if (mode) {
                scales.gate = original->alpha;
                scales.up = original->beta;
            }
            if (mode == 2) scales.ids = ids;
            qwen4_expert_swiglu_q8(original->proj, packed, width, rows, 0.1f, stream, scales);
            swiglu_clamp_rows(original->proj, actual->out, width, rows, 0.1f, stream, &scales);
            strata::kernels::native_quantize_q8_1(actual->out, plain, width * rows, 1, stream);
            check(cudaStreamSynchronize(stream));
            if (std::memcmp(packed, plain, bytes)) {
                std::fprintf(stderr, "expert Q8_1 differs for scale mode %d\n", mode);
                return 1;
            }
        }
        check(cudaStreamDestroy(stream));
        check(cudaFree(ids));
        check(cudaFree(plain));
        check(cudaFree(packed));
        for (auto p : {original, expected, actual}) check(cudaFree(p));
        std::puts("SwiGLU Q8_1: 24 rows x 512 match with no scales, inline and device IDs");
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--tree")) {
        using namespace strata::poly;
        const int parent[8] = {-1, 0, 0, 1, 2, 3, 4, 5};
        unsigned shape = 1u << 24;
        for (int i = 1; i < 8; ++i) shape |= unsigned(parent[i]) << (3 * i);
        auto& b = *actual;
        b = *original;
        qwen4_gdn_decode(b.proj, b.past, b.conv, b.qkv, b.alpha, b.beta, b.dt, b.decay,
                        b.state, b.z, b.norm, b.out, 8, 1.e-6f, nullptr, b.saved_conv, b.saved_state,
                        nullptr, state_size, shape);
        check(cudaDeviceSynchronize());
        for (int leaf = 0; leaf < 8; ++leaf) {
            auto& e = *expected;
            e = *original;
            int path[8], n = 0;
            for (int i = leaf; i >= 0; i = parent[i]) path[n++] = i;
            for (int i = 0; i < n; ++i) {
                const int src = path[n - i - 1];
                std::memcpy(e.proj + channels * i, original->proj + channels * src, channels * sizeof(float));
                std::memcpy(e.z + 4096 * i, original->z + 4096 * src, 4096 * sizeof(float));
                std::memcpy(e.alpha + 32 * i, original->alpha + 32 * src, 32 * sizeof(float));
                std::memcpy(e.beta + 32 * i, original->beta + 32 * src, 32 * sizeof(float));
            }
            reference(e, n);
            check(cudaDeviceSynchronize());
            if (std::memcmp(e.past, leaf == 7 ? b.past : b.saved_conv + leaf * state_size, sizeof(e.past)) ||
                std::memcmp(e.state, leaf == 7 ? b.state : b.saved_state + leaf * state_size, sizeof(e.state)) ||
                std::memcmp(e.out + 4096 * (n - 1), b.out + 4096 * leaf, 4096 * sizeof(float)))
                throw std::runtime_error("tree GDN differs from linear ancestor path");
        }
        for (auto p : {original, expected, actual}) check(cudaFree(p));
        std::puts("All eight GDN tree nodes match linear paths bytewise");
        return 0;
    }
    const bool linear = argc == 2 && !std::strcmp(argv[1], "--linear-mtp");
    for (int rows : {3, 4, 5, 6, 7, 8, 1, 2}) {
        if (linear && rows != 2 && rows != 3) continue;
        *actual = *expected = *original;
        reference(*expected, rows);
        auto& b = *actual;
        strata::poly::qwen4_gdn_decode(b.proj, b.past, b.conv, b.qkv, b.alpha, b.beta, b.dt, b.decay,
                                       b.state, b.z, b.norm, b.out, rows, 1.e-6f, nullptr,
                                       rows > 1 ? b.saved_conv : nullptr, rows > 1 ? b.saved_state : nullptr, nullptr, state_size);
        check(cudaDeviceSynchronize());
        if (std::memcmp(expected, actual, sizeof(Buffers))) throw std::runtime_error("GDN differs from reference");
    }
    reference(*original, 1);
    check(cudaDeviceSynchronize());
    if (std::memcmp(original->past, actual->saved_conv, sizeof(original->past)) ||
        std::memcmp(original->state, actual->saved_state, sizeof(original->state)))
        throw std::runtime_error("rejected draft would restore the wrong state");
    if (linear) {
        for (auto p : {original, expected, actual}) check(cudaFree(p));
        return 0;
    }
    // Compare the bytes consumed by the next projection, including the
    // half-precision scale and sum, against the separate native quantizer.
    using namespace strata::poly;
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    void *packed, *plain;
    const size_t bytes = strata::kernels::native_q8_1_bytes(channels);
    check(cudaMallocManaged(&packed, bytes));
    check(cudaMallocManaged(&plain, bytes));
    auto compare = [&](const float* values, int n, const char* error) {
        strata::kernels::native_quantize_q8_1(values, plain, n, 1, stream);
        check(cudaStreamSynchronize(stream));
        if (std::memcmp(packed, plain, strata::kernels::native_q8_1_bytes(n))) throw std::runtime_error(error);
    };
    auto& b = *actual;
    b = *original;
    *expected = b;
    reference(*expected, 2);
    check(cudaDeviceSynchronize());
    qwen4_gdn_decode(b.proj, b.past, b.conv, b.qkv, b.alpha, b.beta, b.dt, b.decay,
                     b.state, b.z, b.norm, b.out, 2, 1.e-6f, stream, b.saved_conv, b.saved_state, packed);
    compare(expected->out, channels, "packed GDN differs");
    qwen4_swiglu_q8(b.proj, b.z, 0.2f, packed, 1024, stream);
    swiglu_clamp(b.proj, b.z, b.out, 1024, 0.2f, stream);
    compare(b.out, 1024, "packed shared expert differs");
    qwen4_gate_q8(b.z, b.proj + 256, packed, channels, stream);
    mul_sigmoid(b.z, b.proj + 256, 256, 32, 512, false, stream);
    compare(b.z, channels, "packed attention differs");
    // Neither row is the continuation of the other: use unrelated histories
    // and compare both updated states and both outputs with separate calls.
    b = *original;
    for (int i = 0; i < 3 * channels; ++i) b.saved_conv[i] = sample(rng);
    for (int i = 0; i < state_size; ++i) b.saved_state[i] = sample(rng);
    *original = b;
    constexpr int width = 32 * 128;
    const size_t row_bytes = strata::kernels::native_q8_1_bytes(width);
    for (bool quantized : {false, true}) {
        b = *expected = *original;
        auto& e = *expected;
        Qwen4GdnPair ref{{e.past, e.saved_conv}, {e.state, e.saved_state}};
        for (int i = 0; i < 2; ++i)
            qwen4_gdn_decode(e.proj + i * channels, ref.past[i], e.conv, e.qkv + i * channels,
                             e.alpha + i * 32, e.beta + i * 32, e.dt, e.decay, ref.state[i],
                             e.z + i * width, e.norm, e.out + i * width, 1, 1.e-6f, stream,
                             nullptr, nullptr, quantized ? static_cast<char*>(plain) + i * row_bytes : nullptr);
        Qwen4GdnPair pair{{b.past, b.saved_conv}, {b.state, b.saved_state}};
        qwen4_gdn_decode_two_seqs(b.proj, pair, b.conv, b.qkv, b.alpha, b.beta, b.dt, b.decay,
                                 b.z, b.norm, b.out, 1.e-6f, stream, quantized ? packed : nullptr);
        check(cudaStreamSynchronize(stream));
        if (std::memcmp(expected, actual, sizeof(Buffers)) || (quantized && std::memcmp(packed, plain, bytes)))
            throw std::runtime_error("two-slot GDN differs from independent state and outputs");
    }
    std::puts("Qwen4 two-slot GDN matches separate CUDA calls (state, FP32 and Q8_1)");
    check(cudaFree(plain));
    check(cudaFree(packed));
    check(cudaStreamDestroy(stream));
    std::puts("Qwen4 packed activations match the native quantizer");
    for (auto p : {original, expected, actual}) check(cudaFree(p));
    std::puts("Qwen4 CUDA GDN and prefix checkpoints match the reference");
}
