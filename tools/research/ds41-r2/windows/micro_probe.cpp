// Standalone Windows probe. Uses the original DS41MH01 file, no model shards.
#include "dsv41_micro_predictor.hpp"
#include "dsv41_phase.hpp"
#include "dsv41_kernels.hpp"
#include <cuda_runtime.h>
#include <memory>
#include <vector>

using namespace strata::poly;

static void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    auto head = std::make_unique<Ds41MicroPredictor>(argv[1], "40");
    const auto mode = Ds41Phase::parse("both", argv[1], "40", false);
    if (!Ds41Phase::active(mode, 0) || !Ds41Phase::active(mode, 1)) return 3;
    unsigned omitted = 0, signature = 0;
    const float weights[] = {0.4f, 0.25f, 0.15f, 0.1f, 0.07f, 0.03f};
    for (int l = 0; l < 40; ++l) {
        int ids[6];
        float x[5120];
        for (int j = 0; j < 6; ++j) ids[j] = (l * 17 + j * 37) % 384;
        for (int i = 0; i < 5120; ++i) x[i] = float((i * 7 + l * 3) % 103 - 51) / 32;
        const unsigned mask = Ds41Phase::mask(*head, x, l, ids, weights);
        if (head->threshold(l) != 0.3330230712890625f || mask >= 63) return 4;
        for (int i = 0; i < 6; ++i) omitted += (mask >> i) & 1u;
        signature = signature * 31u + mask;
    }
    if (!omitted) return 5;
    std::printf("B40 layers=40 both=1 omitted=%u/240 signature=%08x\n", omitted, signature);

    // Compare the optional device operation against both host exp implementations.
    constexpr int width = 2048, rows = 36, count = width * rows;
    constexpr float clip = 7.f;
    std::vector<float> in(count * 2), out(count);
    for (int i = 0; i < 2 * count; ++i) in[i] = float((i * 109) % 20003 - 10001) / 1024;
    float *src, *dst;
    check(cudaMalloc(&src, sizeof(float) * in.size()));
    check(cudaMalloc(&dst, sizeof(float) * out.size()));
    check(cudaMemcpy(src, in.data(), sizeof(float) * in.size(), cudaMemcpyHostToDevice));
    ds41_r2_swiglu(src, dst, width, rows, clip, nullptr);
    check(cudaGetLastError());
    check(cudaMemcpy(out.data(), dst, sizeof(float) * out.size(), cudaMemcpyDeviceToHost));
    check(cudaFree(dst));
    check(cudaFree(src));
    int native = 0, wide = 0;
    for (int i = 0; i < count; ++i) {
        int j = i + i / width * width;
        float g = std::min(in[j], clip), u = std::clamp(in[j+width], -clip, clip);
        native += out[i] != g / (1.f + std::exp(-g)) * u;
        wide += out[i] != g / (1.f + float(std::exp(-double(g)))) * u;
    }
    std::printf("SwiGLU values=%d native_diff=%d wide_diff=%d\n", count, native, wide);
    return wide ? 6 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
