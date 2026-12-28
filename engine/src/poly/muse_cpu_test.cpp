// Focused round-trip and numeric check for the dense Muse CPU/CUDA split.
// Integer multiples of powers of two make the reference independent of
// floating-point reduction order. Deliberately poison the stored Q8_1 sum.
#include "muse_cpu.hpp"
#include "strata/quant/isa.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

namespace strata::poly {
void muse_unpack(const void*, void*, int, int, void*);
}

int main() {
    using namespace strata;
    namespace muse = strata::poly::muse;
    if (!quant::isa_ok(quant::Isa::AvxVnni)) return 77;
    constexpr int width = 768, channels = 16, groups = width / 32, blocks = width / 256;
    std::mt19937 rng(194);
    std::vector<uint8_t> w(channels * blocks * 136), x(8 * groups * 36);
    for (auto& b : w) b = uint8_t(rng());
    for (auto& b : x) b = uint8_t(int(rng() % 11) - 5);
    for (int i = 0; i < channels * blocks; ++i) {
        w[i * 136] = 0;
        w[i * 136 + 1] = uint8_t(0x34 + 4 * (i % 3)); // .25, .5, 1
    }
    for (int i = 0; i < groups * 8; ++i) {
        x[i * 36] = 0;
        x[i * 36 + 1] = uint8_t(i % 2 ? 0x38 : 0x3c);
        x[i * 36 + 2] = x[i * 36 + 3] = 0xff;
    }
    std::vector<muse::Tile> tiles(channels / 8 * blocks);
    std::vector<muse::Input> inputs(groups * 8);
    muse::pack(tiles.data(), w.data(), width, 0, channels);
    muse::prepare(inputs.data(), x.data(), groups * 8);
    for (int n : {1, 2, 3, 8}) {
        std::vector<float> out(n * channels);
        muse::mul(tiles.data(), inputs.data(), out.data(), width, channels, n, 0, channels);
        for (int t = 0; t < n; ++t) for (int r = 0; r < channels; ++r) {
            double ref = 0;
            for (int g = 0; g < groups; ++g) {
                int i = r * blocks + g / 8, j = g % 8;
                auto* p = w.data() + i * 136;
                auto* a = x.data() + (t * groups + g) * 36 + 4;
                int s = (p[4 + j/2] >> (4*(j%2))) & 15;
                s += 16 * ((p[2 + j/4] >> (2*(j%4))) & 3) - 32;
                for (int k = 0; k < 32; ++k) {
                    int q = (p[8 + 16*j + k%16] >> (4 * (k/16))) & 15;
                    ref += int8_t(a[k]) * kvalues_iq4nl[q] * s * (1 << (i % 3)) * .25 * (g%2 ? .5 : 1.);
                }
            }
            if (out[t * channels + r] != ref) {
                std::fprintf(stderr, "Muse FFN: n=%d row=%d ch=%d got=%g expected=%g\n",
                             n, t, r, out[t * channels + r], ref);
                return 1;
            }
        }
    }
    void *src = nullptr, *dst = nullptr;
    const size_t bytes = tiles.size() * sizeof(muse::Tile);
    std::vector<uint8_t> restored(w.size());
    if (cudaMalloc(&src, bytes) || cudaMalloc(&dst, w.size()) ||
        cudaMemcpy(src, tiles.data(), bytes, cudaMemcpyHostToDevice)) return 2;
    poly::muse_unpack(src, dst, width, channels, nullptr);
    if (cudaMemcpy(restored.data(), dst, w.size(), cudaMemcpyDeviceToHost)) return 3;
    cudaFree(dst);
    cudaFree(src);
    if (restored != w) return 4;
    std::puts("Muse IQ4_XS: CPU products match scalar, CUDA unpack matches original bytes");
}
