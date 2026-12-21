// Manual CUDA check for the CPU IQ mode. No model file required.
#include "cpu_iq_q81.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/isa.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace gpu = strata::kernels;
namespace cpu = strata::poly::detail;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<class T>
struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc((void**) &p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

template<int Type>
bool compare(int dim, int rows, cudaStream_t stream) {
    constexpr int outputs = 32;
    constexpr int bytes = Type == 12 ? 144 : Type == 14 ? 210 : Type == 39 ? 8 * 17 : Type == 17 ? 74 : Type == 22 ? 82 : 98;
    const int blocks = dim / 256;
    const size_t stride = gpu::native_q8_1_bytes(dim);
    std::mt19937 rng(Type * 1024 + dim);
    std::vector<uint8_t> weights(outputs * blocks * bytes);
    for (auto& b : weights) b = static_cast<uint8_t>(rng());
    if constexpr (Type == 39) {
        for (size_t b = 0; b < weights.size(); b += 17)
            weights[b] = static_cast<uint8_t>(111 + rng() % 28);
    } else for (size_t b = 0; b < weights.size(); b += bytes) {
        const uint16_t scale = static_cast<uint16_t>(0x1400 + (rng() & 1023));
        std::memcpy(&weights[b + (Type == 14 ? 208 : 0)], &scale, sizeof(scale));
        if constexpr (Type == 12) {
            const uint16_t minimum = static_cast<uint16_t>(0x1000 + (rng() & 1023));
            std::memcpy(&weights[b+2], &minimum, sizeof(minimum));
        }
    }
    // Known half ties, a zero block and varying exact binary scales. Avoid
    // ambiguous roundoff at other boundaries in the CUDA fast divide.
    std::vector<float> x(rows * dim);
    for (int i = 32; i < rows * dim; i += 32) {
        const float h = std::ldexp(1.f, -int(4 + rng() % 9));
        x[i] = 127.f * h;
        x[i + 1] = -1.5f * h;
        x[i + 2] = 2.5f * h;
        for (int j = 3; j < 32; ++j) x[i + j] = (int(rng() % 253) - 126) * h;
    }
    Device<uint8_t> w(weights.size()), q(rows * stride), groups(gpu::kMmvqIdsGroupBytes);
    Device<float> a(x.size()), y(rows * outputs);
    Device<const void*> table(1);
    Device<int32_t> ids(rows);
    check(cudaMemcpy(w.p, weights.data(), weights.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(a.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(table.p, &w.p, sizeof(w.p), cudaMemcpyHostToDevice));
    check(cudaMemsetAsync(ids.p, 0, rows * sizeof(int32_t), stream));
    gpu::native_quantize_q8_1(a.p, q.p, dim, rows, stream);
    const gpu::MmvqIds jobs{table.p, ids.p, 0, q.p, stride, 1, y.p, outputs, false, rows > 1 ? groups.p : nullptr};
    if (!gpu::native_mmvq_ids(Type, jobs, rows, dim, outputs, stream)) throw std::runtime_error("IQ kernel unavailable");
    check(cudaStreamSynchronize(stream));
    std::vector<float> expected(rows * outputs);
    check(cudaMemcpy(expected.data(), y.p, expected.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<cpu::IqQ81Block> packed(rows * blocks);
    std::vector<const void*> ptr(rows);
    for (int i = 0; i < rows; ++i) {
        cpu::quantize_iq_q81(x.data() + i * dim, packed.data() + i * blocks, dim);
        ptr[i] = packed.data() + i * blocks;
    }
    int diff = 0;
    if constexpr (Type == 39 || Type == 12 || Type == 14) {
        std::vector<float> actual(expected.size());
        if constexpr (Type == 12 || Type == 14)
            cpu::nano_k_avx2(Type, dim, rows, actual.data(), outputs, weights.data(), ptr.data());
        else cpu::nano_mxfp4_avx2(dim, rows, actual.data(), outputs, weights.data(), ptr.data());
        for (size_t i = 0; i < expected.size(); ++i)
            if (std::memcmp(&actual[i], &expected[i], sizeof(float))) ++diff;
    } else for (int k = 0; k < outputs; ++k) {
        const auto* row = weights.data() + k * blocks * bytes;
        float actual[6];
        if (rows == 1) cpu::iq_q81_one<Type>(dim, actual, row, ptr[0]);
        else cpu::iq_q81_rows<Type>(dim, rows, actual, row, ptr.data());
        for (int i = 0; i < rows; ++i) {
            float solo;
            cpu::iq_q81_one<Type>(dim, &solo, row, ptr[i]);
            if (actual[i] != solo || actual[i] != expected[i * outputs + k]) ++diff;
        }
    }
    std::printf("type %d dim %d rows %d: %d / %d different\n", Type, dim, rows, diff, rows * outputs);
    return diff == 0;
}

// Exercise all sixteen possible patterns within a 32-code group. Shared
// rows contribute disjoint octets so a mask from just one row cannot pass.
int nano_iq2s() {
#ifndef STRATA_POLY_HAVE_CPU_IQ8_VNNI
    return 77;
#else
    if (!strata::quant::isa_ok(strata::quant::Isa::AvxVnni)) return 77;
    std::mt19937 rng(95);
    int checked = 0;
    for (int n : {768, 4096}) {
        int blocks = n/256;
        constexpr int tile = cpu::NanoIq2sTile;
        std::vector<uint8_t> weights(tile * blocks * 82);
        std::vector<cpu::IqQ81Block> x(5*blocks);
        std::vector<uint8_t> mask(n/32);
        for (int rows = 1; rows <= 5; ++rows) {
            const void* a[5];
            for (int t = 0; t < rows; ++t) a[t] = x.data() + t*blocks;
            for (int pattern = 0; pattern < 16; ++pattern) {
                for (auto& b : weights) b = static_cast<uint8_t>(rng());
                for (int i = 0; i < tile * blocks; ++i) {
                    const uint16_t scale = static_cast<uint16_t>(0x1400 + (rng() & 1023));
                    std::memcpy(&weights[i*82], &scale, sizeof(scale));
                }
                int skipped = 0;
                for (int g = 0; g < n/32; ++g) {
                    const int bits = (pattern + g) & 15;
                    for (int j = 0; j < 4; ++j) {
                        bool live = (bits & (1 << j)) != 0;
                        if (!live) ++skipped;
                        for (int t = 0; t < rows; ++t) {
                            auto& b = x[t*blocks+g/8];
                            b.scale[g%8] = (t+1) * 0.03125f;
                            for (int k = 0; k < 8; ++k)
                                b.qs[(g%8)*32 + j*8 + k] = live && t == (j+g)%rows ?
                                    static_cast<int8_t>(k ? int(rng()%255)-127 : 127) : 0;
                        }
                    }
                }
                if (cpu::nano_iq2s_mask(n, rows, a, mask.data()) != skipped) return 1;
                for (int g = 0; g < n/32; ++g)
                    if (mask[g] != ((pattern+g)&15)) return 1;
                float gold[5*tile], dense[5*tile], sparse[5*tile], avx2[5*tile];
                for (int t = 0; t < rows; ++t)
                    for (int k = 0; k < tile; ++k)
                        cpu::iq_q81_one<22>(n, gold+t*tile+k, weights.data()+k*blocks*82, a[t]);
                cpu::nano_iq2s_vnni(n, rows, dense, tile, weights.data(), a, nullptr);
                cpu::nano_iq2s_vnni(n, rows, sparse, tile, weights.data(), a, mask.data());
                cpu::nano_iq2s_avx2(n, rows, avx2, tile, weights.data(), a, mask.data());
                for (const float* actual : {dense, sparse, avx2}) {
                    if (std::memcmp(gold, actual, rows*tile*sizeof(float))) return 1;
                    checked += rows*tile;
                }
            }
        }
    }
    std::printf("Nano IQ2_S: %d bitwise matches, all 16 masks, 1..5 rows\n", checked);
    return 0;
#endif
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::strcmp(argv[1], "--nano-iq2s") == 0) return nano_iq2s();
    int devices = 0;
    if (!strata::quant::isa_ok(strata::quant::Isa::Avx2) || cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    bool ok = true;
    if (argc == 2 && std::strcmp(argv[1], "--nano-q4km") == 0) {
        for (int rows : {1, 5}) {
            ok &= compare<12>(768, rows, stream);
            ok &= compare<12>(4096, rows, stream);
            ok &= compare<14>(4096, rows, stream);
        }
        check(cudaStreamDestroy(stream));
        return ok ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--nano-mxfp4") == 0) {
        for (int rows : {1, 5}) {
            ok &= compare<39>(768, rows, stream);
            ok &= compare<39>(4096, rows, stream);
        }
        check(cudaStreamDestroy(stream));
        return ok ? 0 : 1;
    }
    for (int rows : {1, 6}) {
        ok &= compare<17>(2048, rows, stream);
        ok &= compare<22>(2048, rows, stream);
        ok &= compare<22>(512, rows, stream);
        ok &= compare<18>(512, rows, stream);
    }
    check(cudaStreamDestroy(stream));
    return ok ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
