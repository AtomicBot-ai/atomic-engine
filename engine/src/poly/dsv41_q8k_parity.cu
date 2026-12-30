// Standalone x86/CUDA check against the release worker's actual objects.
// From the engine directory, use the same nvcc architecture as the build:
// nvcc -std=c++20 -DSTRATA_DS41_R2_CUDA=1 -Iinclude -Isrc/poly -arch=native
//   src/poly/dsv41_q8k_parity.cu OUT/CMakeFiles/strata_poly_kernels.dir/src/poly/dsv41_q8k.cu.o
//   OUT/libstrata_quant.a -o dsv41_q8k_parity
// Run without arguments for all five formats or pass a single GGML type ID.
#include "dsv41_hybrid.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#define GGML_COMMON_DECL_C
#include "strata/quant/strata-quant-common.h"
#include <cuda_runtime.h>

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace strata::poly;
namespace q = strata::quant;
using H = Dsv41Hybrid;
using q::Type;
constexpr unsigned seed = 0x41d51214;

void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

template<class Block>
size_t exercise(Type type, bool gate_up, cudaStream_t stream) {
    const int id = int(type);
    const int n = gate_up ? H::width : H::hidden;
    const int cols = gate_up ? 2 * H::hidden : H::width;
    const int nb = n / QK_K;
    const int matrix = cols * nb;
    const auto* dot = q::dot_kernel(type, q::Arith::Avx2, q::Isa::Avx2);
    const auto* act = q::act_kernel(Type::Q8_K, q::Arith::Avx2, q::Isa::Avx2);
    if (!H::extended_type(id) || !dot || dot->isa != q::Isa::Avx2 || dot->act != Type::Q8_K ||
        !act || act->isa != q::Isa::Avx2 || q::row_bytes(id, n) != nb * sizeof(Block))
        throw std::runtime_error("missing AVX2 Q8_K reference or wrong block geometry");

    // Randomize every index, scale and sign field, then constrain the fp16
    // factors to finite values. Two different experts expose stale route bases.
    std::mt19937 rng(seed + id + n);
    std::vector<Block> w(2 * matrix);
    for (auto& b : w) {
        auto* bytes = reinterpret_cast<uint8_t*>(&b);
        for (size_t i = 0; i < sizeof(b); ++i) bytes[i] = uint8_t(rng());
        b.d = uint16_t(0x1000 + rng() % 0x2000);
        if constexpr (requires { b.dmin; }) b.dmin = uint16_t(0x1000 + rng() % 0x2000);
    }
    std::vector<block_q8_K> a(nb * H::max_routes);
    std::vector<float> input(n);
    for (int r = 0; r < H::max_routes; ++r) {
        for (float& x : input) x = float(int(rng() % 65537) - 32768) / 8192.f;
        act->fn(input.data(), a.data() + r * nb, n);
    }
    // Exercise wraparound on byte negation and the all-zero block.
    auto& edge = a[0];
    edge.bsums[0] += -128 - int(edge.qs[0]);
    edge.qs[0] = -128;
    a[nb + 1] = {};

    Device<Block> dw(w.size());
    Device<block_q8_K> da(a.size());
    std::vector<float> out((H::max_routes + 1) * cols);
    Device<float> dy(out.size());
    check(cudaMemcpyAsync(dw.p, w.data(), w.size() * sizeof(Block), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(da.p, a.data(), a.size() * sizeof(block_q8_K), cudaMemcpyHostToDevice, stream));
    const auto* base = reinterpret_cast<const uint8_t*>(dw.p);
    Ds41RouteWeights routes{};
    const auto expert = [](int r) { return (r / 3) % 2; };
    for (int r = 0; r < H::max_routes; ++r)
        routes.ptr[r] = base + expert(r) * matrix * sizeof(Block);

    size_t checked = 0, mismatches = 0;
    enum class Path { Verify, Prompt, Routes };
    const auto run = [&](Path path, int rows, int first = 0) {
        const bool packed = path == Path::Routes;
        const bool prompt = path == Path::Prompt;
        const auto* src = da.p + first * nb;
        const size_t bytes = (rows + 1) * cols * sizeof(float);
        check(cudaMemsetAsync(dy.p, 0xff, bytes, stream));
        bool launched;
        if (packed) launched = ds41_ordered_routes(gate_up, id, routes, src, dy.p, rows, stream);
        else if (gate_up) launched = ds41_gate_up_q8k(id, base, src, dy.p, rows, !prompt, stream);
        else if (prompt) launched = ds41_prompt_down_q8k(id, base, src, dy.p, rows, H::prompt_tile + 7, stream);
        else launched = ds41_down_q8k(id, base, src, dy.p, rows, true, stream);
        if (!launched) throw std::runtime_error("ordered projection rejected a supported format");
        check(cudaGetLastError());
        check(cudaMemcpyAsync(out.data(), dy.p, bytes, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (int r = 0; r < rows; ++r) {
            const Block* weights = w.data() + (packed ? expert(r) * matrix : 0);
            for (int j = 0; j < cols; ++j) {
                float want;
                dot->fn(n, &want, weights + j * nb, a.data() + (first + r) * nb);
                const float got = out[r * cols + j];
                ++checked;
                if (std::isfinite(want) && std::bit_cast<uint32_t>(want) == std::bit_cast<uint32_t>(got)) continue;
                if (++mismatches <= 4)
                    std::fprintf(stderr, "type=%d n=%d path=%s rows=%d row=%d col=%d avx2=%08x cuda=%08x\n",
                                 id, n, packed ? "routes" : prompt ? "prefill" : "verify", rows, r, j,
                                 std::bit_cast<uint32_t>(want), std::bit_cast<uint32_t>(got));
            }
        }
        for (int j = 0; j < cols; ++j)
            if (std::bit_cast<uint32_t>(out[rows * cols + j]) != 0xffffffffu)
                throw std::runtime_error("projection wrote past last row");
    };
    for (int rows = 1; rows <= 6; ++rows) run(Path::Verify, rows);
    run(Path::Prompt, H::prompt_tile);
    run(Path::Prompt, 7, H::prompt_tile);
    run(Path::Routes, H::max_routes);
    std::printf("type=%d dot=%s projection=%s n=%d cols=%d verify=1..6 prefill=16+7 routes=%d floats=%zu mismatches=%zu\n",
                id, dot->name, gate_up ? "gate_up" : "down", n, cols, H::max_routes, checked, mismatches);
    return mismatches;
}

int main_impl(int only) {
    if (!q::isa_ok(q::Isa::Avx2)) throw std::runtime_error("AVX2 + FMA + F16C required");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    std::printf("device=%s sm=%d%d seed=0x%x\n", prop.name, prop.major, prop.minor, seed);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    size_t errors = 0;
    const auto test = [&]<class Block>(Type type) {
        if (only && only != int(type)) return;
        errors += exercise<Block>(type, true, stream);
        errors += exercise<Block>(type, false, stream);
    };
    test.operator()<block_q2_K>(Type::Q2_K);
    test.operator()<block_q3_K>(Type::Q3_K);
    test.operator()<block_q4_K>(Type::Q4_K);
    test.operator()<block_iq1_s>(Type::IQ1_S);
    test.operator()<block_iq2_s>(Type::IQ2_S);
    check(cudaStreamDestroy(stream));
    std::printf("ordered Q8_K parity %s mismatches=%zu\n", errors ? "FAIL" : "PASS", errors);
    return errors ? 1 : 0;
}
} // namespace

int main(int argc, char** argv) {
    const int only = argc == 2 ? std::atoi(argv[1]) : 0;
    if (argc > 2 || (argc == 2 && !Dsv41Hybrid::extended_type(only))) return 2;
    try { return main_impl(only); }
    catch (const std::exception& ex) {
        std::fprintf(stderr, "ordered Q8_K parity error: %s\n", ex.what());
        return 1;
    }
}
