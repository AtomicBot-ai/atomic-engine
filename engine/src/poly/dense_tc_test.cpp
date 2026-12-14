// DenseTc uses row-major weights and a column-major cuBLAS view. Check
// individual products, asymmetric scaled pairs and a denied allocation.
#include "dense_tc.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T> T* buffer(int n) {
    T* p = nullptr;
    require(cudaMallocManaged(&p, size_t(n) * sizeof(T)) == cudaSuccess, "managed buffer");
    return p;
}
}

int main() try {
    using strata::poly::DenseTc;
    constexpr int n = 129, k = 256, m = 64, m2 = 32, bf16 = 30;
    cudaStream_t stream;
    cublasHandle_t blas;
    require(cudaStreamCreate(&stream) == cudaSuccess && cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS &&
            cublasSetStream(blas, stream) == CUBLAS_STATUS_SUCCESS, "CUDA stream or cuBLAS");
    DenseTc tc(size_t(1024) << 20), denied(SIZE_MAX);
    require(!tc.supported(bf16, k, m, 127) && tc.supported(bf16, k, m, n), "batch threshold");
    auto* a = buffer<uint16_t>(m * k);
    auto* x = buffer<float>(n * k + 1);
    auto* y = buffer<float>(n * m);
    auto* z = buffer<float>(n * m2);
    for (int i = 0; i < m * k; ++i) a[i] = i / k == i % k ? 0x3f80 : 0;
    for (int i = 0; i <= n * k; ++i) x[i] = float(i % 193 - 96);
    y[0] = 123.f;
    require(!denied.mul(blas, bf16, a, k, m, x, y, n, stream) && !denied.has_scratch() && y[0] == 123.f,
            "VRAM floor");
    require(tc.mul(blas, bf16, a, k, m, x + 1, y, n, stream), "single");
    require(cudaStreamSynchronize(stream) == cudaSuccess, "single sync");
    for (int i = 0; i < n * m; ++i)
        require(y[i] == x[1 + i / m * k + i % m], "unaligned single mismatch");
    require(tc.mul_pair(blas, bf16, a, 2.f, m, bf16, a, -.5f, m2, k, x, y, z, n, stream), "pair");
    require(cudaStreamSynchronize(stream) == cudaSuccess, "pair sync");
    for (int i = 0; i < n * m; ++i) require(y[i] == 2.f * x[i / m * k + i % m], "first mismatch");
    for (int i = 0; i < n * m2; ++i) require(z[i] == -.5f * x[i / m2 * k + i % m2], "second mismatch");
    tc.release();
    require(!tc.has_scratch(), "scratch retained");
    cudaFree(a);
    cudaFree(x);
    cudaFree(y);
    cudaFree(z);
    cublasDestroy(blas);
    cudaStreamDestroy(stream);
    std::puts("DenseTc exact single and pair, batch threshold, VRAM floor and release passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
