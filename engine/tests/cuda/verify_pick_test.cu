// Link with the same CUDA objects as the worker, replacing main.cpp.o.
#include "../../src/poly/verify_pick.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace strata::poly;

static void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
}

int main() {
    constexpr int vocab = 248320, rows = 4;
    float *scores, *scratch;
    Likeliest *ref, *got;
    cudaStream_t st;
    check(cudaStreamCreate(&st));
    check(cudaMallocManaged(&scores, rows * vocab * sizeof(float)));
    check(cudaMallocManaged(&scratch, 2 * kPickTiles * rows * sizeof(float)));
    check(cudaMallocManaged(&ref, rows * sizeof(Likeliest)));
    check(cudaMallocManaged(&got, rows * sizeof(Likeliest)));
    std::mt19937 gen(49);
    for (int n : {vocab - 3, vocab}) {
        std::generate_n(scores, rows * n, [&] { return float(gen() % 100000) - 100000.f; });
        scores[257] = 0.f;
        scores[n - 1] = -0.f;
        scores[n + 42] = scores[2 * n - 1] = INFINITY;
        std::fill_n(scores + 2 * n, n, NAN);
        std::fill_n(scores + 3 * n, n, -INFINITY);
        scores[3 * n] = NAN;
        for (int t = 4; t > 0; --t) {
            likeliest_rows(scores, n, t, ref, st);
            verify_pick_ids(scores, n, t, got, scratch, st);
            check(cudaStreamSynchronize(st));
            for (int i = 0; i < t; ++i) {
                if (got[i].token != ref[i].token || got[i].prob != 1.f) {
                    std::fprintf(stderr, "n=%d rows=%d row=%d got=%d ref=%d\n", n, t, i, got[i].token, ref[i].token);
                    return 1;
                }
            }
            std::generate_n(scores, t * n, [&] { return float(gen() % 100000); });
        }
    }
    check(cudaFree(got));
    check(cudaFree(ref));
    check(cudaFree(scratch));
    check(cudaFree(scores));
    check(cudaStreamDestroy(st));
    std::puts("verify_pick_ids OK");
}
