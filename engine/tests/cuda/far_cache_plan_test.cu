// Standalone CUDA check for the 256-expert direct cache. Link against the same
// poly objects as the worker, replacing main.cpp.o with this translation unit.
#include "strata/poly/far_cache.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace strata::poly;

namespace {
void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "far_cache_plan failed at line %d\n", line);
        std::exit(1);
    }
}
#define CHECK(cond) check((cond), __LINE__)

struct State {
    void *slots[256], *far[256], *tab[256], *spare[2];
    int32_t ids[128];
    float scores[256];
    FarFetch fetch[128];
    int available, count;
    uint4 cache[3], stage[128];
};
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    State* s;
    uint4* host;
    cudaStream_t st;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaMallocManaged(&s, sizeof(State)) == cudaSuccess);
    CHECK(cudaHostAlloc(&host, 256 * sizeof(uint4), cudaHostAllocMapped) == cudaSuccess);
    uint4* mirror;
    CHECK(cudaHostGetDevicePointer(&mirror, host, 0) == cudaSuccess);
    std::memset(s, 0, sizeof(*s));
    for (int e = 0; e < 256; ++e) {
        host[e] = make_uint4(e, e + 1, e + 2, e + 3);
        s->far[e] = mirror + e;
    }
    const auto run = [&](int n, int misses) {
        far_cache_plan(s->slots, s->far, s->ids, n, reinterpret_cast<uint8_t*>(s->stage), sizeof(uint4),
                       s->tab, s->fetch, &s->count, s->scores, s->available ? s->spare : nullptr, &s->available, st);
        far_pull(s->fetch, &s->count, n, sizeof(uint4), st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        CHECK(s->count == misses);
        for (int j = 0; j < n; ++j) {
            const int e = s->ids[j];
            CHECK(s->tab[e] && !std::memcmp(s->tab[e], host + e, sizeof(uint4)));
        }
    };
    s->available = 2;
    s->spare[0] = s->cache;
    s->spare[1] = s->cache + 1;
    s->slots[0] = s->cache + 2;
    s->cache[2] = host[0];
    s->ids[0] = 0;
    s->ids[1] = 1;
    s->ids[2] = s->ids[3] = 255;
    run(4, 2);
    CHECK(s->available == 0 && s->scores[255] == 2 && s->slots[255] == s->cache + 1);
    run(4, 0);
    // All residents are protected even though one new expert is much hotter.
    for (int i = 4; i < 128; ++i) s->ids[i] = 3;
    run(128, 1);
    CHECK(!s->slots[3] && s->slots[0] && s->slots[1] && s->slots[255]);
    // Only expert 1 is eligible for eviction. A single hit does not beat its score.
    s->ids[1] = 4;
    run(3, 1);
    CHECK(!s->slots[4] && s->slots[1]);
    s->ids[1] = 3;
    run(3, 1);
    CHECK(s->slots[3] == s->cache && !s->slots[1]);
    // More misses than victims. Every unique expert must still be fetched once.
    for (int i = 0; i < 128; ++i) s->ids[i] = i + 5;
    run(128, 128);
    run(1, 1);
    CHECK(cudaFreeHost(host) == cudaSuccess);
    CHECK(cudaFree(s) == cudaSuccess);
    CHECK(cudaStreamDestroy(st) == cudaSuccess);
    std::puts("far_cache_plan OK");
}
