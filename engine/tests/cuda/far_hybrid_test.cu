// Standalone Qwen4 CUDA check. Link like far_cache_plan_test.cu, in place of main.cpp.o.
#include "strata/poly/far_cache.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

using namespace strata::poly;

namespace {
constexpr int kUsed = 8, kRows = 15, kPicks = kUsed * kRows, kDim = 64;
const char* scenario = "setup";
#define CHECK(cond) do { if (!(cond)) { \
    std::fprintf(stderr, "far_hybrid (%s) line %d: %s\n", scenario, __LINE__, #cond); \
    std::exit(1); \
} } while (0)

struct State {
    void *slots[256], *far[256], *tab[256], *spare[2];
    uint4 cache[kUsed + 2], stage[kPicks], zero;
    int32_t ids[kPicks];
    float scores[256], weights[kPicks], x[kRows * kDim], acc[kRows * kDim];
    int32_t uses[256];
    FarFetch fetch[kPicks];
    int available, count;
    uint32_t seq[2];
};

struct Host {
    ExpertBell bell;
    float hx[kRows * kDim], hy[kRows * kDim];
    uint4 mirror[256];
};

struct Miss {
    int pick, expert;
    float prior;
};

// A toy expert multiplies its input by the first word of its slot. Use the actual
// lookup table for all eight picks, so a CPU job must contribute zero here.
__global__ void gpu_sum(const State* s, float* acc) {
    const int row = blockIdx.x, i = row * kDim + threadIdx.x;
    float sum = 0;
    for (int k = row * kUsed; k < (row + 1) * kUsed; ++k) {
        const auto* slot = static_cast<const uint4*>(s->tab[s->ids[k]]);
        sum += slot->x * s->weights[k] * s->x[i];
    }
    acc[i] = sum;
}
}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    cudaStream_t st;
    State* s;
    Host *h, *mapped;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaMallocManaged(&s, sizeof(State)) == cudaSuccess);
    CHECK(cudaHostAlloc(&h, sizeof(Host), cudaHostAllocMapped) == cudaSuccess);
    CHECK(cudaHostGetDevicePointer(&mapped, h, 0) == cudaSuccess);
    std::memset(s, 0, sizeof(*s));
    std::memset(h, 0, sizeof(*h));
    for (int e = 0; e < 256; ++e) {
        h->mirror[e] = make_uint4(e + 1, e + 2, e + 3, e + 4);
        s->far[e] = mapped->mirror + e;
    }

    uint32_t rings = 0;
    int layer = 10;
    const auto run = [&](const char* name, int rows, std::initializer_list<Miss> misses,
                         std::initializer_list<int> cpu_picks, int free_slots = 0, int min_fetch = 1) {
        scenario = name;
        const int rr = rows * kUsed, n = rows * kDim, jobs = int(cpu_picks.size());
        // Reset the cache, but keep the bell, both sequence words and the last CPU answer.
        std::memset(s->slots, 0, sizeof(s->slots));
        std::memset(s->scores, 0, sizeof(s->scores));
        std::memset(s->stage, 0, sizeof(s->stage));
        std::fill_n(s->uses, 256, 7);
        std::fill_n(h->hx, n, -1.f);
        s->available = free_slots;
        for (int j = 0; j < free_slots; ++j) s->spare[j] = s->cache + kUsed + j;
        for (int k = 0; k < rr; ++k) {
            s->ids[k] = k % kUsed;
            s->weights[k] = (k + 1) / 128.f;
        }
        for (auto m : misses) {
            s->ids[m.pick] = m.expert;
            s->scores[m.expert] = m.prior;
        }
        for (int k = 0; k < rr; ++k) {
            const int e = s->ids[k];
            if (e < kUsed) {
                s->cache[e] = h->mirror[e];
                s->slots[e] = s->cache + e;
            }
        }
        ++layer;
        for (int i = 0; i < n; ++i) s->x[i] = float(layer + i / kDim + i % 16);
        const FarHybrid hybrid{&mapped->bell, s->seq, s->x, mapped->hx, s->weights, &s->zero,
                               layer, kDim, 2, min_fetch};
        far_cache_plan(s->slots, s->far, s->ids, rr, reinterpret_cast<uint8_t*>(s->stage), sizeof(uint4),
                       s->tab, s->fetch, &s->count, s->scores, free_slots ? s->spare : nullptr,
                       &s->available, st, &hybrid, s->uses);
        far_pull(s->fetch, &s->count, rr, sizeof(uint4), st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);

        for (int k = 0; k < rr; ++k) CHECK(s->weights[k] == (k + 1) / 128.f);
        for (int e = 0; e < 256; ++e)
            CHECK(s->uses[e] == 7 + std::count(s->ids, s->ids + rr, e));
        ExpertBell& b = h->bell;
        if (jobs) ++rings;
        CHECK(b.ring == rings && s->seq[0] == rings && s->seq[1] == (jobs ? rings : 0));
        bool cpu[256] = {}, fetched[256] = {};
        if (jobs) {
            CHECK(b.n == jobs && b.rows == rows && b.layer == layer);
            for (int i = 0; i < n; ++i)
                CHECK(h->hx[i] == ((jobs > 1 || i / kDim == b.row[0]) ? s->x[i] : -1.f));
            std::memset(h->hy, 0, n * sizeof(float));
            for (int j = 0; j < jobs; ++j) {
                const int e = b.e[j];
                int pick = -1;
                for (int k : cpu_picks) if (s->ids[k] == e) pick = k;
                CHECK(pick >= 0 && !cpu[e]);
                CHECK(b.row[j] == pick / kUsed && b.w[j] == s->weights[pick]);
                CHECK(!j || b.row[j - 1] <= b.row[j]);
                cpu[e] = true;
                for (int d = 0; d < kDim; ++d) {
                    const int i = b.row[j] * kDim + d;
                    h->hy[i] += h->mirror[e].x * b.w[j] * h->hx[i];
                }
            }
            b.ack = rings;
        }

        CHECK(s->available == 0 && s->count >= 0 && s->count <= rr);
        for (int j = 0; j < s->count; ++j) {
            const FarFetch& f = s->fetch[j];
            int e = -1;
            for (auto m : misses) if (f.src == s->far[m.expert]) e = m.expert;
            CHECK(e >= 0 && !cpu[e] && !fetched[e] && f.dst == s->tab[e]);
            fetched[e] = true;
        }
        for (int k = 0; k < rr; ++k) {
            const int e = s->ids[k];
            if (cpu[e]) {
                CHECK(s->tab[e] == &s->zero && !s->slots[e]);
            } else {
                CHECK(e < kUsed || fetched[e]);
                CHECK(s->tab[e] && !std::memcmp(s->tab[e], h->mirror + e, sizeof(uint4)));
                if (e < kUsed) CHECK(s->tab[e] == s->cache + e);
                else if (free_slots) CHECK(s->tab[e] == s->spare[0] || s->tab[e] == s->spare[1]);
                if (e < kUsed || free_slots) CHECK(s->slots[e] == s->tab[e]);
            }
        }

        gpu_sum<<<rows, kDim, 0, st>>>(s, s->acc);
        bell_add(&mapped->bell, s->seq, mapped->hy, s->acc, n, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        // Exact binary fractions and small integer inputs keep every sum exact in FP32.
        for (int i = 0; i < n; ++i) {
            float expected = 0;
            const int start = (i / kDim) * kUsed;
            for (int k = start; k < start + kUsed; ++k)
                expected += (s->ids[k] + 1) * s->weights[k] * s->x[i];
            CHECK(s->acc[i] == expected);
        }
    };

#if defined(STRATA_POLY_HAVE_CPU_IQ8)
    if (argc == 2 && !std::strcmp(argv[1], "--scatter")) {
        scenario = "live two-job scatter";
        constexpr int rr = 2 * kUsed;
        float* down;
        CHECK(cudaMallocManaged(&down, rr * kDim * sizeof(float)) == cudaSuccess);
        std::fill_n(down, rr * kDim, -1.f);
        for (int i = 0; i < rr; ++i) {
            s->ids[i] = i % kUsed;
            s->slots[i % kUsed] = s->cache + i % kUsed;
        }
        s->ids[2] = 77;
        s->ids[12] = 41;
        s->scores[77] = 2.f;  // ranked after 41 for CPU selection, before it in router order
        for (int i = 0; i < 2 * kDim; ++i) s->x[i] = float(i + 1);
        const FarHybrid job{&mapped->bell, s->seq, s->x, mapped->hx, s->weights, &s->zero, 1, kDim, 2, 0};
        far_cache_plan(s->slots, s->far, s->ids, rr, reinterpret_cast<uint8_t*>(s->stage), sizeof(uint4),
                       s->tab, s->fetch, &s->count, s->scores, nullptr, &s->available, st, &job);
        scatter_iq(&mapped->bell, s->seq, mapped->hy, s->ids, down, kDim, kUsed, st);
        // Only the pinned mailbox is safe to touch until the waiting GPU finishes.
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!h->bell.ring && std::chrono::steady_clock::now() < limit) {}
        if (!h->bell.ring) h->bell.abort = 1;
        std::atomic_thread_fence(std::memory_order_acquire);
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < kDim; ++i)
                h->hy[j * kDim + i] = h->hx[j * kDim + i] * h->bell.e[j];
        std::atomic_thread_fence(std::memory_order_release);
        h->bell.ack = h->bell.ring;
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        CHECK(!h->bell.abort && h->bell.n == 2 && s->count == 0);
        for (int k = 0; k < rr; ++k)
            for (int i = 0; i < kDim; ++i)
                CHECK(down[k * kDim + i] == ((k == 2 || k == 12) ? s->x[k / kUsed * kDim + i] * s->ids[k] : -1.f));
        CHECK(cudaFree(down) == cudaSuccess);
        CHECK(cudaFreeHost(h) == cudaSuccess);
        CHECK(cudaFree(s) == cudaSuccess);
        CHECK(cudaStreamDestroy(st) == cudaSuccess);
        std::puts("far_hybrid scatter OK");
        return 0;
    }
#endif
    CHECK(argc == 1);
    run("two misses", 1, {{2, 50, 0}, {7, 40, 4}}, {2});
    run("all hits after ring", 1, {}, {});
    run("three misses", 1, {{1, 41, 2}, {3, 42, 5}, {6, 43, 0}}, {1, 6});
    run("one miss after ring", 1, {{4, 50, 0}}, {});
    run("reserve two GPU fetches", 1, {{1, 41, 2}, {3, 42, 5}, {6, 43, 0}}, {6}, 0, 2);
    run("two free slots", 1, {{2, 50, 0}, {7, 40, 4}}, {}, 2);
    run("one miss beyond free slots", 1, {{1, 41, 2}, {3, 42, 5}, {6, 43, 0}}, {6}, 2);
    run("one job last row", 4, {{1, 41, 2}, {31, 42, 0}}, {31});
    // The coldest expert is repeated across rows. Fetch it once, and take only
    // the two coldest singletons, even though more than two are eligible.
    run("mixed 15 rows", 15, {{0, 255, 0}, {5, 60, 4}, {12, 61, 8}, {71, 62, 6},
                              {114, 63, 2}, {119, 255, 0}}, {5, 114});

    CHECK(cudaFreeHost(h) == cudaSuccess);
    CHECK(cudaFree(s) == cudaSuccess);
    CHECK(cudaStreamDestroy(st) == cudaSuccess);
    std::puts("far_hybrid OK");
}
