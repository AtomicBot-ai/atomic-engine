// src/poly/defer_test.cu - unit tests for Expert Deferral: doorbell ping-pong deferral (bell_ring_defer(),
// bell_add_defer(), bell_add_ink_defer()), disabled-mode parity against legacy bell_ring()/bell_add(), 48-layer
// split CUDA Graph execution with last-layer non-deferral, multi-token window min_rank partitioning + linear
// causal convolution & snapshot equivalence (ink_defer_add()), and multi-sequence state isolation
// (ink_defer_add_rows()).
//
// usage: poly_defer_test   (exit 0: every check passed; 77: no card)
#include "strata/poly/kernels.hpp"
#include "inkling2_kernels.hpp"
#include "ranked_route.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {

using namespace strata::poly;
using Clock = std::chrono::steady_clock;

constexpr int kExperts = 64, kUsed = 8, kEmbd = 2304, kLayers = 48, kTaps = 4;
int failed = 0, checks = 0;

void expect(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failed;
        std::printf("FAIL %s\n", what);
    }
}

void ck(cudaError_t e) {
    if (e == cudaSuccess) return;
    ++failed;
    std::printf("FAIL CUDA: %s\n", cudaGetErrorString(e));
}

void* host_live(size_t bytes) {
    void* p = nullptr;
#if defined(STRATA_USE_HIP)
    if (hipHostMalloc(&p, bytes, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) return nullptr;
#else
    if (cudaMallocHost(&p, bytes) != cudaSuccess) return nullptr;
#endif
    std::memset(p, 0, bytes);
    return p;
}

std::vector<float> down(const float* d, size_t n) {
    std::vector<float> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
    return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

struct Big {
    float* out;
    int pad[60];
};
__global__ void filler_kernel(Big b) {
    if (threadIdx.x == 0 && blockIdx.x == 0) b.out[0] = (float) b.pad[0];
}

float answer_val(int il, int round, int tag, int i) {
    return (float) ((il * 11 + round * 17 + tag * 31 + i) % 97) * 0.125f - 2.f;
}

struct DeferRig {
    ExpertBell* bell = nullptr;
    float *hx_legacy = nullptr, *hy_imm = nullptr;
    float *hx_def[2] = {}, *hy_def[2] = {};
    uint32_t* seq = nullptr;
    void** slots = nullptr;
    int32_t* ids = nullptr;
    float *w = nullptr, *x = nullptr, *imm_acc = nullptr, *def_acc = nullptr;
    std::vector<int32_t> h_ids;
    std::vector<float> h_w;
    std::vector<uint8_t> missing;
    cudaStream_t st = nullptr;
    cudaEvent_t done = nullptr;
    uint32_t seen = 0;
};

void make_layers(DeferRig& g, std::mt19937& rng, int rows, float miss_prob) {
    g.h_ids.assign((size_t) kLayers * rows * kUsed, 0);
    g.h_w.assign(g.h_ids.size(), 0.f);
    g.missing.assign((size_t) kLayers * kExperts, 0);
    std::vector<void*> slots((size_t) kLayers * kExperts);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (int il = 0; il < kLayers; ++il) {
        // Force a mix: every 7th layer has 0 misses so all-hit preservation of seq[2] is exercised.
        const bool force_hit = (il % 7 == 3);
        for (int e = 0; e < kExperts; ++e) {
            const bool miss = !force_hit && u(rng) < miss_prob;
            g.missing[(size_t) il * kExperts + e] = miss;
            slots[(size_t) il * kExperts + e] = miss ? nullptr : (void*) (uintptr_t) (0x2000 + e);
        }
        std::vector<int> pool(kExperts);
        for (int e = 0; e < kExperts; ++e) pool[e] = e;
        for (int t = 0; t < rows; ++t) {
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int k = 0; k < kUsed; ++k) {
                const size_t idx = ((size_t) il * rows + t) * kUsed + k;
                g.h_ids[idx] = pool[k];
                g.h_w[idx] = u(rng) + 0.05f;
            }
        }
    }
    ck(cudaMemcpy(g.slots, slots.data(), slots.size() * sizeof(void*), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(g.ids, g.h_ids.data(), g.h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(g.w, g.h_w.data(), g.h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
}

struct SplitJobs {
    std::vector<int> imm_e, imm_r;
    std::vector<float> imm_w;
    std::vector<int> def_e, def_r;
    std::vector<float> def_w;
};

SplitJobs expected_split(const DeferRig& g, int il, int rows, int defer_from) {
    struct Entry {
        int e, r, rk;
        float w;
    };
    std::vector<Entry> all;
    for (int t = 0; t < rows; ++t) {
        for (int k = 0; k < kUsed; ++k) {
            const size_t idx = ((size_t) il * rows + t) * kUsed + k;
            const int e = g.h_ids[idx];
            if (e >= 0 && e < kExperts && g.missing[(size_t) il * kExperts + e]) all.push_back({e, t, k, g.h_w[idx]});
        }
    }
    SplitJobs s;
    for (size_t i = 0; i < all.size(); ++i) {
        bool d = defer_from < kUsed;
        for (size_t j = 0; j < all.size() && d; ++j)
            if (all[j].e == all[i].e && all[j].rk < defer_from) d = false;
        if (d) {
            s.def_e.push_back(all[i].e);
            s.def_r.push_back(all[i].r);
            s.def_w.push_back(all[i].w);
        } else {
            s.imm_e.push_back(all[i].e);
            s.imm_r.push_back(all[i].r);
            s.imm_w.push_back(all[i].w);
        }
    }
    return s;
}

bool serve_defer(DeferRig& g, const std::vector<float>& h_x, int rows, int round, const std::vector<int>& defer_at,
                 int delay_us, int* answered, int* deferred_rings, bool* jobs_ok) {
    ck(cudaEventRecord(g.done, g.st));
    (void) cudaStreamQuery(g.st);
    const Clock::time_point t0 = Clock::now();
    *answered = 0;
    *deferred_rings = 0;
    for (;;) {
        const uint32_t r = g.bell->ring;
        if (r != g.seen) {
            std::atomic_thread_fence(std::memory_order_acquire);
            uint32_t next_r = g.seen + 1;
            if (next_r == 0) next_r = 1;
            g.seen = next_r;
            const BellDeferSlot& ds = g.bell->dslot[next_r & 1u];
            const int il = ds.layer;
            const SplitJobs want = expected_split(g, il, rows, defer_at[(size_t) il]);
            bool ok = ds.rows == rows && ds.n_imm == (int) want.imm_e.size() && ds.n_def == (int) want.def_e.size();
            for (int j = 0; ok && j < ds.n_imm; ++j)
                ok = ds.e[j] == want.imm_e[j] && ds.row[j] == want.imm_r[j] && ds.w[j] == want.imm_w[j];
            for (int j = 0; ok && j < ds.n_def; ++j) {
                const int p = ds.n_imm + j;
                ok = ds.e[p] == want.def_e[j] && ds.row[p] == want.def_r[j] && ds.w[p] == want.def_w[j];
            }
            const float* hx = g.hx_def[next_r & 1u];
            for (int i = 0; ok && i < rows * kEmbd; ++i) ok = hx[i] == h_x[(size_t) il * rows * kEmbd + i];
            *jobs_ok = *jobs_ok && ok;
            if (ds.n_imm > 0) {
                for (int i = 0; i < rows * kEmbd; ++i) g.hy_imm[i] = answer_val(il, round, 1, i);
            }
            std::atomic_thread_fence(std::memory_order_release);
            g.bell->ack = next_r;
            if (ds.n_def > 0) {
                if (delay_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
                float* hd = g.hy_def[next_r & 1u];
                for (int i = 0; i < rows * kEmbd; ++i) hd[i] = answer_val(il, round, 2, i);
                ++*deferred_rings;
            }
            std::atomic_thread_fence(std::memory_order_release);
            g.bell->ack_def = next_r;
            ++*answered;
            continue;
        }
        const cudaError_t q = cudaEventQuery(g.done);
        if (q == cudaSuccess) return true;
        if (q != cudaErrorNotReady) {
            std::printf("CUDA: %s\n", cudaGetErrorString(q));
            return false;
        }
        if (Clock::now() - t0 > std::chrono::seconds(10)) {
            g.bell->abort = 1;
            ck(cudaStreamSynchronize(g.st));
            g.bell->abort = 0;
            g.seen = g.bell->ring;
            g.bell->ack = g.seen;
            g.bell->ack_def = g.seen;
            return false;
        }
    }
}

bool serve_legacy(DeferRig& g, int round, int* answered) {
    ck(cudaEventRecord(g.done, g.st));
    (void) cudaStreamQuery(g.st);
    const Clock::time_point t0 = Clock::now();
    *answered = 0;
    for (;;) {
        const uint32_t r = g.bell->ring;
        if (r != g.seen) {
            std::atomic_thread_fence(std::memory_order_acquire);
            g.seen = r;
            const int il = g.bell->layer;
            for (int i = 0; i < kEmbd; ++i) g.hy_imm[i] = answer_val(il, round, 1, i);
            std::atomic_thread_fence(std::memory_order_release);
            g.bell->ack = r;
            ++*answered;
            continue;
        }
        const cudaError_t q = cudaEventQuery(g.done);
        if (q == cudaSuccess) return true;
        if (q != cudaErrorNotReady) return false;
        if (Clock::now() - t0 > std::chrono::seconds(10)) {
            g.bell->abort = 1;
            ck(cudaStreamSynchronize(g.st));
            g.bell->abort = 0;
            g.seen = g.bell->ring;
            return false;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool sentinel_only = argc == 2 && std::strcmp(argv[1], "--sentinel") == 0;
    const bool abort_only = argc == 2 && std::strcmp(argv[1], "--bell-abort") == 0;
    const bool full_slot = argc == 2 && std::strcmp(argv[1], "--bell-capacity") == 0;
    const bool tail_only = argc == 2 && std::strcmp(argv[1], "--tail-renorm") == 0;
#if defined(STRATA_USE_HIP)
    if (tail_only) return 77;
#endif
    if (argc != 1 && !sentinel_only && !abort_only && !full_slot && !tail_only) return 2;
    int devices = 0;
    const cudaError_t de = cudaGetDeviceCount(&devices);
#if defined(STRATA_USE_HIP)
    const bool none = de == hipErrorNoDevice;
#else
    const bool none = de == cudaErrorNoDevice;
#endif
    if (none || (de == cudaSuccess && devices == 0)) {
        std::printf("no card\n");
        return 77;
    }
    if (de != cudaSuccess) {
        std::printf("FAIL the runtime: %s\n", cudaGetErrorString(de));
        return 1;
    }

    DeferRig g;
    g.bell = (ExpertBell*) host_live(sizeof(ExpertBell));
    g.hx_legacy = (float*) host_live(8 * kEmbd * sizeof(float));
    g.hy_imm = (float*) host_live(8 * kEmbd * sizeof(float));
    for (int s = 0; s < 2; ++s) {
        g.hx_def[s] = (float*) host_live(8 * kEmbd * sizeof(float));
        g.hy_def[s] = (float*) host_live(8 * kEmbd * sizeof(float));
    }
    if (!g.bell || !g.hx_legacy || !g.hy_imm || !g.hx_def[0] || !g.hx_def[1] || !g.hy_def[0] || !g.hy_def[1]) {
        std::printf("FAIL pinned memory\n");
        return 1;
    }
    ck(cudaMalloc(&g.seq, 4 * sizeof(uint32_t)));
    ck(cudaMemset(g.seq, 0, 4 * sizeof(uint32_t)));
    ck(cudaMalloc(&g.slots, (size_t) kLayers * kExperts * sizeof(void*)));
    ck(cudaMalloc(&g.ids, (size_t) kLayers * 8 * kUsed * sizeof(int32_t)));
    ck(cudaMalloc(&g.w, (size_t) kLayers * 8 * kUsed * sizeof(float)));
    ck(cudaMalloc(&g.x, (size_t) kLayers * 8 * kEmbd * sizeof(float)));
    ck(cudaMalloc(&g.imm_acc, 8 * kEmbd * sizeof(float)));
    ck(cudaMalloc(&g.def_acc, 8 * kEmbd * sizeof(float)));
    ck(cudaStreamCreateWithFlags(&g.st, cudaStreamNonBlocking));
    ck(cudaEventCreateWithFlags(&g.done, cudaEventDisableTiming));

    if (abort_only) {
        constexpr int rows = 3, width = 32;
        ck(cudaMemsetAsync(g.slots, 0, kExperts * sizeof(void*), g.st));
        ck(cudaMemsetAsync(g.ids, 0, rows * kUsed * sizeof(int32_t), g.st));
        ck(cudaMemsetAsync(g.w, 0, rows * kUsed * sizeof(float), g.st));
        ck(cudaMemsetAsync(g.x, 0, rows * width * sizeof(float), g.st));
        for (bool deferred : {false, true}) {
            // Stale output flags must be cleared without advancing the ring.
            // seq[2] belongs to the preceding layer until unwind clears it.
            uint32_t seq[] = {UINT32_MAX, 23, 24, 25};
            ck(cudaMemcpyAsync(g.seq, seq, sizeof(seq), cudaMemcpyHostToDevice, g.st));
            g.bell->ring = UINT32_MAX;
            g.bell->layer = g.bell->dslot[1].layer = -1;
            g.bell->abort = 1;
            const auto launch = [&] {
                if (deferred)
                    bell_ring_defer(g.slots, g.ids, g.w, kExperts, kUsed, kUsed, 4, 7, g.x, g.hx_def[0],
                                    g.hx_def[1], width, g.bell, g.seq, g.st, rows);
                else
                    bell_ring(g.slots, g.ids, g.w, kExperts, kUsed, kUsed, 7, g.x, g.hx_legacy, width,
                              g.bell, g.seq, g.st, rows);
                ck(cudaMemcpyAsync(seq, g.seq, sizeof(seq), cudaMemcpyDeviceToHost, g.st));
                ck(cudaStreamSynchronize(g.st));
            };
            launch();
            expect(g.bell->ring == UINT32_MAX && seq[0] == UINT32_MAX && !seq[1] && seq[2] == 24 &&
                       seq[3] == (deferred ? 0u : 25u) && g.bell->layer == -1 && g.bell->dslot[1].layer == -1,
                   deferred ? "abort leaves deferred slots alone" : "abort suppresses ordinary ring");
            ck(cudaMemsetAsync(g.seq + 1, 0, 3 * sizeof(uint32_t), g.st));
            g.bell->abort = 0;
            launch();
            expect(g.bell->ring == 1 && seq[0] == 1 && seq[1] == 1 &&
                       (deferred ? g.bell->dslot[1].layer : g.bell->layer) == 7,
                   deferred ? "deferred restart skips zero" : "ordinary restart skips zero");
        }
        std::printf("%d checks, %d failed\n", checks, failed);
        return failed ? 1 : 0;
    }

#if !defined(STRATA_USE_HIP)
    if (tail_only) {
        const int ids[1][kUsed] = {{0, 1, 2, 3, 4, 5, 6, 7}};
        const float w[1][kUsed] = {{.125f, .125f, .125f, .125f, .125f, .125f, .125f, .125f}};
        struct Hit { int row, e; float w; } hits[] = {{8, 2, .125f}, {8, 3, .125f}};
        struct Miss { int row; float weight; } jobs[] = {{0, .125f}, {0, .125f}};
        renorm_host_jobs(ids, w, kUsed, 8, 1, hits, 2, jobs, ids[0], 2);
        expect(hits[0].w == .25f && hits[1].w == .25f && jobs[0].weight == .25f && jobs[1].weight == .25f,
               "host uses retained jobs and accounts for nonzero row offset");
        const float tiny[] = {1.e-10f, 1.f}, invalid[] = {1.f, INFINITY};
        expect(route_tail_scale(w[0], kUsed, 255) == 1.f && route_tail_scale(tiny, 2, 2) == 16384.f &&
               route_tail_scale(invalid, 2, 2) == 1.f, "empty, tiny and invalid retained mass");

        void* slots[kExperts] = {};
        slots[2] = slots[3] = g.x;
        ck(cudaMemcpyAsync(g.slots, slots, sizeof(slots), cudaMemcpyHostToDevice, g.st));
        ck(cudaMemcpyAsync(g.ids, ids, sizeof(ids), cudaMemcpyHostToDevice, g.st));
        ck(cudaMemsetAsync(g.x, 0, kEmbd * sizeof(float), g.st));
        ck(cudaStreamSynchronize(g.st));
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        ck(cudaStreamBeginCapture(g.st, cudaStreamCaptureModeThreadLocal));
        bell_tail_renorm(g.slots, g.ids, g.w, kExperts, kUsed, 2, 1, g.st);
        ck(cudaStreamEndCapture(g.st, &graph));
        ck(cudaGraphInstantiateWithFlags(&exec, graph, 0));
        for (int pass = 0; pass < 3; ++pass) {
            if (pass == 2) {
                for (auto& slot : slots) slot = g.x;
                ck(cudaMemcpyAsync(g.slots, slots, sizeof(slots), cudaMemcpyHostToDevice, g.st));
            }
            ck(cudaMemcpyAsync(g.w, w, sizeof(w), cudaMemcpyHostToDevice, g.st));
            ck(cudaMemsetAsync(g.seq, 0, 4 * sizeof(uint32_t), g.st));
            ck(cudaGraphLaunch(exec, g.st));
            if (pass == 0)
                bell_ring(g.slots, g.ids, g.w, kExperts, kUsed, 2, 0, g.x, g.hx_legacy, kEmbd, g.bell, g.seq, g.st);
            if (pass == 1)
                bell_ring_defer(g.slots, g.ids, g.w, kExperts, kUsed, 2, 1, 0, g.x, g.hx_def[0], g.hx_def[1],
                                kEmbd, g.bell, g.seq, g.st);
            ck(cudaStreamSynchronize(g.st));
            auto got = down(g.w, kUsed);
            if (pass == 0)
                expect(g.bell->n == 2 && g.bell->w[0] == jobs[0].weight && g.bell->w[1] == jobs[1].weight &&
                       got[2] == hits[0].w && got[3] == hits[1].w && got[4] == .125f, "GPU and regular CPU jobs");
            if (pass == 1) {
                const auto& d = g.bell->dslot[1];
                expect(d.n_imm == 1 && d.n_def == 1 && d.w[0] == .25f && d.w[1] == .25f && got[2] == .25f,
                       "GPU and deferred CPU jobs");
            }
            if (pass == 2) expect(!std::memcmp(got.data(), w, sizeof(w)), "replay observes new resident slots");
        }
        ck(cudaGraphExecDestroy(exec));
        ck(cudaGraphDestroy(graph));
        std::printf("%d checks, %d failed\n", checks, failed);
        return failed ? 1 : 0;
    }
#endif
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);

    // Fill every job entry. The final low-priority occurrence of expert
    // zero belongs in the immediate group because earlier rows rank it first.
    const auto check_capacity = [&] {
        constexpr int rows = kBellJobs / kUsed, width = 32;
        static_assert(rows * kUsed == kBellJobs && rows * width <= 8 * kEmbd);
        g.missing.assign(kExperts, 1);
        g.h_ids.resize(kBellJobs);
        g.h_w.resize(kBellJobs);
        for (int i = 0; i < kBellJobs; ++i) {
            g.h_ids[i] = i % kExperts;
            g.h_w[i] = float(i + 1) / kBellJobs;
        }
        g.h_ids.back() = 0;
        const auto want = expected_split(g, 0, rows, 4);
        ck(cudaMemsetAsync(g.slots, 0, kExperts * sizeof(void*), g.st));
        ck(cudaMemsetAsync(g.seq, 0, 4 * sizeof(uint32_t), g.st));
        ck(cudaMemsetAsync(g.x, 0, rows * width * sizeof(float), g.st));
        ck(cudaMemcpyAsync(g.ids, g.h_ids.data(), kBellJobs * sizeof(int32_t), cudaMemcpyHostToDevice, g.st));
        ck(cudaMemcpyAsync(g.w, g.h_w.data(), kBellJobs * sizeof(float), cudaMemcpyHostToDevice, g.st));
        bell_ring_defer(g.slots, g.ids, g.w, kExperts, kUsed, kUsed, 4, 0, g.x,
                        g.hx_def[0], g.hx_def[1], width, g.bell, g.seq, g.st, rows);
        ck(cudaStreamSynchronize(g.st));
        const auto& slot = g.bell->dslot[1];
        const int imm = (int) want.imm_e.size(), def = (int) want.def_e.size();
        expect(g.bell->ring == 1 && slot.rows == rows && slot.layer == 0 &&
               slot.n_imm == imm && slot.n_def == def && imm + def == kBellJobs,
               "full deferred slot: ring, row count and partition sizes");
        bool same = true;
        for (int j = 0; j < imm; ++j)
            same &= slot.e[j] == want.imm_e[j] && slot.row[j] == want.imm_r[j] && slot.w[j] == want.imm_w[j];
        for (int j = 0; j < def; ++j)
            same &= slot.e[imm+j] == want.def_e[j] && slot.row[imm+j] == want.def_r[j] && slot.w[imm+j] == want.def_w[j];
        expect(same, "full deferred slot: expert ids, rows and weights including a cross-row promotion");
    };
    if (full_slot) {
        check_capacity();
        std::printf("%d checks, %d failed\n", checks, failed);
        return failed ? 1 : 0;
    }

    // #418 / #483: bell_ring_defer ignores sentinel expert ids (kExperts and -1) without reading slots[kExperts]
    //    or enqueuing invalid jobs into either immediate or deferred shares.
    const auto check_sentinel = [&] {
        make_layers(g, rng, 1, 0.0f);   // all real experts resident
        const int last = kLayers - 1;
        for (int k = 0; k < kUsed; ++k) {
            g.h_ids[(size_t) last * kUsed + k] = (k < 4) ? kExperts : -1;
            g.h_w[(size_t) last * kUsed + k] = 0.25f;
        }
        ck(cudaMemcpy(g.ids, g.h_ids.data(), g.h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.w, g.h_w.data(), g.h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<float> h_x((size_t) kLayers * kEmbd, 1.f), acc0(kEmbd, 0.5f);
        ck(cudaMemcpy(g.x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.imm_acc, acc0.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.def_acc, acc0.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<int> defer_at(kLayers, 4);
        bell_ring_defer(g.slots + (size_t) last * kExperts, g.ids + (size_t) last * kUsed, g.w + (size_t) last * kUsed,
                        kExperts, kUsed, kUsed, 4, last, g.x + (size_t) last * kEmbd, g.hx_def[0], g.hx_def[1], kEmbd,
                        g.bell, g.seq, g.st);
        bell_add_defer(g.bell, g.seq, g.hy_imm, g.imm_acc, g.hy_def[0], g.hy_def[1], g.def_acc, kEmbd, g.st);
        int ans = 0, dr = 0;
        bool jobs_ok = true;
        const bool fin = serve_defer(g, h_x, 1, 11, defer_at, 0, &ans, &dr, &jobs_ok);
        expect(fin && ans == 0 && dr == 0 && down(g.imm_acc, kEmbd) == acc0 && down(g.def_acc, kEmbd) == acc0,
               "bell_ring_defer: sentinel expert ids (n_expert / -1) ignored with 0 rings");
        // Keep valid misses on both sides of the invalid entries.
        const size_t base = (size_t) last * kUsed;
        g.h_ids[base + 1] = 0;
        g.h_ids[base + kUsed - 1] = kExperts - 1;
        ck(cudaMemcpy(g.ids + base, g.h_ids.data() + base, kUsed * sizeof(int32_t), cudaMemcpyHostToDevice));
        std::fill(g.missing.begin(), g.missing.end(), uint8_t(1));
        ck(cudaMemset(g.slots, 0, (size_t) kLayers * kExperts * sizeof(void*)));
        ck(cudaDeviceSynchronize());
        bell_ring_defer(g.slots + (size_t) last * kExperts, g.ids + base, g.w + base, kExperts, kUsed, kUsed,
                        4, last, g.x + (size_t) last * kEmbd, g.hx_def[0], g.hx_def[1], kEmbd, g.bell, g.seq, g.st);
        bell_add_defer(g.bell, g.seq, g.hy_imm, g.imm_acc, g.hy_def[0], g.hy_def[1], g.def_acc, kEmbd, g.st);
        expect(serve_defer(g, h_x, 1, 12, defer_at, 0, &ans, &dr, &jobs_ok) && jobs_ok && ans == 1 && dr == 1,
               "mixed sentinel ids: valid immediate and deferred jobs preserved");
    };
    if (sentinel_only) {
        check_sentinel();
        ck(cudaGetLastError());
        std::printf("%d checks, %d failed\n", checks, failed);
        return failed ? 1 : 0;
    }

    // 1. Disabled deferral (defer_from == kUsed) matches legacy bell_ring/bell_add bit-for-bit.
    {
        make_layers(g, rng, 1, 0.4f);
        std::vector<float> h_x((size_t) kLayers * kEmbd), acc0(kEmbd);
        for (float& v : h_x) v = nd(rng);
        for (float& v : acc0) v = nd(rng);
        ck(cudaMemcpy(g.x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.imm_acc, acc0.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice));
        for (int il = 0; il < kLayers; ++il) {
            bell_ring(g.slots + (size_t) il * kExperts, g.ids + (size_t) il * kUsed, g.w + (size_t) il * kUsed,
                      kExperts, kUsed, kUsed, il, g.x + (size_t) il * kEmbd, g.hx_legacy, kEmbd, g.bell, g.seq, g.st);
            bell_add(g.bell, g.seq, g.hy_imm, g.imm_acc, kEmbd, g.st);
        }
        int ans_leg = 0;
        expect(serve_legacy(g, 1, &ans_leg), "disabled parity: legacy finishes");
        const std::vector<float> ref = down(g.imm_acc, kEmbd);

        ck(cudaMemcpy(g.imm_acc, acc0.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.def_acc, acc0.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<int> defer_at(kLayers, kUsed);
        for (int il = 0; il < kLayers; ++il) {
            bell_ring_defer(g.slots + (size_t) il * kExperts, g.ids + (size_t) il * kUsed, g.w + (size_t) il * kUsed,
                            kExperts, kUsed, kUsed, kUsed, il, g.x + (size_t) il * kEmbd, g.hx_def[0], g.hx_def[1],
                            kEmbd, g.bell, g.seq, g.st);
            bell_add_defer(g.bell, g.seq, g.hy_imm, g.imm_acc, g.hy_def[0], g.hy_def[1],
                           il > 0 ? g.def_acc : nullptr, kEmbd, g.st);
        }
        int ans_def = 0, def_rings = 0;
        bool jobs_ok = true;
        expect(serve_defer(g, h_x, 1, 1, defer_at, 0, &ans_def, &def_rings, &jobs_ok),
               "disabled parity: defer finishes");
        expect(jobs_ok && ans_def == ans_leg && def_rings == 0, "disabled parity: ring counts match and 0 deferred");
        expect(down(g.imm_acc, kEmbd) == ref, "disabled parity: imm_acc bit-identical to legacy");
        expect(down(g.def_acc, kEmbd) == acc0, "disabled parity: def_acc untouched");
    }

    // 2. 48-layer split CUDA Graphs (4 + 44) with deferral on R=0 and R=4, last layer non-defer, 20 rounds.
    for (int defer_rank : {0, 4}) {
        make_layers(g, rng, 1, 0.5f);
        std::vector<int> defer_at(kLayers, defer_rank);
        defer_at[kLayers - 1] = kUsed;   // last layer must never defer
        // Simulate Inkling 2 loop-end boundaries (visits 17 and 29) as non-defer too.
        defer_at[17] = kUsed;
        defer_at[29] = kUsed;

        float* sink = nullptr;
        ck(cudaMalloc(&sink, sizeof(float)));
        Big b{};
        b.out = sink;
        cudaGraph_t graph[2] = {};
        cudaGraphExec_t exec[2] = {};
        bool rec = true;
        for (int part = 0; part < 2 && rec; ++part) {
            rec = cudaStreamBeginCapture(g.st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
            for (int il = part ? 4 : 0; il < (part ? kLayers : 4) && rec; ++il) {
                bell_ring_defer(g.slots + (size_t) il * kExperts, g.ids + (size_t) il * kUsed,
                                g.w + (size_t) il * kUsed, kExperts, kUsed, kUsed, defer_at[(size_t) il], il,
                                g.x + (size_t) il * kEmbd, g.hx_def[0], g.hx_def[1], kEmbd, g.bell, g.seq, g.st);
                for (int k = 0; k < 15; ++k) filler_kernel<<<1, 64, 0, g.st>>>(b);
                bell_add_defer(g.bell, g.seq, g.hy_imm, g.imm_acc, g.hy_def[0], g.hy_def[1],
                               il > 0 ? g.def_acc : nullptr, kEmbd, g.st);
                for (int k = 0; k < 15; ++k) filler_kernel<<<1, 64, 0, g.st>>>(b);
            }
            rec = rec && cudaStreamEndCapture(g.st, &graph[part]) == cudaSuccess &&
                  cudaGraphInstantiateWithFlags(&exec[part], graph[part], 0) == cudaSuccess;
        }
        expect(rec, defer_rank == 0 ? "graph R=0: 4+44 captured" : "graph R=4: 4+44 captured");

        int want_rings = 0, want_def_rings = 0;
        for (int il = 0; il < kLayers; ++il) {
            const SplitJobs s = expected_split(g, il, 1, defer_at[(size_t) il]);
            if (!s.imm_e.empty() || !s.def_e.empty()) ++want_rings;
            if (!s.def_e.empty()) ++want_def_rings;
        }
        bool all_ok = rec, jobs_ok = true;
        std::vector<float> h_x((size_t) kLayers * kEmbd), imm0(kEmbd), def0(kEmbd);
        for (int round = 0; round < 20 && rec; ++round) {
            for (float& v : h_x) v = nd(rng);
            for (float& v : imm0) v = nd(rng);
            for (float& v : def0) v = nd(rng);
            ck(cudaMemcpy(g.x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
            ck(cudaMemcpy(g.imm_acc, imm0.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice));
            ck(cudaMemcpy(g.def_acc, def0.data(), kEmbd * sizeof(float), cudaMemcpyHostToDevice));
            ck(cudaGraphLaunch(exec[0], g.st));
            ck(cudaGraphLaunch(exec[1], g.st));
            int ans = 0, dr = 0;
            const int delay = round % 3 == 0 ? 250 : 0;
            const bool fin = serve_defer(g, h_x, 1, round, defer_at, delay, &ans, &dr, &jobs_ok);
            std::vector<float> want_imm = imm0, want_def = def0;
            for (int il = 0; il < kLayers; ++il) {
                const SplitJobs s = expected_split(g, il, 1, defer_at[(size_t) il]);
                if (!s.imm_e.empty())
                    for (int i = 0; i < kEmbd; ++i) want_imm[i] += answer_val(il, round, 1, i);
                if (!s.def_e.empty())
                    for (int i = 0; i < kEmbd; ++i) want_def[i] += answer_val(il, round, 2, i);
            }
            uint32_t seq_h[4] = {};
            ck(cudaMemcpy(seq_h, g.seq, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            const auto got_imm = down(g.imm_acc, kEmbd), got_def = down(g.def_acc, kEmbd);
            if (!fin || ans != want_rings || dr != want_def_rings || seq_h[2] != 0 || seq_h[3] != 0 ||
                max_abs_diff(got_imm, want_imm) > 1e-4f || max_abs_diff(got_def, want_def) > 1e-4f) {
                if (all_ok)
                    std::printf("  R=%d round %d: fin=%d ans=%d/%d dr=%d/%d seq2=%u seq3=%u diff_i=%g diff_d=%g\n",
                                defer_rank, round, (int) fin, ans, want_rings, dr, want_def_rings, seq_h[2], seq_h[3],
                                max_abs_diff(got_imm, want_imm), max_abs_diff(got_def, want_def));
                all_ok = false;
            }
        }
        expect(jobs_ok && all_ok,
               defer_rank == 0 ? "graph R=0: 20 rounds exact, zero dropped output, seq[2]==0"
                               : "graph R=4: 20 rounds exact, zero dropped output, seq[2]==0");
        for (int part = 0; part < 2; ++part) {
            if (exec[part]) cudaGraphExecDestroy(exec[part]);
            if (graph[part]) cudaGraphDestroy(graph[part]);
        }
        cudaFree(sink);
    }

    // 3. Multi-token window (rows = 4) min_rank partitioning in bell_ring_defer.
    {
        constexpr int R = 4;
        make_layers(g, rng, R, 0.5f);
        // Force a shared missed expert across token 0 (rank 1) and token 2 (rank 6) on layer 0.
        int shared_miss = -1;
        for (int e = 0; e < kExperts && shared_miss < 0; ++e)
            if (g.missing[e]) shared_miss = e;
        if (shared_miss >= 0) {
            g.h_ids[0 * kUsed + 1] = shared_miss;
            g.h_ids[2 * kUsed + 6] = shared_miss;
            ck(cudaMemcpy(g.ids, g.h_ids.data(), g.h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        std::vector<float> h_x((size_t) kLayers * R * kEmbd), acc0((size_t) R * kEmbd);
        for (float& v : h_x) v = nd(rng);
        for (float& v : acc0) v = nd(rng);
        ck(cudaMemcpy(g.x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.imm_acc, acc0.data(), acc0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.def_acc, acc0.data(), acc0.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<int> defer_at(kLayers, 4);
        defer_at[3] = kUsed;
        for (int il = 0; il < 4; ++il) {
            bell_ring_defer(g.slots + (size_t) il * kExperts, g.ids + (size_t) il * R * kUsed,
                            g.w + (size_t) il * R * kUsed, kExperts, kUsed, kUsed, defer_at[(size_t) il], il,
                            g.x + (size_t) il * R * kEmbd, g.hx_def[0], g.hx_def[1], kEmbd, g.bell, g.seq, g.st, R);
            bell_add_defer(g.bell, g.seq, g.hy_imm, g.imm_acc, g.hy_def[0], g.hy_def[1],
                           il > 0 ? g.def_acc : nullptr, R * kEmbd, g.st);
        }
        int ans = 0, dr = 0;
        bool jobs_ok = true;
        expect(serve_defer(g, h_x, R, 3, defer_at, 0, &ans, &dr, &jobs_ok) && jobs_ok,
               "window rows=4: min_rank split matches host spec across shared experts");
    }

    // 4. ink_defer_add(): causal linear f_conv + state + snapshot rollback equivalence (rows = 4 and 8).
    for (int rows : {4, 8}) {
        constexpr int C = kEmbd, keep = kTaps - 1;
        const unsigned snap_bits = rows == 4 ? 0b0101u : 0b10101010u;
        const int n_snaps = rows == 4 ? 2 : 4;
        const size_t snap_stride = (size_t) keep * C + 32;   // include guard padding between snapshots
        std::vector<float> h_imm((size_t) rows * C), h_def((size_t) rows * C), h_tot((size_t) rows * C);
        std::vector<float> h_st0((size_t) keep * C), h_w((size_t) C * kTaps), h_r0((size_t) rows * C);
        for (size_t i = 0; i < h_imm.size(); ++i) {
            h_imm[i] = nd(rng);
            h_def[i] = nd(rng);
            h_tot[i] = h_imm[i] + h_def[i];
        }
        for (float& v : h_st0) v = nd(rng);
        for (float& v : h_w) v = nd(rng);
        for (float& v : h_r0) v = nd(rng);

        float *d_imm = nullptr, *d_def = nullptr, *d_tot = nullptr, *d_w = nullptr, *d_fc = nullptr;
        float *d_r_ref = nullptr, *d_r_def = nullptr, *d_st_ref = nullptr, *d_st_def = nullptr;
        float *d_sn_ref = nullptr, *d_sn_def = nullptr;
        ck(cudaMalloc(&d_imm, h_imm.size() * sizeof(float)));
        ck(cudaMalloc(&d_def, h_def.size() * sizeof(float)));
        ck(cudaMalloc(&d_tot, h_tot.size() * sizeof(float)));
        ck(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
        ck(cudaMalloc(&d_fc, h_imm.size() * sizeof(float)));
        ck(cudaMalloc(&d_r_ref, h_r0.size() * sizeof(float)));
        ck(cudaMalloc(&d_r_def, h_r0.size() * sizeof(float)));
        ck(cudaMalloc(&d_st_ref, h_st0.size() * sizeof(float)));
        ck(cudaMalloc(&d_st_def, h_st0.size() * sizeof(float)));
        ck(cudaMalloc(&d_sn_ref, (size_t) n_snaps * snap_stride * sizeof(float)));
        ck(cudaMalloc(&d_sn_def, (size_t) n_snaps * snap_stride * sizeof(float)));

        ck(cudaMemcpy(d_imm, h_imm.data(), h_imm.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_def, h_def.data(), h_def.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_tot, h_tot.data(), h_tot.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_r_ref, h_r0.data(), h_r0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_r_def, h_r0.data(), h_r0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_st_ref, h_st0.data(), h_st0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_st_def, h_st0.data(), h_st0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemset(d_sn_ref, 0, (size_t) n_snaps * snap_stride * sizeof(float)));
        ck(cudaMemset(d_sn_def, 0, (size_t) n_snaps * snap_stride * sizeof(float)));

        // Reference: single-pass ink_conv_few on fo_imm + fo_def.
        InkConv cref{};
        cref.x = d_tot, cref.state = d_st_ref, cref.w = d_w, cref.out = d_fc, cref.acc = d_r_ref, cref.snap = d_sn_ref;
        ink_conv_few(cref, InkConv{}, C, 1, kTaps, rows, g.st, snap_stride, snap_bits);

        // Deferred: ink_conv_few on fo_imm, then ink_defer_add on fo_def.
        InkConv cdef{};
        cdef.x = d_imm, cdef.state = d_st_def, cdef.w = d_w, cdef.out = d_fc, cdef.acc = d_r_def, cdef.snap = d_sn_def;
        ink_conv_few(cdef, InkConv{}, C, 1, kTaps, rows, g.st, snap_stride, snap_bits);
        ink_defer_add(d_def, d_r_def, d_w, d_st_def, d_sn_def, snap_stride, snap_bits, C, kTaps, rows, g.st);
        ck(cudaStreamSynchronize(g.st));

        const float dr = max_abs_diff(down(d_r_def, h_r0.size()), down(d_r_ref, h_r0.size()));
        const float ds = max_abs_diff(down(d_st_def, h_st0.size()), down(d_st_ref, h_st0.size()));
        const float dn = max_abs_diff(down(d_sn_def, (size_t) n_snaps * snap_stride),
                                      down(d_sn_ref, (size_t) n_snaps * snap_stride));
        expect(dr < 1e-4f && ds < 1e-5f && dn < 1e-5f,
               rows == 4 ? "ink_defer_add rows=4: exact linear f_conv + state + snaps"
                         : "ink_defer_add rows=8: exact linear f_conv + state + snaps");

        cudaFree(d_imm);
        cudaFree(d_def);
        cudaFree(d_tot);
        cudaFree(d_w);
        cudaFree(d_fc);
        cudaFree(d_r_ref);
        cudaFree(d_r_def);
        cudaFree(d_st_ref);
        cudaFree(d_st_def);
        cudaFree(d_sn_ref);
        cudaFree(d_sn_def);
    }

    // 5. ink_defer_add_rows(): multi-sequence step() isolation and zero OOB across 4 sequences.
    {
        constexpr int R = 4, C = kEmbd, keep = kTaps - 1, guard = 64;
        const size_t st_block = (size_t) keep * C + 2 * guard;
        std::vector<float> h_imm((size_t) R * C), h_def((size_t) R * C), h_tot((size_t) R * C);
        std::vector<float> h_r0((size_t) R * C), h_w((size_t) C * kTaps), h_st((size_t) R * st_block, 1234.5f);
        for (size_t i = 0; i < h_imm.size(); ++i) {
            h_imm[i] = nd(rng);
            h_def[i] = nd(rng);
            h_tot[i] = h_imm[i] + h_def[i];
            h_r0[i] = nd(rng);
        }
        for (float& v : h_w) v = nd(rng);
        for (int s = 0; s < R; ++s)
            for (int k = 0; k < keep * C; ++k) h_st[(size_t) s * st_block + guard + k] = nd(rng);

        float *d_imm = nullptr, *d_def = nullptr, *d_tot = nullptr, *d_w = nullptr, *d_fc = nullptr;
        float *d_r_ref = nullptr, *d_r_def = nullptr, *d_st_ref = nullptr, *d_st_def = nullptr;
        ck(cudaMalloc(&d_imm, h_imm.size() * sizeof(float)));
        ck(cudaMalloc(&d_def, h_def.size() * sizeof(float)));
        ck(cudaMalloc(&d_tot, h_tot.size() * sizeof(float)));
        ck(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
        ck(cudaMalloc(&d_fc, h_imm.size() * sizeof(float)));
        ck(cudaMalloc(&d_r_ref, h_r0.size() * sizeof(float)));
        ck(cudaMalloc(&d_r_def, h_r0.size() * sizeof(float)));
        ck(cudaMalloc(&d_st_ref, h_st.size() * sizeof(float)));
        ck(cudaMalloc(&d_st_def, h_st.size() * sizeof(float)));

        ck(cudaMemcpy(d_imm, h_imm.data(), h_imm.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_def, h_def.data(), h_def.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_tot, h_tot.data(), h_tot.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_r_ref, h_r0.data(), h_r0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_r_def, h_r0.data(), h_r0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_st_ref, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_st_def, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice));

        InkStateRows st_ref{}, st_def{};
        for (int s = 0; s < R; ++s) {
            st_ref.p[s] = d_st_ref + (size_t) s * st_block + guard;
            st_def.p[s] = d_st_def + (size_t) s * st_block + guard;
        }
        ink_conv_add_rows(d_tot, st_ref, d_w, d_fc, d_r_ref, nullptr, 1.f, 0, C, kTaps, R, g.st);
        ink_conv_add_rows(d_imm, st_def, d_w, d_fc, d_r_def, nullptr, 1.f, 0, C, kTaps, R, g.st);
        ink_defer_add_rows(d_def, d_r_def, d_w, st_def, C, kTaps, R, g.st);
        ck(cudaStreamSynchronize(g.st));

        const float dr = max_abs_diff(down(d_r_def, h_r0.size()), down(d_r_ref, h_r0.size()));
        const auto got_st = down(d_st_def, h_st.size()), ref_st = down(d_st_ref, h_st.size());
        const float ds = max_abs_diff(got_st, ref_st);
        bool guards_ok = true;
        for (int s = 0; s < R; ++s)
            for (int k = 0; k < guard; ++k)
                if (got_st[(size_t) s * st_block + k] != 1234.5f ||
                    got_st[(size_t) s * st_block + guard + keep * C + k] != 1234.5f)
                    guards_ok = false;
        expect(dr < 1e-4f && ds < 1e-5f && guards_ok, "ink_defer_add_rows: 4-seq isolation and zero OOB");

        cudaFree(d_imm);
        cudaFree(d_def);
        cudaFree(d_tot);
        cudaFree(d_w);
        cudaFree(d_fc);
        cudaFree(d_r_ref);
        cudaFree(d_r_def);
        cudaFree(d_st_ref);
        cudaFree(d_st_def);
    }

    // 6. bell_add_ink_defer(): verifies exact f_conv injection + prev_state patch under doorbell sync.
    {
        constexpr int C = kEmbd, keep = kTaps - 1;
        make_layers(g, rng, 1, 1.0f);   // force misses on layer 0 and layer 1
        std::vector<float> h_x((size_t) kLayers * C), h_fo0(C), h_r0(C), h_st0((size_t) keep * C), h_w((size_t) C * kTaps);
        for (float& v : h_x) v = nd(rng);
        for (float& v : h_fo0) v = nd(rng);
        for (float& v : h_r0) v = nd(rng);
        for (float& v : h_st0) v = nd(rng);
        for (float& v : h_w) v = nd(rng);

        float *d_w = nullptr, *d_st = nullptr;
        ck(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
        ck(cudaMalloc(&d_st, h_st0.size() * sizeof(float)));
        ck(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_st, h_st0.data(), h_st0.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.imm_acc, h_fo0.data(), C * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(g.def_acc, h_r0.data(), C * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<int> defer_at(kLayers, kUsed);
        defer_at[0] = 0;   // layer 0 defers all misses; layer 1 merges into def_acc with prev_w + prev_state
        bell_ring_defer(g.slots, g.ids, g.w, kExperts, kUsed, kUsed, 0, 0, g.x, g.hx_def[0], g.hx_def[1], C, g.bell,
                        g.seq, g.st);
        bell_add_ink_defer(g.bell, g.seq, g.hy_imm, g.imm_acc, g.hy_def[0], g.hy_def[1], nullptr, nullptr, nullptr, C,
                           kTaps, 1, g.st);
        bell_ring_defer(g.slots + kExperts, g.ids + kUsed, g.w + kUsed, kExperts, kUsed, kUsed, kUsed, 1, g.x + C,
                        g.hx_def[0], g.hx_def[1], C, g.bell, g.seq, g.st);
        bell_add_ink_defer(g.bell, g.seq, g.hy_imm, g.imm_acc, g.hy_def[0], g.hy_def[1], g.def_acc, d_w, d_st, C, kTaps,
                           1, g.st);

        int ans = 0, dr = 0;
        bool jobs_ok = true;
        const bool fin = serve_defer(g, h_x, 1, 9, defer_at, 100, &ans, &dr, &jobs_ok);
        const float norm = 1.f / std::sqrt((float) (kTaps + 1));
        std::vector<float> want_fo = h_fo0, want_r = h_r0, want_st = h_st0;
        for (int c = 0; c < C; ++c) {
            want_fo[c] += answer_val(1, 9, 1, c);
            const float d = answer_val(0, 9, 2, c);
            want_r[c] += d * (1.f + h_w[(size_t) c * kTaps + (kTaps - 1)]) * norm;
            want_st[(size_t) (kTaps - 2) * C + c] += d;
        }
        expect(fin && jobs_ok && ans == 2 && dr == 1 &&
                   max_abs_diff(down(g.imm_acc, C), want_fo) < 1e-5f &&
                   max_abs_diff(down(g.def_acc, C), want_r) < 1e-4f &&
                   max_abs_diff(down(d_st, h_st0.size()), want_st) < 1e-5f,
               "bell_add_ink_defer: exact f_conv + prev_state patch under doorbell");
        cudaFree(d_w);
        cudaFree(d_st);
    }

    check_sentinel();
    check_capacity();

    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess && e != cudaErrorNotReady) {
        std::printf("CUDA: %s\n", cudaGetErrorString(e));
        ++failed;
    }
    std::printf("%d checks, %d failed\n", checks, failed);
    return failed ? 1 : 0;
}
