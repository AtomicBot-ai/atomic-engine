// Windows x64, VS 2022 x64 Native Tools Command Prompt, CUDA Toolkit.
// Run from the unpacked R2 Windows bundle (engine/ contains the patched sources).
// set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
// cl.exe /nologo /std:c++20 /EHsc /O2 /MD /utf-8 /Iengine\src\poly /Iengine\include /I"%CUDA_PATH%\include" cache_probe.cpp /Fe:cache_probe.exe /link /LIBPATH:"%CUDA_PATH%\lib\x64" cudart.lib psapi.lib
// cache_probe.exe
//
// Only this translation unit is needed. The real lane owns its streams, events,
// seed, prompt ranking, accepted-window accounting and uploads. No GGUF, kernels
// or inference worker. The test compares every matrix in the arena on device 0.

#if !defined(_WIN64) || !defined(_M_X64)
#error Build cache_probe.cpp with the Windows x64 compiler
#endif
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#define _CRT_SECURE_NO_WARNINGS
#define STRATA_DS41_IMPACT_PROBE 1
#include <windows.h>
#include <psapi.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cpu_experts.hpp"
#include "dsv41_prefill_batch.hpp"
#include "dsv41_schedule.hpp"
#include "dsv41_memory_plan.hpp"
#include "dsv41_adapt.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/quantize_act.hpp"

#ifndef STRATA_DS41_R2_CUDA
#error Use the Windows CUDA R2 source tree
#endif

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void ck(cudaError_t code, const char* operation) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string(operation) + " failed with " + cudaGetErrorString(code));
}
[[noreturn]] void unexpected_probe_call() {
    throw std::logic_error("cache probe entered model execution");
}
} // namespace

// The included implementation also defines the inference methods. Supply only
// the layout information they need and fail if any arithmetic runs.
namespace strata::kernels {
bool native_mmvq_ids_supported(int type) { return type == 16; }
size_t native_q8_1_bytes(int n, int cols) { return size_t(n / 32) * 36 * cols; }
bool native_mmvq_slots(int, const MmvqSlots&, int, int, int, void*) { unexpected_probe_call(); }
void native_quantize_q8_1(const float*, void*, int, int, void*) { unexpected_probe_call(); }
void quantize_q8_K(const float*, uint8_t*, int64_t, void*) { unexpected_probe_call(); }
} // namespace strata::kernels

namespace strata::core {
std::optional<uint64_t> available_host_bytes() {
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    if (!GlobalMemoryStatusEx(&m)) return {};
    return std::min(m.ullAvailPhys, m.ullAvailPageFile);
}
} // namespace strata::core

namespace strata::poly {
#include "dsv41_memory.inc"

using SparkClock = std::chrono::steady_clock;
double spark_elapsed(SparkClock::time_point t) {
    return std::chrono::duration<double, std::milli>(SparkClock::now() - t).count();
}

// A hit exercises dispatch and join, without evaluating synthetic weight bytes.
// Cache copies run on the calling thread, outside this worker.
Aside::Aside() = default;
Aside::~Aside() = default;
void Aside::start(const std::function<void()>& fn) {
    require(!fn_, "overlapping submissions");
    fn_ = &fn;
}
void Aside::finish() {
    require(fn_ != nullptr, "join without submission");
    fn_ = nullptr;
}
void ds41_r2_swiglu(const float*, float*, int, int, float, void*) { unexpected_probe_call(); }
void swiglu_clamp_q8_rows(float*, uint8_t*, int, int, float, void*) { unexpected_probe_call(); }
bool ds41_down_q8k(int, const uint8_t*, const void*, float*, int, bool, void*) { unexpected_probe_call(); }
bool ds41_gate_up_q8k(int, const uint8_t*, const void*, float*, int, bool, void*) { unexpected_probe_call(); }
bool ds41_prompt_down_q8k(int, const uint8_t*, const void*, float*, int, int, void*) { unexpected_probe_call(); }
bool ds41_ordered_routes(bool, int, const Ds41RouteWeights&, const void*, float*, int, void*) { unexpected_probe_call(); }
bool ds41_partial_attention() { unexpected_probe_call(); }

struct Layer {
    const uint8_t *exp_gate, *exp_up, *exp_down;
    size_t gu_bytes, u_bytes, d_bytes, gu_stride, u_stride;
    bool moe = true;
    int gu_type = 16, d_type = 16;
    bool mixed() const { return false; }
    size_t gu2() const { return gu_bytes + u_bytes; }
};
struct Engine {
    uint64_t limit = UINT64_MAX;
    std::optional<uint64_t> effective_host_avail_bytes() const {
        return std::min(limit, core::available_host_bytes().value_or(0));
    }
    int prefill_request_tokens() const { return 3; }
};
// Only needed to compile the model startup methods at the ends of the .inc
// files. The probe constructs the lane directly to bound its device allocation.
struct DeepSeek4 : Engine {
    bool soft_mmap_, pool_, split_, attn_stage_, ds41_requant_;
    int n_swap_, n_used_, n_embd_, n_ff_exp_, n_layer_, n_expert_, asked_reserve_mib_;
    std::vector<int> prior_, mirror_of_;
    struct { bool gpu_experts, lock_experts, graphs; int vram_reserve_mib, max_context; } opt_;
    struct { bool file, plan_hybrid, plan_cache; std::shared_ptr<Dsv41Hybrid> hybrid; } spark_;
    std::vector<Layer> layers_;
    struct { Workers* get() { return nullptr; } } workers_;
    bool cold_lut_active() { unexpected_probe_call(); }
    void* hmalloc(size_t, const char*) { unexpected_probe_call(); }
    void* dmalloc(size_t, const char*) { unexpected_probe_call(); }
    void trim_mapped_experts(bool, uint64_t) { unexpected_probe_call(); }
    void spark_cache() { unexpected_probe_call(); }
    bool service_idle_seed(bool);
    void on_loaded();
    void spark_hybrid();
};
#include "dsv41_hybrid.inc"
#include "dsv41_preload.inc"

namespace {
constexpr size_t triples = Ds41Schedule::layers;
constexpr size_t slots = 3 * triples;
constexpr size_t entries = ds41_budget::max_entries;
constexpr size_t prompt_id = 39 * 384 + 16;
constexpr size_t accepted_id = 128, rejected_id = 64;
static_assert(slots == Ds41Schedule::full_min && triples == 40);

// Both prompt tiles must run on layer 39. Its final one-row tile hits slot 0.
constexpr size_t seed_expert(size_t slot) { return slot == 0 ? 39 * 384 + 1 : slot; }

void configure() {
    auto set = [](const char* name, const char* value) {
        const auto key = std::string("STRATA_POLY_DS41_") + name;
        require(_putenv_s(key.c_str(), value) == 0, "cannot configure probe environment");
    };
    for (auto k : {"ASYNC_SEED", "HYBRID_TRIPLES", "HOT_LIST", "RD09_TRACE", "ROUTE_TRACE",
                   "PREFILL_RELEASE", "MICRO_COST", "DECODE_FORECAST", "FULL_SIX"})
        set(k, "");
    for (auto k : {"SCHEDULE", "HYBRID", "HYBRID_DOWN", "HYBRID_GU", "HYBRID_GU_HOT",
                   "RD09_ORDERED", "EXPERT_RAM_TRACE", "PREFILL_WIDE", "LONG", "GPU_BATCH",
                   "DRAFT_CACHE", "PERSIST", "NEW_PROMPT", "VERIFY_SWAP", "VERIFY_SWAP_TRACE"})
        set(k, "1");
    set("DSPARK", "synthetic");
    set("MICRO_HEAD", "synthetic");
    set("MICRO_CAP", "40");
    set("MICRO_PHASE", "both");
    set("PREFILL_PAGES", "slices");
    set("VERIFY_SWAP_EVERY", "32");
    set("VERIFY_SWAP_MAX", "16");
    set("VERIFY_SWAP_TOTAL", "256");
    require(Ds41PrefillBatch::long_spark(8192) && Ds41PrefillBatch::phase_head(0) &&
            Ds41PrefillBatch::phase_head(1), "B40 dispatch flags inactive");
}

struct Profile {
    char path[MAX_PATH]{};
    Profile() {
        char dir[MAX_PATH]{};
        const auto n = GetTempPathA(MAX_PATH, dir);
        require(n && n < MAX_PATH && GetTempFileNameA(dir, "r2c", 0, path), "temporary profile path");
    }
    ~Profile() { DeleteFileA(path); }
    void write() const {
        std::vector<uint32_t> prior(entries);
        for (size_t i = 0; i < triples; ++i) prior[seed_expert(i)] = uint32_t(triples - i);
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(prior.data()), prior.size() * sizeof(uint32_t));
        out.close();
        require(bool(out), "writing temporary preload counts");
    }
};

// Reserve the entire pointer layout, commit only the selected experts. A cold
// down matrix has a valid first page and a missing final page until warmed.
struct Weights {
    const size_t page = ds41_page_bytes(), bytes = 2 * page;
    uint8_t* base = static_cast<uint8_t*>(
        VirtualAlloc(nullptr, 3 * entries * bytes, MEM_RESERVE, PAGE_NOACCESS));
    Weights() { require(base != nullptr, "VirtualAlloc reserve"); }
    ~Weights() { VirtualFree(base, 0, MEM_RELEASE); }
    uint8_t* ptr(size_t id, size_t matrix) const {
        return base + (matrix * entries + id) * bytes;
    }
    CpuExpert job(size_t id, int row) const {
        return {ptr(id, 0), ptr(id, 1), ptr(id, 2), 1.f, row};
    }
    void fill(size_t id, bool cold = false) const {
        for (size_t m = 0; m < 3; ++m) {
            auto* p = ptr(id, m);
            const size_t n = cold && m == 2 ? page : bytes;
            require(VirtualAlloc(p, n, MEM_COMMIT, PAGE_READWRITE) == p, "VirtualAlloc commit");
            for (size_t j = 0; j < n; ++j) p[j] = uint8_t(17 * id + 53 * m + j + j / 251);
            require(Dsv41Memory::in_working_set(p, n), "written pages missing from working set");
        }
    }
};

struct Arena {
    void *host = nullptr, *gpu = nullptr;
    ~Arena() {
        if (gpu) cudaFree(gpu);
        if (host) cudaFreeHost(host);
    }
    void allocate(size_t stride) {
        ck(cudaMallocHost(&host, Ds41CudaExperts::pinned(stride, true, slots, false)), "cudaMallocHost");
        ck(cudaMalloc(&gpu, slots * stride + Ds41CudaExperts::extra), "cudaMalloc");
    }
    void compare(const Weights& w, size_t tail, const char* stage) const {
        // Narrow base arena stores every down first, then interleaved gate/up.
        std::vector<uint8_t> result(slots * w.bytes);
        ck(cudaMemcpy(result.data(), gpu, result.size(), cudaMemcpyDeviceToHost), "cache readback");
        for (size_t i = 0; i < triples; ++i) {
            const size_t id = i == triples - 1 ? tail : seed_expert(i);
            for (size_t m = 0; m < 3; ++m) {
                const size_t slot = m == 2 ? i : triples + 2 * i + m;
                if (std::memcmp(result.data() + slot * w.bytes, w.ptr(id, m), w.bytes)) {
                    std::fprintf(stderr, "%s mismatch slot=%zu id=%zu matrix=%zu\n", stage, i, id, m);
                    throw std::runtime_error("device bytes differ from expected host triple");
                }
            }
        }
        std::printf("DS41_CACHE_PROBE stage=%s tail=%zu compared=%zu\n", stage, tail, result.size());
    }
};

void run() {
    configure();
    ck(cudaSetDevice(0), "select CUDA device");
    size_t free = 0, total = 0;
    ck(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
    ds41_sched.workspace(free, ds41_budget::GiB);
    ds41_sched.configure(slots, slots);
    ds41_budget::active.reserve = ds41_budget::GiB;
    Engine owner;
    Weights w;
    std::vector<Layer> layers;
    for (size_t i = 0; i < triples; ++i) {
        const auto e = w.job(i * 384, 0);
        layers.push_back({e.gate, e.up, e.down, w.bytes, w.bytes, w.bytes, w.bytes, w.bytes});
        w.fill(seed_expert(i));
    }
    w.fill(prompt_id);
    w.fill(accepted_id, true);
    w.fill(rejected_id);
    Profile profile;
    profile.write();
    Arena arena;
    arena.allocate(w.bytes);
    Ds41CudaExperts lane(slots, w.bytes, arena.host, arena.gpu, true, false);
    lane.enable_growth(slots, 0, free);
    lane.seed(layers, 384, profile.path, [&](size_t headroom) {
        return Dsv41Memory::cache_available(owner.effective_host_avail_bytes().value_or(0)) >=
               ds41_budget::active.reserve + headroom;
    });
    lane.bind_prompt(&owner);
    require(ds41_sched.seeded && ds41_sched.direct && lane.prompt_cache_active(),
            "need a complete seed and at least 2 GiB plus staging of free RAM and commit");
    arena.compare(w, triples - 1, "seed");

    Dsv41Memory mem(&owner, true);
    require(Dsv41Memory::active == &mem, "memory scope not active");
    mem.change(0);
    int by[] = {0, 1}, starts[] = {0, 2, 2};
    CpuExpert jobs[] = {w.job(prompt_id, 0), w.job(prompt_id, 1)};
    uint8_t down[2 * Dsv41Hybrid::q8k_bytes]{}, input[2 * Dsv41Hybrid::input_bytes]{};
    Dsv41Hybrid::Batch b{jobs, by, starts, nullptr, 1, 2, 16, 16, w.bytes, w.bytes, 1.f,
                         down, input, [](const float*, void*, int64_t) { unexpected_probe_call(); }};
    require(!lane.submit_prompt(b), "early prompt hit");
    jobs[0] = w.job(seed_expert(0), 0);
    b.rows = starts[1] = 1;
    require(lane.submit_prompt(b) != nullptr, "expected final prompt hit");
    arena.compare(w, triples - 1, "before_join");
    lane.join(0);
    arena.compare(w, prompt_id, "new_prompt");

    mem.change(1);
    b.rows = b.groups = 2;
    jobs[0] = w.job(accepted_id, 0);
    jobs[1] = w.job(rejected_id, 1);
    Dsv41Hybrid& hybrid = lane;
    const auto period = [&] {
        for (int i = 0; i < 32; ++i) {
            Dsv41HybridStats stats{};
            require(!hybrid.submit(b, stats) && stats.swap_pending, "missing verify observations");
            hybrid.after_verify(1); // only row zero survived keep()
        }
    };
    const auto* cold = jobs[0].down;
    require(!Dsv41Memory::in_working_set(cold, w.bytes), "expected a cold final page");
    period();
    arena.compare(w, prompt_id, "cold");
    w.fill(accepted_id);
    owner.limit = ds41_budget::active.reserve; // no room above the engine floor
    period();
    arena.compare(w, prompt_id, "reserve");
    owner.limit = UINT64_MAX;
    period();
    arena.compare(w, accepted_id, "verify_swap");
    Dsv41HybridStats stats{};
    const auto* hit = hybrid.submit(b, stats);
    require(hit && hit->on_gpu[0] && !hit->on_gpu[1], "published keys disagree with accepted prefix");
    hybrid.join(0);
}
} // namespace
} // namespace strata::poly

int main() {
    try {
        strata::poly::run();
        std::puts("PASS DS41_CACHE_PROBE Windows x64 CUDA");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL DS41_CACHE_PROBE %s\n", e.what());
        return 1;
    }
}
