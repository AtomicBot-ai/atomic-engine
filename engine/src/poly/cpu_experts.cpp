// src/poly/cpu_experts.cpp - see the header.
#include "cpu_experts.hpp"
#if defined(STRATA_DS41_R2_CUDA) && defined(STRATA_POLY_HAVE_CPU_IQ8)
#include "../quant/registry.hpp"
#endif
#include "dsv41_groups.hpp"
#include "dsv41_prefill_batch.hpp"
#include "cpu_iq_avx2_8row.hpp"
#include "cpu_iq_q81.hpp"

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

#include "strata/platform/cpu_relax.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace strata::poly {
#include "dsv41_memory.inc"
#if defined(STRATA_DS41_R2_CUDA) && defined(STRATA_POLY_HAVE_CPU_IQ8)
namespace detail {
extern const Dsv41Dots ds41_gather_avx2;
extern const Dsv41Dots ds41_fast_avx2;
void ds41_q2_one_avx2(int, float*, const void*, const void*);
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
extern const Dsv41Dots ds41_gather_vnni;
extern const Dsv41Dots ds41_fast_vnni;
void ds41_q2_one_vnni(int, float*, const void*, const void*);
#endif
}
#endif
#ifdef STRATA_DS41_R2_CUDA
#define STRATA_DS41_WINDOW_PAGES
#include "dsv41_expert_pages.inc"
#endif

#ifdef STRATA_POLY_HAVE_IQ2XS_AVX2
namespace detail {
void cpu_iq2xs_avx2_dot_rows(int n, int rows, float* s, const void* w, const void* const* a);
}  // namespace detail
#endif

quant::DotRowsFn cpu_dot_rows(quant::Type type, quant::Arith arith) noexcept {
#ifdef STRATA_POLY_HAVE_IQ2XS_AVX2
    if (type == quant::Type::IQ2_XS && arith == quant::Arith::Avx2 && quant::isa_ok(quant::Isa::Avx2))
        return detail::cpu_iq2xs_avx2_dot_rows;
#endif
    return quant::dot_rows_kernel(type, arith);
}

namespace {

// Rows of gate and up, and of down, a task.  With fewer tasks than several a thread, the last round left threads
// idle at the end of every layer: 64 rows gave Tiel's 512-row experts 8 tasks each, and its down products 32 tasks.
constexpr int kRowsPerTask = 32;
constexpr int kRowsStep = 4;   // a gate and up task's rows are a multiple of this, from it up to kRowsPerTask
constexpr int kRowsPerDownTask = 16;
constexpr int kRowsOnCaller = 4;   // up to this many rows' activations are quantized by the caller's thread
constexpr int kSpinsBeforeSleep = 20000;   // legacy fallback (~0.3-1 ms of pause instructions)
constexpr int kSpinCheckBatch = 256;       // check steady_clock every 256 pauses (~5-10 us, negligible overhead)

// Time-based hybrid spin-wait budget in microseconds (STRATA_POLY_CPU_SPIN_US).
// Bridges GPU layer/draft gaps (0.5-2.0 ms) so Windows 11 workers avoid OS WaitOnAddress wake jitter across 40 layers/step.
// Set STRATA_POLY_CPU_SPIN_US=0 to revert to legacy fixed kSpinsBeforeSleep.
int64_t cpu_spin_us() noexcept {
    static const int64_t us = []() -> int64_t {
        const char* v = std::getenv("STRATA_POLY_CPU_SPIN_US");
        if (v && *v) {
            const long long n = std::atoll(v);
            if (n <= 0) return 0;
            return n > 20000 ? 20000 : static_cast<int64_t>(n);
        }
#if defined(_WIN32)
        return 2500;
#else
        return 0;
#endif
    }();
    return us;
}

namespace Q = strata::quant;

// A weight type's rows: its dot product and the quantizer of the activations that product reads, from Strata's quant
// layer (src/quant) in the arithmetic this CPU's ggml-cpu build runs, so the products are the ones ggml-cpu gave.
// The layer has no rows for the float types (F32, F16, BF16): those are multiplied here, a value at a time, with the
// activations left as floats and the sum kept in a double.  That is not ggml-cpu's order of additions.
using ActFn = void (*)(const float* x, void* y, int64_t n);
using DotFn = void (*)(int n, float* s, const void* w, const void* a);

void act_floats(const float* x, void* y, int64_t n) { std::memcpy(y, x, (size_t) n * sizeof(float)); }

void dot_f32(int n, float* s, const void* w, const void* a) {
    const float* wf = (const float*) w;
    const float* af = (const float*) a;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) wf[i] * af[i];
    *s = (float) acc;
}

void dot_f16(int n, float* s, const void* w, const void* a) {
    const uint16_t* wh = (const uint16_t*) w;
    const float* af = (const float*) a;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) Q::fp16_to_fp32(wh[i]) * af[i];
    *s = (float) acc;
}

void dot_bf16(int n, float* s, const void* w, const void* a) {
    const uint16_t* wb = (const uint16_t*) w;
    const float* af = (const float*) a;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) Q::f32_from_bits((uint32_t) wb[i] << 16) * af[i];
    *s = (float) acc;
}

struct Rows {
    DotFn dot = nullptr;
    Q::DotRowsFn dots = nullptr;   // the same products for several activation rows at once, where there is one
    Q::DotX4Fn x4 = nullptr;       // four weight rows against one activation row, each value dot's bits, where there is one
    ActFn act = nullptr;
    bool iq2_window = false;
    bool ds41_ordered_dot = false; // Keep the single-row AVX2 reduction even when weights are shared.
    int weight_type = 0;   // GGML weight type id (for opt-in STRATA_POLY_CPU_IQ8=1 8-token AVX2/VNNI dispatch)
    int blck = 1;          // values a block of the weights
    int act_blck = 1;      // values a block of the activations
    size_t act_block = 4;  // bytes a block of the activations
    int act_type = 0;      // which activations: two types with the same one share a row of them
    size_t row(int64_t n) const { return (size_t) (n / act_blck) * act_block; }

    void ds41_rows(int n, int m, float* out, const void* w, const void* const* a) const {
        if (!ds41_ordered_dot || (m > 1 && dots)) return dots(n, m, out, w, a);
        for (int k = 0; k < m; ++k) dot(n, out + k, w, a[k]);
    }
};

#ifdef STRATA_POLY_HAVE_CPU_IQ8
bool ds41_avx2() {
    return Q::default_arith() == Q::Arith::Avx2 && Q::isa_ok(Q::Isa::Avx2);
}

#ifdef STRATA_DS41_R2_CUDA
// The CUDA projection of each extended format follows the one-row AVX2
// reduction. IQ8 can pair different lanes for Q3_K, Q4_K and IQ2_S. Pin
// the same dot on hits and misses, including the tail of a prompt tile.
bool ds41_select(Rows& t) {
    if (!Dsv41Hybrid::ordered_type(t.weight_type) || t.act_type != (int) Q::Type::Q8_K) return false;
    if (!Dsv41Hybrid::extended_type(t.weight_type)) return true;
    const auto* one = Q::dot_kernel(static_cast<Q::Type>(t.weight_type), Q::Arith::Avx2, Q::Isa::Avx2);
    if (!one || one->isa != Q::Isa::Avx2 || one->act != Q::Type::Q8_K) return false;
    // rows_of already queried the AVX2 row kernel. Only share weights
    // when its original single-row dot is the one pinned for CUDA parity.
    // Keep IQ8 and x4 out of this path, including on a short final tile.
    static const bool allow_rows = [] {
        const char* v = std::getenv("STRATA_QUANT_ROWS4");
        return !(v && v[0] == '0');
    }();
    const auto type = static_cast<Q::Type>(t.weight_type);
    if (!allow_rows || t.dot != one->fn) t.dots = nullptr;
    else if (type == Q::Type::IQ1_S || type == Q::Type::Q2_K)
        t.dots = Q::ds41_avx2_rows(type, one->fn);
    else if (type != Q::Type::Q3_K && type != Q::Type::IQ2_S && type != Q::Type::Q4_K)
        t.dots = nullptr;
    t.dot = one->fn;
    t.x4 = nullptr;
    t.ds41_ordered_dot = true;
    return true;
}
#endif
#endif

Rows rows_of(int type) {
    Rows r;
    r.weight_type = type;
    const Q::TypeInfo* t = Q::type_info(type);
    if (t == nullptr) return r;
    if (t->type == Q::Type::F32 || t->type == Q::Type::F16 || t->type == Q::Type::BF16) {
        r.dot = t->type == Q::Type::F32 ? dot_f32 : t->type == Q::Type::F16 ? dot_f16 : dot_bf16;
        r.act = act_floats;
        return r;
    }
    const Q::TypeInfo* a = t->has_dot ? Q::type_info(t->act) : nullptr;
    if (a == nullptr) return r;
    const Q::Arith arith = Q::default_arith();
    const Q::DotKernel* dot = Q::dot_kernel(t->type, arith);
    const Q::ActKernel* act = Q::act_kernel(t->act, arith);
    if (dot == nullptr || act == nullptr) return r;
    r.dot = dot->fn;
    r.dots = cpu_dot_rows(t->type, arith);
    // the layer's four-row kernel of dot's own level only: one of another level (AVX-512 beside the AVX2 Q4_K the
    // table keeps) need not give dot's bits.  cpu_x4_test checks that each one taken here does.
    const Q::DotX4Kernel* x4 = Q::dot_x4_kernel(t->type, arith, dot->isa);
    if (x4 != nullptr && x4->isa == dot->isa) r.x4 = x4->fn;
    r.act = act->fn;
    r.blck = t->blck;
    r.act_blck = a->blck;
    r.act_block = a->bytes;
    r.act_type = (int) t->act;
    return r;
}

// Only expert execution may opt into this private activation layout. Keep the
// public CPU dot API and its Q8_K callers unchanged.
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && !defined(STRATA_USE_HIP)
template <int Type>
Rows iq_q81() {
    Rows r;
    r.dot = detail::iq_q81_one<Type>;
    r.dots = detail::iq_q81_rows<Type>;
    r.act = detail::quantize_iq_q81;
    r.weight_type = Type;
    r.blck = r.act_blck = 256;
    r.act_block = sizeof(detail::IqQ81Block);
    r.act_type = -1;  // never share with a ggml activation or use its Q8_K fast paths
    return r;
}
#endif

int iq_mode() noexcept {
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && !defined(STRATA_USE_HIP)
    static const int mode = [] {
        const char* v = std::getenv("STRATA_POLY_CPU_IQ_Q81");
        if (!v) return 0;
        const int requested = std::strcmp(v, "ordered") == 0 ? 2 : std::strcmp(v, "1") == 0 ? 1 : 0;
        if (!requested || !Q::isa_ok(Q::Isa::Avx2)) return 0;
        std::fprintf(stderr, "strata-poly: CPU IQ Q8_1 enabled (IQ2_XS, IQ2_S, IQ3_XXS, ordered=%d)\n",
                     requested == 2 ? 1 : 0);
        return requested;
    }();
    return mode;
#else
    return 0;
#endif
}

Rows expert_rows(int type) {
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && !defined(STRATA_USE_HIP)
    if (iq_mode()) {
        switch (static_cast<Q::Type>(type)) {
            case Q::Type::IQ2_XS:  return iq_q81<17>();
            case Q::Type::IQ2_S:   return iq_q81<22>();
            case Q::Type::IQ3_XXS: return iq_q81<18>();
            default: break;
        }
    }
#endif
    return rows_of(type);
}

thread_local bool in_task = false;   // this thread is running a task of a batch

constexpr int kUses = 16;   // an expert's uses taken together by the gate and up products (covers M<=15 verify windows)

std::atomic<int> g_cpu_iq8_override{-1};

// s[q][k] = weight row q of the nr rows at w (row_bytes apart) times activation row a[k], for k < m: four rows a call
// where the format has a four-row kernel and no several-activations kernel covers the uses, else a row a call.  Every
// value is the bits of t.dot's for that pair, whichever way it is taken.
int cpu_iq8_min_m(int type, bool has_dots) noexcept {
    static const int env_min_m = [] {
        const char* v = std::getenv("STRATA_POLY_CPU_IQ8_MIN_M");
        if (v && *v) {
            const int n = std::atoi(v);
            if (n >= 1 && n <= kUses) return n;
        }
        return 0;
    }();
    if (env_min_m > 0) return env_min_m;
    // Types without a 4-row dot_rows_kernel (IQ2_XS, IQ3_S) or whose dot_rows_kernel tiles by <=2 / is slower
    // than 8-row AVX2/VNNI (Q4_K, Q5_K, Q6_K, IQ4_XS) win starting at m >= 2; types with a fast 4-row dot_rows_kernel
    // (Q3_K, IQ2_XXS, IQ3_XXS, IQ2_S) use t.dots for m=2..4 and switch to single-pass 8-row at m >= 5.
    if (!has_dots || type == 12 || type == 13 || type == 14 || type == 17 || type == 21 || type == 23) return 2;
    return 5;
}

void products(const Rows& t, int n, int nr, int m, float (*s)[kUses], const uint8_t* w, size_t row_bytes,
              const void* const* a) {
    if (t.iq2_window || t.ds41_ordered_dot) {
        for (int q = 0; q < nr; ++q) t.ds41_rows(n, m, s[q], w + (size_t) q * row_bytes, a);
        return;
    }
    if (t.act_type >= 0 && m >= cpu_iq8_min_m(t.weight_type, t.dots != nullptr) && (n % 256) == 0 && cpu_iq8_enabled() &&
        cpu_iq8_supported(t.weight_type)) {
        for (int q = 0; q < nr; ++q) {
            cpu_iq8_dot_rows(t.weight_type, n, m, s[q], w + (size_t) q * row_bytes, a);
        }
        return;
    }
    if (nr == 4 && t.x4 && !(m > 1 && t.dots)) {
        for (int k = 0; k < m; ++k) {
            float o[4];
            t.x4(n, o, w, row_bytes, a[k]);
            for (int q = 0; q < 4; ++q) s[q][k] = o[q];
        }
        return;
    }
    for (int q = 0; q < nr; ++q) {
        const uint8_t* row = w + (size_t) q * row_bytes;
        if (m > 1 && t.dots) t.dots(n, m, s[q], row, a);
        else for (int k = 0; k < m; ++k) t.dot(n, s[q] + k, row, a[k]);
    }
}

}  // namespace

bool cpu_iq_ordered() noexcept { return iq_mode() == 2; }

bool cpu_iq8_enabled() noexcept {
    const int ov = g_cpu_iq8_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_CPU_IQ8");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on;
}

void cpu_iq8_override(int mode) noexcept {
    g_cpu_iq8_override.store(mode, std::memory_order_relaxed);
}

bool cpu_iq8_supported(int type) noexcept {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
    if (!Q::isa_ok(Q::Isa::Avx2)) return false;
    switch (type) {
        case 11:  // Q3_K
        case 12:  // Q4_K
        case 13:  // Q5_K
        case 14:  // Q6_K
        case 16:  // IQ2_XXS
        case 17:  // IQ2_XS
        case 18:  // IQ3_XXS
        case 21:  // IQ3_S
        case 22:  // IQ2_S
        case 23:  // IQ4_XS
            return true;
        default:
            return false;
    }
#else
    (void) type;
    return false;
#endif
}

void cpu_iq8_dot_rows(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
    if (Q::isa_ok(Q::Isa::AvxVnni)) {
        detail::cpu_iq8_dot_rows_avxvnni(type, n, m, out, w_row, act_rows);
        return;
    }
#endif
    detail::cpu_iq8_dot_rows_avx2(type, n, m, out, w_row, act_rows);
#else
    (void) type; (void) n; (void) m; (void) out; (void) w_row; (void) act_rows;
#endif
}

CpuDotX4 cpu_dot_x4(int type) {
    const Rows r = rows_of(type);
    CpuDotX4 out;
    if (r.x4 != nullptr) out.one = r.dot, out.four = r.x4;
    return out;
}

Workers::Workers(int threads) : busy_((size_t) std::max(threads - 1, 0)) {
    for (int i = 1; i < threads; ++i) th_.emplace_back([this, i] { loop(i - 1); });
}

int Workers::pin(const std::vector<int>& cpus) {
    if (cpus.empty()) return 0;
#if defined(__linux__)
    int done = 0;
    for (size_t i = 0; i < th_.size(); ++i) {
        const int c = cpus[i % cpus.size()];
        if (c < 0 || c >= CPU_SETSIZE) continue;
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(c, &set);
        if (pthread_setaffinity_np(th_[i].native_handle(), sizeof set, &set) == 0) ++done;
    }
    return done;
#else
    return 0;
#endif
}

bool parse_cpu_list(const std::string& s, std::vector<int>& out) {
    out.clear();
    size_t i = 0;
    const auto number = [&](int& v) {
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        long n = 0;
        for (; i < s.size() && s[i] >= '0' && s[i] <= '9'; ++i) {
            n = n * 10 + (s[i] - '0');
            if (n > 1 << 20) return false;
        }
        v = (int) n;
        return true;
    };
    while (i < s.size()) {
        int a = 0, b = 0;
        if (!number(a)) return false;
        b = a;
        if (i < s.size() && s[i] == '-') {
            ++i;
            if (!number(b) || b < a) return false;
        }
        for (int c = a; c <= b; ++c) out.push_back(c);
        if (i < s.size()) {
            if (s[i] != ',' || i + 1 == s.size()) return false;
            ++i;
        }
    }
    return !out.empty();
}

std::vector<int> worker_cpu_order(std::vector<CpuSlot> cpus) {
    std::vector<int> order;
    if (cpus.empty()) return order;
    std::sort(cpus.begin(), cpus.end(), [](const CpuSlot& a, const CpuSlot& b) { return a.cpu < b.cpu; });
    // the first performance core (or the first core of all where there is none): the caller's
    int first = -1;
    for (const CpuSlot& c : cpus)
        if (!c.efficient) {
            first = c.core;
            break;
        }
    if (first < 0) first = cpus.front().core;
    std::vector<int> seen, firsts, efficient, seconds, own;
    for (const CpuSlot& c : cpus) {
        if (c.core == first) {
            own.push_back(c.cpu);
        } else if (c.efficient) {
            efficient.push_back(c.cpu);
        } else if (std::find(seen.begin(), seen.end(), c.core) == seen.end()) {
            seen.push_back(c.core);
            firsts.push_back(c.cpu);
        } else {
            seconds.push_back(c.cpu);
        }
    }
    for (const std::vector<int>* v : {&firsts, &efficient, &seconds, &own}) order.insert(order.end(), v->begin(), v->end());
    return order;
}

std::vector<CpuSlot> cpu_slots() {
    std::vector<CpuSlot> out;
#if defined(__linux__)
    cpu_set_t may;
    if (sched_getaffinity(0, sizeof may, &may) != 0) return out;
    const auto read_int = [](const std::string& path, int& v) {
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) return false;
        const bool ok = std::fscanf(f, "%d", &v) == 1;
        std::fclose(f);
        return ok;
    };
    std::vector<int> atom;   // a hybrid Intel CPU's efficiency cores (the cpu_atom PMU's CPUs)
    if (FILE* f = std::fopen("/sys/devices/cpu_atom/cpus", "r")) {
        char buf[512] = {};
        if (std::fgets(buf, sizeof buf, f)) {
            std::string s(buf);
            while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
            if (!parse_cpu_list(s, atom)) atom.clear();
        }
        std::fclose(f);
    }
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &may)) continue;
        const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        int core = c, pkg = 0;
        read_int(dir + "core_id", core);
        read_int(dir + "physical_package_id", pkg);
        out.push_back({c, pkg * 65536 + core, std::find(atom.begin(), atom.end(), c) != atom.end()});
    }
#endif
    return out;
}

Workers::~Workers() {
    quit_.store(true);
    posted_.fetch_add(1);
    posted_.notify_all();
    for (auto& t : th_) t.join();
}

// Whether it ran a task.  next is read before it is counted up, so it stops near n however often a worker comes
// back to a batch whose tasks are taken.  The tasks it ran come off left together, once it finds no more.
bool Workers::drain(Batch& b) {
    int ran = 0;
    while (b.next.load(std::memory_order_relaxed) < b.n) {
        const int i = b.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= b.n) break;
        in_task = true;
        (*b.fn)(i);
        in_task = false;
        ++ran;
    }
    if (ran) b.left.fetch_sub(ran, std::memory_order_release);
    return ran > 0;
}

// A worker with nothing to do only reads posted_: a write by each of them, every turn of the loop, kept run() from
// ever seeing its Batch free for long.  When a batch has been posted since the worker last looked, it raises its
// Busy mark and reads cur_ again before it uses it, so run() can tell when nobody holds its Batch any more: the mark
// is stored and cur_ loaded in that order, and run() stores cur_ and loads the marks in that order (all seq_cst), so
// either the worker finds cur_ empty or run() finds the mark up.
//
// A batch stays posted after its last task is taken, until run() takes it down, and run() cannot while it has no
// CPU.  That happens with more threads than the system runs: a laptop that parks cores under load makes that of
// any count.  So a worker that found no task in what is posted leaves it alone: it pauses, then sleeps, until
// posted_ moves.  Going round the finished batch instead, the workers kept run() off the CPU for the rest of
// their time slices, every batch.
void Workers::loop(int i) {
    // Keep Workers at normal priority: Workers::run() busy-spins at normal priority waiting on b.left,
    // so demoting workers to THREAD_PRIORITY_BELOW_NORMAL causes priority inversion on Windows.
    std::atomic<int>& busy = busy_[(size_t) i].on;
    const int64_t spin_us = cpu_spin_us();
    int idle = 0;
    std::chrono::steady_clock::time_point idle_t0{};
    uint32_t seen = posted_.load() - 1;   // the count at which this worker last found nothing to do
    while (!quit_.load(std::memory_order_relaxed)) {
        const uint32_t now = posted_.load(std::memory_order_acquire);
        if (now != seen) {
            // cur_ is set before posted_ counts: the batch of `now` is there, or a later one, or it is done
            bool ran = false;
            if (cur_.load(std::memory_order_acquire)) {
                busy.store(1);
                Batch* b = cur_.load();
                if (b) ran = drain(*b);
                busy.store(0, std::memory_order_release);
            }
            if (ran) {
                idle = 0;
                continue;
            }
            seen = now;
        }
        if (spin_us > 0) {
            if (idle == 0) idle_t0 = std::chrono::steady_clock::now();
            ++idle;
            if ((idle & (kSpinCheckBatch - 1)) != 0) {
                strata_cpu_pause();
                continue;
            }
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - idle_t0).count();
            if (elapsed < spin_us) {
                strata_cpu_pause();
                continue;
            }
        } else if (++idle < kSpinsBeforeSleep) {
            strata_cpu_pause();
            continue;
        }
        // run() counts posted_ up before it reads sleepers_, and wait() returns at once when posted_ has moved
        sleepers_.fetch_add(1);
        if (!quit_.load()) posted_.wait(seen);
        sleepers_.fetch_sub(1);
        idle = 0;
    }
}

void Workers::run(int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    // One task is nothing to share out.  And a task that shares out work of its own does it alone: there is one
    // batch at a time, and a worker that waited below for the others to let go of theirs would wait for itself.
    if (n == 1 || in_task) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    const std::lock_guard<std::mutex> one(one_);
    Batch b;
    b.fn = &fn;
    b.n = n;
    b.left.store(n);
    cur_.store(&b);
    posted_.fetch_add(1);
    if (sleepers_.load() > 0) posted_.notify_all();
    drain(b);
    cur_.store(nullptr);   // every task is taken: a worker that comes now has nothing to find
    while (b.left.load(std::memory_order_acquire) != 0) strata_cpu_pause();
    for (Busy& w : busy_)
        while (w.on.load() != 0) strata_cpu_pause();
}

Aside::Aside() : th_([this] { loop(); }) {}

Aside::~Aside() {
    quit_.store(true);
    posted_.fetch_add(1);
    posted_.notify_all();
    th_.join();
}

// It pauses between functions, as an idle worker does, and sleeps once that has gone on for long: the next comes a
// few hundred microseconds after the last while a model answers.
void Aside::loop() {
    // Keep Aside at normal priority: Aside::finish() busy-spins at normal priority waiting on done_.
    const int64_t spin_us = cpu_spin_us();
    uint32_t seen = 0;
    int idle = 0;
    std::chrono::steady_clock::time_point idle_t0{};
    while (true) {
        const uint32_t now = posted_.load(std::memory_order_acquire);
        if (quit_.load(std::memory_order_relaxed)) return;
        if (now != seen) {
            seen = now;
            try {
                (*fn_)();
            } catch (...) {
                failed_ = std::current_exception();
            }
            done_.store(now, std::memory_order_release);
            idle = 0;
            continue;
        }
        if (spin_us > 0) {
            if (idle == 0) idle_t0 = std::chrono::steady_clock::now();
            ++idle;
            if ((idle & (kSpinCheckBatch - 1)) != 0) {
                strata_cpu_pause();
                continue;
            }
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - idle_t0).count();
            if (elapsed < spin_us) {
                strata_cpu_pause();
                continue;
            }
        } else if (++idle < kSpinsBeforeSleep) {
            strata_cpu_pause();
            continue;
        }
        // start() counts posted_ up before it reads sleeping_, and wait() returns at once when posted_ has moved
        sleeping_.store(true);
        posted_.wait(seen);
        sleeping_.store(false);
        idle = 0;
    }
}

void Aside::start(const std::function<void()>& fn) {
    finish();   // one function at a time: the one before is done first
    fn_ = &fn;
    posted_.fetch_add(1);
    if (sleeping_.load()) posted_.notify_one();
}

void Aside::finish() {
    const uint32_t want = posted_.load(std::memory_order_relaxed);
    while (done_.load(std::memory_order_acquire) != want) strata_cpu_pause();
    if (failed_) std::rethrow_exception(std::exchange(failed_, nullptr));
}

bool cpu_expert_types_ok(int gu_type, int d_type, int n_embd, int n_ff, std::string& err) {
    for (const int type : {gu_type, d_type}) {
        const Rows t = rows_of(type);
        if (t.dot == nullptr) {
            err = "the CPU has no dot product for tensor type " + std::to_string(type);
            return false;
        }
        const int n = type == gu_type ? n_embd : n_ff;
        if (n % t.blck || n % t.act_blck) {
            err = "a row of " + std::to_string(n) + " values is not whole blocks of tensor type " + std::to_string(type);
            return false;
        }
    }
    return true;
}

// The opt-in mapped prompt path reuses the verifier team without
// installing a verification scope.
static Workers& ds41_workers(Workers& normal, Dsv41Groups* scope, bool wide_prompt) {
    if (!wide_prompt && (!scope || (scope->cpu_probe >= 0 && !(scope->cpu_probe & 1)))) return normal;
    static const int requested = [] {
        const char* text = std::getenv("STRATA_POLY_DS41_EXPERT_THREADS");
        if (!text || !*text) return 0;
        char* end = nullptr;
        const long n = std::strtol(text, &end, 10);
        const unsigned hw = std::thread::hardware_concurrency();
        if (*end || n < 1 || n > 64 || (hw && (unsigned) n > hw))
            throw std::runtime_error("DS41 expert thread count exceeds the CPU or is outside 1..64");
        return (int) n;
    }();
    if (!requested || requested == normal.threads()) return normal;
    static thread_local std::unique_ptr<Workers> team;
    if (!team) team = std::make_unique<Workers>(requested);
    return *team;
}

void cpu_experts(Workers& normal, const CpuExpert* experts, int n, int rows, int gu_type, int u_type, int d_type,
                 int n_embd, int n_ff, const float* x, float limit, bool gelu, float* out,
                 const std::function<void()>* meanwhile, const uint8_t* late, const std::function<void(int)>* wait,
                 float situ_beta, float situ_lb, bool per_job) {
    Rows tg = expert_rows(gu_type), tu = expert_rows(u_type), td = expert_rows(d_type);
    constexpr int variant = 0;
    constexpr bool tiles_of_six = false;
    constexpr bool breakdown = false;
    auto* const scope = Dsv41Groups::current;
    const bool trace = scope && scope->trace;
    const bool iq1_gu = gu_type == (int) Q::Type::IQ1_M && u_type == gu_type;
    const bool iq1_down = d_type == (int) Q::Type::IQ1_M;
#ifdef STRATA_POLY_HAVE_CPU_IQ8
    // Only the target verification window installs this thread-local scope.
    // Prompt batches, the drafter, and the public quant registry stay unchanged.
    const Rows base_g = tg, base_d = td;
    const auto* kernel = &detail::ds41_avx2;
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
    if (scope && variant!=6 && Q::isa_ok(Q::Isa::AvxVnni)) kernel = &detail::ds41_vnni;
#endif
#ifdef STRATA_DS41_R2_CUDA
    // Keep the 1-token reduction for every IQ2 use. Unaccepted siblings
    // can otherwise cross the 2-use XS or 5-use XXS reduction boundary.
    static const bool rd09_ordered=Dsv41Groups::enabled("STRATA_POLY_DS41_RD09_ORDERED");
    const bool ordered_verify=rd09_ordered && scope && n_embd==5120 && n_ff==2304 && rows<=6 && gu_type!=39;
    if (ordered_verify && Dsv41Memory::active && Dsv41Memory::active->phase==0)
        throw std::logic_error("RD10 ordered IQ2 on prefill");
    if (ordered_verify || variant==7 || variant==9) {
        kernel=&detail::ds41_scalar_order_avx2;
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
        if((ordered_verify || variant==7) && Q::isa_ok(Q::Isa::AvxVnni)) kernel=&detail::ds41_scalar_order_vnni;
#endif
    }
#endif
    const bool can_group = scope && ds41_avx2();
#ifdef STRATA_DS41_R2_CUDA
    static const bool new_cpu = Dsv41Groups::enabled("STRATA_POLY_DS41_NEW_CPU");
    static const bool cpu_fast = Dsv41Groups::enabled("STRATA_POLY_DS41_CPU_FAST");
    // Q2_K benefits from the single-use kernel. The IQ2 variants are
    // workload-dependent and remain available with an explicit CPU_FAST=1.
    static const bool auto_q2 = [] {
        const char* v = std::getenv("STRATA_POLY_DS41_CPU_FAST");
        return v && std::strcmp(v, "auto") == 0;
    }();
    // Keep an explicit gather selection. Vector scales reuse the ordered
    // IQ2 dispatch below, including its IQ8 and activation layout checks.
    const bool vector_scales = (cpu_fast || auto_q2) && !new_cpu && can_group && ordered_verify && rows > 0 &&
                               Dsv41Memory::active && Dsv41Memory::active->phase == 1;
    if (new_cpu && can_group && ordered_verify && Dsv41Memory::active &&
        Dsv41Memory::active->phase == 1) {
        kernel = &detail::ds41_gather_avx2;
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
        if (Q::isa_ok(Q::Isa::AvxVnni)) kernel = &detail::ds41_gather_vnni;
#endif
        static thread_local bool reported = false;
        if (trace && !reported) {
            std::fprintf(stderr, "DS41_NEW_CPU gather=1\n");
            reported = true;
        }
    } else if (vector_scales && cpu_fast) {
        kernel = &detail::ds41_fast_avx2;
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
        if (Q::isa_ok(Q::Isa::AvxVnni)) kernel = &detail::ds41_fast_vnni;
#endif
    }
#endif
    if (can_group && scope->iq2 && (rows <= 6 || tiles_of_six) && cpu_iq8_enabled() &&
        cpu_iq8_min_m(16, true) == 5 && cpu_iq8_min_m(17, true) == 2) {
        auto select_iq2 = [&](Rows& t) {
            if (t.act_type != (int) Q::Type::Q8_K) return;
            if (t.weight_type == (int) Q::Type::IQ2_XXS && t.dots) {
                t.dots = kernel->iq2xxs_rows;
                ++scope->xxs_fast;
            } else if (t.weight_type == (int) Q::Type::IQ2_XS) {
                t.dots = kernel->iq2xs_rows;
                ++scope->xs_fast;
            } else return;
            t.iq2_window = true;
            t.x4 = nullptr;
        };
        select_iq2(tg);
        select_iq2(tu);
        select_iq2(td);
    }
    if (can_group && scope->fast && (iq1_gu || iq1_down)) {
        auto select = [kernel](Rows& t) {
            t.dot = kernel->iq1m_one;
            t.dots = kernel->iq1m_rows;
            t.x4 = nullptr;
        };
        if (iq1_gu) { select(tg); select(tu); }
        if (iq1_down) select(td);
        scope->iq1_fast += 2 * int(iq1_gu) + int(iq1_down);
    }
#endif
    using Timer = std::chrono::steady_clock;
#ifdef STRATA_DS41_WINDOW_PAGES
    const auto* const active = Dsv41Memory::active;
    const auto prompt_mode = !scope && active && active->phase == 0 && active->trace &&
        n_embd == Dsv41Hybrid::width && n_ff == Dsv41Hybrid::hidden && gu_type != 39 &&
        !late && !per_job && rows > 0 && rows <= (Ds41PrefillBatch::enabled() ? Ds41PrefillBatch::rows : 6) &&
        (n == Ds41PrefillBatch::used * rows ||
         (Ds41PrefillBatch::micro_head() && n >= rows && n < Ds41PrefillBatch::used * rows)) &&
        Dsv41Groups::enabled("STRATA_POLY_DS41_HYBRID") && std::getenv("STRATA_POLY_DS41_DSPARK")
        ? Ds41ExpertPages::prompt_mode() : Ds41ExpertPages::disabled;
    const bool prompt_trace = prompt_mode != Ds41ExpertPages::disabled;
    const bool wide_prompt = prompt_mode == Ds41ExpertPages::slices;
#else
    constexpr bool prompt_trace = false, wide_prompt = false;
#endif
    const auto start = (trace || breakdown || prompt_trace) ? Timer::now() : Timer::time_point{};
    Workers& workers = ds41_workers(normal, scope, wide_prompt);
    if (trace) scope->worker_count = workers.threads();
    const size_t gu_row = Q::row_bytes(gu_type, n_embd);
    const size_t u_row = Q::row_bytes(u_type, n_embd);
    const size_t d_row = Q::row_bytes(d_type, n_ff);
    const size_t a_bytes = tg.row(n_embd);
    const size_t au_bytes = tu.row(n_embd);
    const size_t h_bytes = td.row(n_ff);
    const bool own_act = tu.act_type != tg.act_type;   // up's dot product takes another quantization

    bool any_lut_gu = false, any_lut_d = false, any_raw_gu = false, any_raw_d = false;
    int lut_g_grp = 0, lut_u_grp = 0, lut_d_grp = 0;
    for (int i = 0; i < n; ++i) {
        if (experts[i].tmac_gate && experts[i].tmac_up) {
            any_lut_gu = true;
            lut_g_grp = experts[i].tmac_gu_fmt.group_size;
            lut_u_grp = experts[i].tmac_u_fmt.group_size;
        } else {
            any_raw_gu = true;
        }
        if (experts[i].tmac_down) {
            any_lut_d = true;
            lut_d_grp = experts[i].tmac_d_fmt.group_size;
        } else {
            any_raw_d = true;
        }
    }
#if defined(STRATA_DS41_WINDOW_PAGES) && defined(STRATA_POLY_HAVE_CPU_IQ8)
    // Prefill has no verification scope. Decide before the split so that
    // CPU arithmetic does not depend on the current cache contents.
    const bool verify_q8k = can_group && (ordered_verify || scope->hybrid) &&
        n_embd == Dsv41Hybrid::width && n_ff == Dsv41Hybrid::hidden && rows > 0 && rows <= 6;
    bool prompt_q8k = false;
    if ((verify_q8k || (wide_prompt && ds41_avx2())) && !any_lut_gu && !any_lut_d &&
        gu_type == u_type && !own_act && !gelu && situ_beta <= 0.f && !per_job && !late) {
        const bool gate_ok = ds41_select(tg);
        const bool down_ok = ds41_select(td);
        if (vector_scales && (gu_type == (int) Q::Type::Q2_K || d_type == (int) Q::Type::Q2_K)) {
            // A non-null rows kernel confirms ds41_select matched the
            // registered AVX2 dot and the user kept ordered rows enabled.
            DotFn one = detail::ds41_q2_one_avx2;
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
            if (Q::isa_ok(Q::Isa::AvxVnni)) one = detail::ds41_q2_one_vnni;
#endif
            for (Rows* t : {&tg, &td})
                if (t->ds41_ordered_dot && t->dots && t->weight_type == (int) Q::Type::Q2_K)
                    t->dot = one;
        }
        if (tg.ds41_ordered_dot) tu = tg;
        // Only the legacy IQ2 prompt kernels depend on the IQ8 cutovers.
        // CUDA prompt XS always uses the grouped reduction for multiple uses.
        const auto prompt_order = [](int type) {
            if (type != (int) Q::Type::IQ2_XXS && type != (int) Q::Type::IQ2_XS) return true;
            if (type == (int) Q::Type::IQ2_XS && Dsv41Groups::enabled("STRATA_POLY_CPU_IQ2XS_EXACT"))
                return false;
            return cpu_iq8_enabled() && cpu_iq8_min_m(type, true) == (type == (int) Q::Type::IQ2_XS ? 2 : 5);
        };
        prompt_q8k = wide_prompt && gate_ok && down_ok && prompt_order(gu_type) && prompt_order(d_type);
    }
#endif
    const Q::TmacIsa tmac_isa = (any_lut_gu || any_lut_d) ? Q::tmac_best_isa() : Q::TmacIsa::Scalar;
    const bool own_lut_u = any_lut_gu && (lut_u_grp != lut_g_grp);
    const size_t x_lut_b = any_lut_gu ? Q::tmac_lut_bytes(n_embd) : 0;
    const size_t x_blk_g = any_lut_gu ? Q::tmac_lut_blocks(n_embd, lut_g_grp) : 0;
    const size_t x_blk_u = own_lut_u ? Q::tmac_lut_blocks(n_embd, lut_u_grp) : 0;
    const size_t h_lut_b = any_lut_d ? Q::tmac_lut_bytes(n_ff) : 0;
    const size_t h_blk_d = any_lut_d ? Q::tmac_lut_blocks(n_ff, lut_d_grp) : 0;

    // The workers get these through the pointers below: a thread_local named in their code would be their own.
    static thread_local std::vector<uint8_t> act, act_u, hq;
    static thread_local std::vector<uint8_t> x_lut, x_lut_u, h_lut;
    static thread_local std::vector<float> x_lsc, x_lxs, x_lsc_u, x_lxs_u, h_lsc, h_lxs;
    static thread_local std::vector<float> h;
    static thread_local std::vector<int> by, run;
    if (any_raw_gu) {
        act.resize((size_t) rows * a_bytes);
        if (own_act) act_u.resize((size_t) rows * au_bytes);
    }
    if (any_raw_d) hq.resize((size_t) n * h_bytes);
    if (any_lut_gu) {
        x_lut.resize((size_t) rows * x_lut_b);
        x_lsc.resize((size_t) rows * x_blk_g);
        x_lxs.resize((size_t) rows * x_blk_g);
        if (own_lut_u) {
            x_lut_u.resize((size_t) rows * x_lut_b);
            x_lsc_u.resize((size_t) rows * x_blk_u);
            x_lxs_u.resize((size_t) rows * x_blk_u);
        }
    }
    if (any_lut_d) {
        h_lut.resize((size_t) n * h_lut_b);
        h_lsc.resize((size_t) n * h_blk_d);
        h_lxs.resize((size_t) n * h_blk_d);
    }
    h.resize((size_t) n * n_ff);
    // Quantizing the activations (or building T-MAC LUTs) takes ~1 us a row.  A few rows are done here: sharing
    // them out cost a round of the workers, more than the rows.  Many rows on one thread kept the others waiting.
    uint8_t* actp = any_raw_gu ? act.data() : nullptr;
    uint8_t* actup = any_raw_gu ? (own_act ? act_u.data() : actp) : nullptr;
    uint8_t* xlutp = any_lut_gu ? x_lut.data() : nullptr;
    float* xlscp = any_lut_gu ? x_lsc.data() : nullptr;
    float* xlxsp = any_lut_gu ? x_lxs.data() : nullptr;
    uint8_t* xlutup = any_lut_gu ? (own_lut_u ? x_lut_u.data() : xlutp) : nullptr;
    float* xlscup = any_lut_gu ? (own_lut_u ? x_lsc_u.data() : xlscp) : nullptr;
    float* xlxsup = any_lut_gu ? (own_lut_u ? x_lxs_u.data() : xlxsp) : nullptr;
    const ActFn act_from = tg.act, au_from = tu.act;
    const auto rd_pack = breakdown ? Timer::now() : Timer::time_point{};
    const auto quantize = [&](int t) {
        const float* xt = x + (size_t) t * n_embd;
        if (any_raw_gu) {
            act_from(xt, actp + (size_t) t * a_bytes, n_embd);
            if (own_act) au_from(xt, actup + (size_t) t * au_bytes, n_embd);
        }
        if (any_lut_gu) {
            Q::tmac_build_lut(xt, n_embd, lut_g_grp, xlutp + (size_t) t * x_lut_b, xlscp + (size_t) t * x_blk_g,
                              xlxsp + (size_t) t * x_blk_g, tmac_isa);
            if (own_lut_u) {
                Q::tmac_build_lut(xt, n_embd, lut_u_grp, xlutup + (size_t) t * x_lut_b,
                                  xlscup + (size_t) t * x_blk_u, xlxsup + (size_t) t * x_blk_u, tmac_isa);
            }
        }
    };
    if (rows <= kRowsOnCaller)
        for (int t = 0; t < rows; ++t) quantize(t);
    else
        workers.run(rows, quantize);
    const size_t au_step = own_act ? au_bytes : a_bytes;

    // The uses of one expert next to each other (by), and where each expert's run of them starts (run).
    by.resize((size_t) n);
    std::iota(by.begin(), by.end(), 0);
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return experts[a].gate < experts[b].gate; });
    run.clear();
    for (int i = 0; i < n; ++i)
        // Tile boundaries are numerical boundaries: grouped kernels for two
        // or more uses can round differently. Share the page, not the dot.
        if (i==0 || variant==5 || variant==8 ||
            experts[by[(size_t)i]].gate!=experts[by[(size_t)i-1]].gate ||
            (tiles_of_six && experts[by[(size_t)i]].row/6!=experts[by[(size_t)i-1]].row/6))
            run.push_back(i);
    const int n_run = (int) run.size();
    // Exclude the MXFP4 draft from the main model's working-set accounting.
    auto* const memory41 = (gu_type != 39 && n_embd == 5120 && n_ff == 2304) ? Dsv41Memory::active : nullptr;
    const auto faults41 = memory41 ? memory41->visit(experts, by.data(), run.data(), n_run,
        (gu_row + u_row) * n_ff + d_row * n_embd, scope != nullptr) : 0u;
    if (scope) {
        ++scope->calls;
        scope->routes += n;
        scope->groups += n_run;
        scope->iq1_layers += 2 * int(iq1_gu) + int(iq1_down);
        if (trace) {
            for (int type : {gu_type, u_type, d_type}) {
                scope->xxs_matrices += type == (int) Q::Type::IQ2_XXS;
                scope->xs_matrices += type == (int) Q::Type::IQ2_XS;
            }
        }
    }
    run.push_back(n);
    // the runs in the order their products are taken: the late experts' last, so their reads go on meanwhile
    static thread_local std::vector<int> order;
    order.resize((size_t) n_run);
    std::iota(order.begin(), order.end(), 0);
    if (late)
        std::stable_partition(order.begin(), order.end(), [&](int u) { return !late[by[(size_t) run[(size_t) u]]]; });

    float* hp = h.data();
    const int* byp = by.data();
    const int* runp = run.data();
    const int* orderp = order.data();
#ifdef STRATA_DS41_WINDOW_PAGES
    Ds41ExpertPages pages;
    const auto counted_faults = memory41 ? memory41->stats.cpu_faults : 0;
    if (!any_lut_gu && !any_lut_d && (prompt_trace ||
        (trace && scope->hybrid && memory41 && memory41->trace && memory41->phase == 1 &&
         !late && !per_job && n <= Dsv41Hybrid::max_routes && rows <= 6))) {
        pages.mode = prompt_trace ? prompt_mode : Ds41ExpertPages::requested();
        if (pages.mode != Ds41ExpertPages::disabled)
            pages.setup(workers, experts, byp, runp, n_run, gu_row * n_ff, u_row * n_ff,
                        d_row * n_embd, order.data());
    }
#endif
    // Rows a task: about four tasks a thread, so the last round leaves few threads idle.  When T-MAC tiles are
    // present, align task boundaries to 32-row tiles (kTmacTileM).
    const int threads = std::max(workers.threads(), 1);
    int per;
    if (any_lut_gu) {
        per = Q::kTmacTileM;
    } else {
        per = (n_run * n_ff) / (4 * threads);
        per = std::clamp(per - per % kRowsStep, kRowsStep, kRowsPerTask);
    }
    if (variant==1 && !any_lut_gu) per=std::min(per,16);
    const int gu_tasks = (n_ff + per - 1) / per;
    // The task that finishes an expert's run quantizes its uses' rows (or builds down LUTs) for the down products:
    // a round of the workers less than doing it after all of them.
    uint8_t* hqp = any_raw_d ? hq.data() : nullptr;
    uint8_t* hlutp = any_lut_d ? h_lut.data() : nullptr;
    float* hlscp = any_lut_d ? h_lsc.data() : nullptr;
    float* hlxsp = any_lut_d ? h_lxs.data() : nullptr;
    const ActFn hq_from = td.act;
    static thread_local std::vector<std::atomic<int>> left_of;
    if (left_of.size() < (size_t) n_run) left_of = std::vector<std::atomic<int>>((size_t) n_run);
    for (int u = 0; u < n_run; ++u) left_of[(size_t) u].store(gu_tasks, std::memory_order_relaxed);
    std::atomic<int>* leftp = left_of.data();
    // A CUDA lane is installed only by the DSpark target. Keep the CPU's
    // normal grouped dots and the route order. The pinned copies read the same
    // immutable GGUF mapping, so join before any eviction or exception unwind.
    struct Pending {
        Dsv41Hybrid* lane = nullptr;
        ~Pending() { if (lane) lane->drain(); }
    } pending;
    const Dsv41Hybrid::Split* work = nullptr;
    auto host_started = Timer::time_point{};
#ifdef STRATA_DS41_WINDOW_PAGES
    static const bool rd09_cpu=Dsv41Groups::enabled("STRATA_POLY_DS41_RD09_CPU");
    if (!rd09_cpu)
#endif
    if (scope && scope->hybrid && !late && !any_lut_gu && !any_lut_d && !gelu && !per_job &&
        !scope->tiles && situ_beta <= 0.f && n_embd == Dsv41Hybrid::width && n_ff == Dsv41Hybrid::hidden &&
        gu_type == u_type && rows > 0 && rows <= 6 && n > 1 && n <= Dsv41Hybrid::max_routes) {
        uint8_t* down_q8k = nullptr;
        const uint8_t* input_q8k = nullptr;
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        if (can_group && td.act_type == (int) Q::Type::Q8_K && h_bytes == Dsv41Hybrid::q8k_bytes &&
            (td.ds41_ordered_dot || td.iq2_window || (iq1_down && scope->fast))) down_q8k = hqp;
        if (scope->allow_gu && down_q8k && !own_act && tg.act_type == (int) Q::Type::Q8_K &&
            a_bytes == Dsv41Hybrid::input_bytes && (tg.ds41_ordered_dot || tg.iq2_window || (iq1_gu && scope->fast)))
            input_q8k = actp;
#endif
        work = scope->hybrid->submit({experts, byp, runp, x, n_run, rows, gu_type, d_type,
                                     gu_row * n_ff, d_row * n_embd, limit, down_q8k, input_q8k, hq_from},
                                     scope->hybrid_stats);
        if (work) {
            pending.lane = scope->hybrid;
            host_started = Timer::now();
        }
    }
#if defined(STRATA_DS41_WINDOW_PAGES) && defined(STRATA_POLY_HAVE_CPU_IQ8)
    if (prompt_q8k && memory41 && memory41->prompt_lane && !rd09_cpu &&
        a_bytes == Dsv41Hybrid::input_bytes && h_bytes == Dsv41Hybrid::q8k_bytes) {
        static_assert(kUses == Dsv41Hybrid::prompt_tile);
        work = memory41->prompt_lane->submit_prompt({experts,byp,runp,x,n_run,rows,gu_type,d_type,
            gu_row*n_ff,d_row*n_embd,limit,hqp,actp,hq_from});
        if (work) {
            pending.lane = memory41->prompt_lane;
            host_started = Timer::now();
        }
    }
#endif
    if (memory41 && memory41->forecast) {
        for (int u = 0; u < n_run; ++u) {
            auto it = memory41->state.find(experts[byp[runp[u]]].gate);
            if (it != memory41->state.end())
                it->second.device = work && work->on_gpu[u] && work->gpu_gate[u];
        }
    }
    const int first = meanwhile ? 1 : 0;   // task 0, so it is taken at once
    // Give the DMA worker each packed matrix as soon as its last tile arrives.
    // These are leading tasks of the gate/up batch, with no extra pool barrier.
    const int copies = work ? work->copy_tasks : 0;
#ifdef STRATA_DS41_WINDOW_PAGES
    // --fast-verify disables the ordinary overlapped page queue. After the
    // GPU split, touch only cold mapped CPU inputs for this verification.
    static const bool cold_touch = Dsv41Groups::enabled("STRATA_POLY_DS41_COLD_TOUCH");
    if (cold_touch && scope && memory41 && memory41->phase == 1 && !late && !per_job &&
        !any_lut_gu && !any_lut_d && pages.mode == Ds41ExpertPages::disabled &&
        n <= Dsv41Hybrid::max_routes && rows <= 6 && !copies) {
        // A midpoint miss is a hint, not proof. A false hit just leaves
        // the regular CPU products to fault the missing pages as usual.
        int count = 0;
        size_t longest = 0;
        auto queue = [&](const uint8_t* p, size_t len) {
            if (!len || Dsv41Memory::in_working_set(p + len / 2, 1)) return;
            auto& r = pages.ranges[count++];
            r.data = p;
            r.bytes = len;
            longest = std::max(longest, len);
        };
        for (int u = 0; u < n_run; ++u) {
            const bool gpu = work && work->on_gpu[u];
            const auto& e = experts[byp[runp[u]]];
            if (!gpu || (work->down_only && !work->gpu_gate[u])) {
                queue(e.gate, gu_row * n_ff);
                queue(e.up, u_row * n_ff);
            }
            if (!gpu) queue(e.down, d_row * n_embd);
        }
        if (count) {
            static thread_local bool reported = false;
            if (trace && !reported) {
                std::fprintf(stderr, "DS41_COLD_TOUCH first_matrices=%d threads=%d\n", count, threads);
                reported = true;
            }
            // Stripe across matrices. Align internal cuts to pages, including
            // when a GGUF matrix starts partway through its first page.
            pages.page = ds41_page_bytes();
            const size_t chunk = std::max<size_t>(128 * 1024, pages.page);
            const int stripes = int((longest + pages.page - 2) / chunk + 1);
            workers.run(count * stripes, [&](int t) {
                const auto& r = pages.ranges[t % count];
                const size_t pos = size_t(t / count) * chunk;
                const size_t offset = reinterpret_cast<uintptr_t>(r.data) % pages.page;
                const size_t begin = pos ? pos - offset : 0;
                const size_t end = std::min(r.bytes, pos + chunk - offset);
                if (begin < end) pages.read(r.data + begin, end - begin);
            });
        }
    }
    const int reads = pages.schedule(work, threads);
#else
    constexpr int reads = 0;
#endif
    static const bool multirow_down = [] {
        const char* v = std::getenv("STRATA_EXPERIMENT_DOWN_MULTIROW");
        return !(v && v[0] == '0');
    }();
    // The tiled down path also calls ds41_rows directly.
    if (td.ds41_ordered_dot && !multirow_down) td.dots = nullptr;
    int gate_jobs = n_run * gu_tasks, down_jobs = 0;
#if defined(STRATA_DS41_WINDOW_PAGES) && defined(STRATA_POLY_HAVE_CPU_IQ8)
    if (trace && (tg.ds41_ordered_dot || td.ds41_ordered_dot)) {
        // Report dispatch once per weight format, outside the worker loops.
        const auto report = [](const Rows& t, bool down) {
            static thread_local unsigned seen[2]{};
            if (!t.ds41_ordered_dot) return;
            const unsigned bit = 1u << t.weight_type;
            if (seen[down] & bit) return;
            seen[down] |= bit;
            std::fprintf(stderr, "DS41_ORDERED_CPU type=%d matrix=%s avx2=1 multirow=%d\n",
                         t.weight_type, down ? "down" : "gate_up", int(t.dots != nullptr));
        };
        report(tg, false);
        report(td, true);
    }
    // Resident verification only. No staging, CPU-gate dependency on CUDA,
    // late jobs, page readers or diagnostics that require separate phases.
    static const bool lean_enabled = Dsv41Groups::enabled("STRATA_POLY_DS41_LEAN");
    bool lean = lean_enabled && work && !work->down_only && !copies && !reads &&
        ordered_verify && memory41 && memory41->phase == 1 &&
        pages.mode == Ds41ExpertPages::disabled && multirow_down &&
        (td.ds41_ordered_dot || td.iq2_window || (iq1_down && td.dots == kernel->iq1m_rows && !td.x4));
    int host[Dsv41Hybrid::max_routes], hosts = 0;
    for (int u = 0; lean && u < n_run; ++u) {
        if (work->on_gpu[u]) {
            lean = work->gpu_gate[u];
        } else if (runp[u+1] - runp[u] <= 6) {
            host[hosts++] = u;
        } else lean = false;
    }
    // Only the calling thread selects storage. Workers use this pointer
    // until run() returns, never their own thread-local copies.
    struct JoinState {
        struct alignas(64) Counter { std::atomic<int> left; };
        Counter gates[Dsv41Hybrid::max_routes];
        alignas(64) std::atomic<int> ready[Dsv41Hybrid::max_routes];
    };
    JoinState* join_state = nullptr;
    static const bool join_enabled = Dsv41Groups::enabled("STRATA_POLY_DS41_JOIN");
    if (join_enabled && lean && hosts > 1) {
        static thread_local JoinState state;
        join_state = &state;
        // Put long gate/up runs first. This changes neither byp nor the
        // order of uses in any dot, and leaves a short tail for the pool.
        std::sort(host, host + hosts, [&](int a, int b) {
            const int ma = runp[a + 1] - runp[a], mb = runp[b + 1] - runp[b];
            return ma != mb ? ma > mb : a < b;
        });
        for (int i = 0; i < hosts; ++i) {
            state.gates[host[i]].left.store(gu_tasks, std::memory_order_relaxed);
            state.ready[i].store(-1, std::memory_order_relaxed);
        }
        static thread_local bool reported = false;
        if (trace && !reported) {
            std::fprintf(stderr, "DS41_JOIN ready=1 cpu_groups=%d threads=%d\n", hosts, threads);
            reported = true;
        }
    }
    // Halve down ticket traffic only with at least four waves left.
    static_assert(Dsv41Hybrid::width % 64 == 0);
    const int strip = join_state && hosts * (Dsv41Hybrid::width / 64) >= 4 * threads ? 64 : 32;
    const int strips = Dsv41Hybrid::width / strip;
    if (lean) {
        // One posting for the two projections. If every triple is resident
        // only the optional concurrent callback remains before join.
        gate_jobs = hosts * gu_tasks;
        down_jobs = hosts * strips;
        orderp = host;
        static thread_local bool reported = false;
        if (trace && !reported) {
            std::fprintf(stderr, "DS41_LEAN fused=1 cpu_groups=%d groups=%d\n", hosts, n_run);
            reported = true;
        }
    }
#else
    constexpr bool lean = false;
#endif
    workers.run(first + copies + reads + gate_jobs + down_jobs, [&](int t) {
        if (t < first) return (*meanwhile)();
        t -= first;
        if (t < copies) return pending.lane->copy_gate_tile(t);
        t -= copies;
#ifdef STRATA_DS41_WINDOW_PAGES
        if (t < reads) return pages.serve(t);
        t -= reads;
#endif
#if defined(STRATA_DS41_WINDOW_PAGES) && defined(STRATA_POLY_HAVE_CPU_IQ8)
        if (lean && t >= gate_jobs) {
            // Workers::drain claims tickets in increasing order. All producers
            // have already been claimed, including on the serial fallback.
            // Each slot owns all strips of exactly one group. Take the next
            // completed group instead of blocking the pool on a slow producer.
            const int task = t - gate_jobs, slot = task / strips;
            int u;
            if (join_state) {
                while ((u = join_state->ready[slot].load(std::memory_order_acquire)) < 0)
                    strata_cpu_pause();
            } else {
                u = host[slot];
            }
            const int r0 = (task % strips) * strip;
            const int i0 = runp[u], m = runp[u + 1] - i0;
            const auto* weight = experts[byp[i0]].down + size_t(r0) * d_row;
            const void* a[6];
            float* dst[6];
            for (int k = 0; k < m; ++k) {
                const int j = byp[i0 + k];
                a[k] = hqp + size_t(j) * h_bytes;
                dst[k] = work->output + size_t(j) * n_embd + r0;
            }
            if (!join_state)
                while (leftp[u].load(std::memory_order_acquire) != -1) strata_cpu_pause();
            // Same IQ1_M single-use dot and IQ2 ordered window as below.
            // Disjoint route strips go straight to the existing merge buffer.
            if (m == 1 && !td.iq2_window) {
                for (int q = 0; q < strip; ++q)
                    td.dot(n_ff, dst[0] + q, weight + size_t(q) * d_row, a[0]);
            } else {
                for (int q = 0; q < strip; ++q) {
                    float vals[6];
                    td.ds41_rows(n_ff, m, vals, weight + size_t(q) * d_row, a);
                    for (int k = 0; k < m; ++k) dst[k][q] = vals[k];
                }
            }
            return;
        }
#endif
        const int u = orderp[t / gu_tasks], i0 = runp[u], i1 = runp[u + 1];
        if (work && work->on_gpu[u] && (!work->down_only || work->gpu_gate[u])) return;
        if (late && late[byp[i0]]) (*wait)(byp[i0]);
        const CpuExpert& e = experts[byp[i0]];
        const int r0 = (t % gu_tasks) * per, r1 = std::min(n_ff, r0 + per);
        if (e.tmac_gate && e.tmac_up) {
            const size_t g_tile_b = Q::tmac_tile_bytes(n_embd, e.tmac_gu_fmt);
            const size_t u_tile_b = Q::tmac_tile_bytes(n_embd, e.tmac_u_fmt);
            const size_t u_blk_step = own_lut_u ? x_blk_u : x_blk_g;
            for (int r = r0; r < r1; r += Q::kTmacTileM) {
                const int nr = std::min(Q::kTmacTileM, r1 - r);
                const size_t tile_idx = (size_t) (r / Q::kTmacTileM);
                const uint8_t* g_tile = e.tmac_gate + tile_idx * g_tile_b;
                const uint8_t* u_tile = e.tmac_up + tile_idx * u_tile_b;
                for (int i = i0; i < i1;) {
                    const int m = std::min(kUses, i1 - i);
                    const uint8_t *gluts[kUses], *uluts[kUses];
                    const float *gscs[kUses], *gxss[kUses], *uscs[kUses], *uxss[kUses];
                    alignas(32) float gbuf[kUses][Q::kTmacTileM], ubuf[kUses][Q::kTmacTileM];
                    float *gout[kUses], *uout[kUses];
                    for (int k = 0; k < m; ++k) {
                        const size_t row_id = (size_t) experts[byp[i + k]].row;
                        gluts[k] = xlutp + row_id * x_lut_b;
                        gscs[k] = xlscp + row_id * x_blk_g;
                        gxss[k] = xlxsp + row_id * x_blk_g;
                        uluts[k] = xlutup + row_id * x_lut_b;
                        uscs[k] = xlscup + row_id * u_blk_step;
                        uxss[k] = xlxsup + row_id * u_blk_step;
                        gout[k] = gbuf[k];
                        uout[k] = ubuf[k];
                    }
                    Q::tmac_gemv_tile(g_tile, n_embd, e.tmac_gu_fmt, gluts, gscs, gxss, m, gout, tmac_isa);
                    Q::tmac_gemv_tile(u_tile, n_embd, e.tmac_u_fmt, uluts, uscs, uxss, m, uout, tmac_isa);
                    for (int k = 0; k < m; ++k, ++i) {
                        const int j = byp[i];
                        float* dst = hp + (size_t) j * n_ff + r;
                        for (int q = 0; q < nr; ++q) {
                            float g = gbuf[k][q] * e.gate_scale, uv = ubuf[k][q] * e.up_scale;
                            if (situ_beta > 0.f) {
                                if (situ_lb > 0.f) uv = situ_lb * std::tanh(uv / situ_lb);
                                dst[q] = situ_beta * std::tanh(g / situ_beta) / (1.f + std::exp(-g)) * uv;
                                continue;
                            }
                            if (gelu) {
                                dst[q] = 0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * uv;
                                continue;
                            }
                            g = std::min(g, limit);
                            uv = std::clamp(uv, -limit, limit);
                            dst[q] = g / (1.f + std::exp(-g)) * uv;
                        }
                    }
                }
            }
        } else {
            // Stream each task's contiguous gate rows first and then its contiguous up rows (instead of ping-ponging
            // between gate and up ~1 MB apart every 4 rows), keeping each matrix on a sequential prefetcher stream and
            // hoisting the activation mode branch outside the inner row loop.
            const int span = r1 - r0;
            for (int i = i0; i < i1;) {
                const int m = std::min(kUses, i1 - i);
                float gs_tile[kRowsPerTask][kUses], us_tile[kRowsPerTask][kUses];
                const void *as[kUses], *aus[kUses];
                for (int k = 0; k < m; ++k) {
                    as[k] = actp + (size_t) experts[byp[i + k]].row * a_bytes;
                    aus[k] = actup + (size_t) experts[byp[i + k]].row * au_step;
                }
                for (int q = 0; q < span;) {
                    const int nr = q + 4 <= span ? 4 : 1;
                    products(tg, n_embd, nr, m, gs_tile + q, e.gate + (size_t) (r0 + q) * gu_row, gu_row, as);
                    q += nr;
                }
                for (int q = 0; q < span;) {
                    const int nr = q + 4 <= span ? 4 : 1;
                    products(tu, n_embd, nr, m, us_tile + q, e.up + (size_t) (r0 + q) * u_row, u_row, aus);
                    q += nr;
                }
                for (int k = 0; k < m; ++k, ++i) {
                    const int j = byp[i];
                    float* dst = hp + (size_t) j * n_ff + r0;
                    if (situ_beta > 0.f) {
                        if (situ_lb > 0.f) {
                            for (int q = 0; q < span; ++q) {
                                const float g = gs_tile[q][k] * e.gate_scale;
                                const float uv = situ_lb * std::tanh((us_tile[q][k] * e.up_scale) / situ_lb);
                                dst[q] = situ_beta * std::tanh(g / situ_beta) / (1.f + std::exp(-g)) * uv;
                            }
                        } else {
                            for (int q = 0; q < span; ++q) {
                                const float g = gs_tile[q][k] * e.gate_scale;
                                const float uv = us_tile[q][k] * e.up_scale;
                                dst[q] = situ_beta * std::tanh(g / situ_beta) / (1.f + std::exp(-g)) * uv;
                            }
                        }
                    } else if (gelu) {
                        for (int q = 0; q < span; ++q) {
                            const float g = gs_tile[q][k] * e.gate_scale;
                            const float uv = us_tile[q][k] * e.up_scale;
                            dst[q] = 0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * uv;
                        }
                    } else {
                        for (int q = 0; q < span; ++q) {
                            const float g = std::min(gs_tile[q][k] * e.gate_scale, limit);
                            const float uv = std::clamp(us_tile[q][k] * e.up_scale, -limit, limit);
                            dst[q] = g / (1.f + std::exp(-g)) * uv;
                        }
                    }
                }
            }
        }
        // the last of the run's tasks sees every other one's rows (release by each, acquire by the last)
#if defined(STRATA_DS41_WINDOW_PAGES) && defined(STRATA_POLY_HAVE_CPU_IQ8)
        auto& remaining = join_state ? join_state->gates[u].left : leftp[u];
#else
        auto& remaining = leftp[u];
#endif
        if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            for (int i = i0; i < i1; ++i) {
                const int j = byp[i];
                if (e.tmac_down) {
                    Q::tmac_build_lut(hp + (size_t) j * n_ff, n_ff, e.tmac_d_fmt.group_size,
                                      hlutp + (size_t) j * h_lut_b, hlscp + (size_t) j * h_blk_d,
                                      hlxsp + (size_t) j * h_blk_d, tmac_isa);
                } else {
                    hq_from(hp + (size_t) j * n_ff, hqp + (size_t) j * h_bytes, n_ff);
                }
            }
#if defined(STRATA_DS41_WINDOW_PAGES) && defined(STRATA_POLY_HAVE_CPU_IQ8)
            if (join_state) {
                // One publisher per host group. Claim and publish together
                // so a descheduled producer cannot leave a hole in the queue.
                for (int slot = 0; slot < hosts; ++slot) {
                    int empty = -1;
                    if (join_state->ready[slot].compare_exchange_strong(
                            empty, u, std::memory_order_release, std::memory_order_relaxed))
                        break;
                }
            } else
#endif
            if (lean) leftp[u].store(-1, std::memory_order_release);
        }
    });

    if (work && work->down_only)
        pending.lane->gates_ready(std::chrono::duration<double, std::milli>(Timer::now() - host_started).count());
    const auto split = (trace || breakdown || prompt_trace) ? Timer::now() : Timer::time_point{};
    const int d_per = any_lut_d ? Q::kTmacTileM : (variant==2 ? 8 : kRowsPerDownTask);
    const int d_tasks = (n_embd + d_per - 1) / d_per;
    bool tile_down = false;
#ifdef STRATA_POLY_HAVE_CPU_IQ8
    tile_down = scope && scope->tiles && n_embd == 5120 && n_ff == 2304 && rows > 0 && rows <= 6 &&
                n > 0 && n <= 6 * rows && !any_lut_d &&
                (td.ds41_ordered_dot || td.iq2_window || td.dots == kernel->iq1m_rows);
    for (int u = 0; tile_down && u < n_run; ++u)
        tile_down = runp[u + 1] - runp[u] <= 6;
#endif
    if (tile_down) {
        // Stream 128 consecutive weight rows of one expert per task. The gate/up
        // barrier above made all hidden rows available. Each (route, row)
        // has exactly one writer. No worker waits for a different expert.
        constexpr int tile = 128;
        const int strips = n_embd / tile;
        static thread_local std::vector<float> partial;
        if (!per_job) partial.resize((size_t) n * n_embd);
        float* const result = per_job ? out : partial.data();
        ++scope->tile_layers;
        scope->tile_jobs += n_run * strips;
        workers.run(n_run * strips, [&](int t) {
            const int u = t / strips, r0 = (t % strips) * tile;
            const int i0 = runp[u], m = runp[u + 1] - i0;
            const uint8_t* weight = experts[byp[i0]].down + (size_t) r0 * d_row;
            const void* a[6];
            float* dst[6];
            for (int k = 0; k < m; ++k) {
                const int j = byp[i0 + k];
                a[k] = hqp + (size_t) j * h_bytes;
                dst[k] = result + (size_t) j * n_embd + r0;
            }
            for (int q = 0; q < tile; ++q) {
                float vals[6];
                td.ds41_rows(n_ff, m, vals, weight + (size_t) q * d_row, a);
                for (int k = 0; k < m; ++k) dst[k][q] = vals[k];
            }
        });
        // Reduce contiguous spans in the original route order. Moving the sum
        // into the workers' completion order would change subsequent routing.
        if (!per_job) workers.run(strips, [&](int t) {
            const int r0 = t * tile;
            int j = 0;
            for (int row = 0; row < rows; ++row) {
                float* dst = out + (size_t) row * n_embd + r0;
                std::fill_n(dst, tile, 0.f);
                for (; j < n && experts[j].row == row; ++j) {
                    const float* src = result + (size_t) j * n_embd + r0;
                    for (int q = 0; q < tile; ++q) dst[q] += experts[j].weight * src[q];
                }
            }
        });
    } else if (!lean) workers.run(d_tasks, [&](int t) {
        const int r0 = t * d_per, r1 = std::min(n_embd, r0 + d_per);
        const int span = r1 - r0;
        if (any_lut_d) {
            static thread_local std::vector<float> tile_one;
            tile_one.resize((size_t) Q::kTmacTileM * (size_t) n);
            const size_t tile_idx = (size_t) (r0 / Q::kTmacTileM);
            for (int u = 0; u < n_run; ++u) {
                const int i0 = runp[u], i1 = runp[u + 1];
                const CpuExpert& e = experts[byp[i0]];
                if (e.tmac_down) {
                    const size_t d_tile_b = Q::tmac_tile_bytes(n_ff, e.tmac_d_fmt);
                    const uint8_t* d_tile = e.tmac_down + tile_idx * d_tile_b;
                    for (int i = i0; i < i1;) {
                        const int m = std::min(kUses, i1 - i);
                        const uint8_t* dluts[kUses];
                        const float *dscs[kUses], *dxss[kUses];
                        alignas(32) float dbuf[kUses][Q::kTmacTileM];
                        float* dout[kUses];
                        for (int k = 0; k < m; ++k) {
                            const size_t j = (size_t) byp[i + k];
                            dluts[k] = hlutp + j * h_lut_b;
                            dscs[k] = hlscp + j * h_blk_d;
                            dxss[k] = hlxsp + j * h_blk_d;
                            dout[k] = dbuf[k];
                        }
                        Q::tmac_gemv_tile(d_tile, n_ff, e.tmac_d_fmt, dluts, dscs, dxss, m, dout, tmac_isa);
                        for (int k = 0; k < m; ++k, ++i) {
                            const int j = byp[i];
                            for (int q = 0; q < span; ++q) tile_one[(size_t) q * n + j] = dbuf[k][q];
                        }
                    }
                } else {
                    const int run_len = i1 - i0;
                    for (int r = r0; r < r1;) {
                        const int nr = td.x4 && r + 4 <= r1 ? 4 : 1;
                        const uint8_t* down = e.down + (size_t) r * d_row;
                        if (multirow_down && rows > 1 && td.dots && run_len > 1) {
                            for (int q = 0; q < nr; ++q) {
                                const uint8_t* drow = down + (size_t) q * d_row;
                                float* dst = tile_one.data() + (size_t) (r - r0 + q) * n;
                                for (int i = i0; i < i1;) {
                                    const int m = std::min(kUses, i1 - i);
                                    const void* a[kUses];
                                    float o[kUses];
                                    for (int k = 0; k < m; ++k) a[k] = hqp + (size_t) byp[i + k] * h_bytes;
                                    td.dots(n_ff, m, o, drow, a);
                                    for (int k = 0; k < m; ++k) dst[(size_t) byp[i + k]] = o[k];
                                    i += m;
                                }
                            }
                        } else {
                            for (int i = i0; i < i1; ++i) {
                                const int j = byp[i];
                                const uint8_t* hj = hqp + (size_t) j * h_bytes;
                                if (nr == 4) {
                                    float o[4];
                                    td.x4(n_ff, o, down, d_row, hj);
                                    for (int q = 0; q < 4; ++q) tile_one[(size_t) (r - r0 + q) * n + j] = o[q];
                                } else {
                                    float o1 = 0.f;
                                    td.dot(n_ff, &o1, down, hj);
                                    tile_one[(size_t) (r - r0) * n + j] = o1;
                                }
                            }
                        }
                        r += nr;
                    }
                }
            }
            for (int q = 0; q < span; ++q) {
                const float* s = tile_one.data() + (size_t) q * n;
                int j = 0;
                for (int row = 0; row < rows; ++row) {
                    float acc = 0.f;
                    for (; j < n && experts[j].row == row; ++j) acc += experts[j].weight * s[j];
                    out[(size_t) row * n_embd + r0 + q] = acc;
                }
            }
            return;
        }

        static thread_local std::vector<float> one;   // an output value of every use across this task's rows [r0, r1)
        one.resize((size_t) span * (size_t) n);
        const bool iq8_down = !td.ds41_ordered_dot && td.act_type >= 0 && (n_ff % 256) == 0 &&
                              cpu_iq8_enabled() && cpu_iq8_supported(d_type);
        // Stream all `span` contiguous weight rows of one expert u before moving to expert u + 1, keeping u's
        // quantized hidden vector(s) hot in L1d and avoiding cross-expert DRAM page thrashing when td.x4 is null.
        for (int u = 0; u < n_run; ++u) {
            if (work && work->on_gpu[u]) continue;
            const uint8_t* down_base = experts[byp[runp[u]]].down;
            const int i0 = runp[u], i1 = runp[u + 1];
            if (td.iq2_window && i1 - i0 <= 6) {
                const void* a[6];
                for (int k = i0; k < i1; ++k) a[k - i0] = hqp + (size_t) byp[k] * h_bytes;
                for (int r = r0; r < r1; ++r) {
                    float tile[6];
                    td.dots(n_ff, i1 - i0, tile, down_base + (size_t) r * d_row, a);
                    float* dst = one.data() + (size_t) (r - r0) * n;
                    for (int k = i0; k < i1; ++k) dst[byp[k]] = tile[k - i0];
                }
                continue;
            }
            for (int r = r0; r < r1;) {
                const int nr = td.x4 && r + 4 <= r1 ? 4 : 1;
                const int q0 = r - r0;
                const uint8_t* down = down_base + (size_t) r * d_row;
                if (iq8_down && i1 - i0 >= cpu_iq8_min_m(d_type, td.dots != nullptr)) {
                    for (int i = i0; i < i1;) {
                        const int m = std::min(kUses, i1 - i);
                        const void* a[kUses];
                        for (int k = 0; k < m; ++k) a[k] = hqp + (size_t) byp[i + k] * h_bytes;
                        for (int q = 0; q < nr; ++q) {
                            float o[kUses];
                            cpu_iq8_dot_rows(d_type, n_ff, m, o, down + (size_t) q * d_row, a);
                            for (int k = 0; k < m; ++k) one[(size_t) (q0 + q) * n + (size_t) byp[i + k]] = o[k];
                        }
                        i += m;
                    }
                    r += nr;
                    continue;
                }
                if (multirow_down && rows > 1 && td.dots && i1 - i0 > 1) {
                    for (int i = i0; i < i1;) {
                        const int m = std::min(kUses, i1 - i);
                        const void* a[kUses];
                        for (int k = 0; k < m; ++k) a[k] = hqp + (size_t) byp[i + k] * h_bytes;
                        for (int q = 0; q < nr; ++q) {
                            float o[kUses];
                            td.dots(n_ff, m, o, down + (size_t) q * d_row, a);
                            for (int k = 0; k < m; ++k) one[(size_t) (q0 + q) * n + (size_t) byp[i + k]] = o[k];
                        }
                        i += m;
                    }
                    r += nr;
                    continue;
                }
                for (int i = i0; i < i1; ++i) {
                    const int j = byp[i];
                    const uint8_t* hj = hqp + (size_t) j * h_bytes;
                    if (nr == 4) {
                        float o[4];
                        td.x4(n_ff, o, down, d_row, hj);
                        for (int q = 0; q < 4; ++q) one[(size_t) (q0 + q) * n + j] = o[q];
                    } else {
                        td.dot(n_ff, one.data() + (size_t) q0 * n + j, down, hj);
                    }
                }
                r += nr;
            }
        }
        if (work) {
            for (int u = 0; u < n_run; ++u) {
                if (work->on_gpu[u]) continue;
                for (int i = runp[u]; i < runp[u + 1]; ++i) {
                    const int j = byp[i];
                    float* dst = work->output + (size_t) j * n_embd + r0;
                    for (int q = 0; q < span; ++q) dst[q] = one[(size_t) q * n + j];
                }
            }
            return;
        }
        if (per_job) {
            for (int j = 0; j < n; ++j)
                for (int q = 0; q < span; ++q)
                    out[(size_t) j * n_embd + r0 + q] = one[(size_t) q * n + j];
            return;
        }
        // a token's sum in the order its experts were given: the order it has in a call of its own
        for (int q = 0; q < span; ++q) {
            const float* s = one.data() + (size_t) q * n;
            int j = 0;
            for (int row = 0; row < rows; ++row) {
                float acc = 0.f;
                for (; j < n && experts[j].row == row; ++j) acc += experts[j].weight * s[j];
                out[(size_t) row * n_embd + r0 + q] = acc;
            }
        }
    });
#if defined(STRATA_DS41_WINDOW_PAGES)
    if (trace && memory41 && memory41->phase==1 && scope->hybrid) {
        static const bool turn_trace=Dsv41Groups::enabled("STRATA_POLY_DS41_TURN_TRACE");
        if (turn_trace) {
            const auto time=std::chrono::duration<double,std::micro>(Timer::now()-(work?host_started:start)).count();
            std::fprintf(stderr,"DS41_TURN_US %d %.3f\n",n_run,time);
        }
    }
#endif
    if (work) {
        const auto elapsed = [](Timer::time_point t) {
            return std::chrono::duration<double, std::milli>(Timer::now() - t).count();
        };
        pending.lane->join(elapsed(host_started));
        pending.lane = nullptr;
        const auto merge = Timer::now();
        // One reduction in router order, even when a group serves several tokens.
        constexpr int tile = 256;
        workers.run(n_embd / tile, [&](int t) {
            int j = 0;
            for (int row = 0; row < rows; ++row) {
                float* dst = out + (size_t) row * n_embd + t * tile;
                std::fill_n(dst, tile, 0.f);
                for (; j < n && experts[j].row == row; ++j) {
                    const float* src = work->output + (size_t) j * n_embd + t * tile;
                    for (int q = 0; q < tile; ++q) dst[q] += experts[j].weight * src[q];
                }
            }
        });
        if (scope) scope->hybrid_stats.merge_ms += elapsed(merge);
    }
    if (memory41) memory41->finish(faults41);
#ifdef STRATA_DS41_WINDOW_PAGES
    if (prompt_trace && memory41 && pages.mode != Ds41ExpertPages::disabled) {
        const auto end = Timer::now();
        pages.report(int(memory41->stats.calls - 1),rows,n_run,
                     uint32_t(memory41->stats.cpu_faults - counted_faults),
                     start,split,end,workers.threads(),out);
    }
#endif
    if (trace) {
        const auto end = Timer::now();
        scope->cpu_ms += std::chrono::duration<double, std::milli>(end - start).count();
        scope->gate_up_ms += std::chrono::duration<double, std::milli>(split - start).count();
        scope->down_ms += std::chrono::duration<double, std::milli>(end - split).count();
#ifdef STRATA_DS41_WINDOW_PAGES
        if (pages.mode != Ds41ExpertPages::disabled)
            pages.report(scope->calls - 1, rows, n_run, uint32_t(memory41->stats.cpu_faults - counted_faults),
                         start, split, end);
#endif
        static const bool rd10_light=Dsv41Groups::enabled("STRATA_POLY_DS41_RD10_LIGHT");
        if (!rd10_light && (scope->cpu_probe >= 0 || scope->tiles || &workers != &normal)) {
            // Trace only. Fingerprint every output before the following layer.
            // Keep the diagnostic outside the CPU stage timers in every arm.
            const size_t count = (size_t) (per_job ? n : rows) * n_embd;
            std::uint64_t mark = scope->output_mark;
            for (size_t k = 0; k < count; ++k) {
                std::uint32_t bits;
                std::memcpy(&bits, out + k, sizeof(bits));
                mark = (mark ^ bits) * 1099511628211ull;
            }
            scope->output_mark = mark;
        }
        auto count = [&](int type, double ms) {
            if (type == (int) Q::Type::IQ1_M) scope->iq1_ms += ms;
            if (type == (int) Q::Type::IQ2_XXS) scope->xxs_ms += ms;
            if (type == (int) Q::Type::IQ2_XS) scope->xs_ms += ms;
        };
        if (gu_type == u_type) count(gu_type, std::chrono::duration<double, std::milli>(split - start).count());
        count(d_type, std::chrono::duration<double, std::milli>(end - split).count());
#ifdef STRATA_POLY_HAVE_CPU_IQ8
        // Once per shape, compare sampled real weight rows with the original
        // AVX2 dots at every window width. This is diagnostic work on the caller.
        if ((scope->fast || scope->iq2) && rows == 6 && n >= 6 && !late && !any_lut_gu && !any_lut_d) {
            static thread_local bool checked_g[3]{}, checked_d[3]{};
            auto check = [&](bool* seen, const Rows& impl, const Rows& ref, int cols, int count,
                             const uint8_t* w, size_t stride, const uint8_t* a, size_t step) {
                if (!impl.iq2_window && impl.dots != kernel->iq1m_rows) return;
                bool& checked = seen[impl.iq2_window ? (impl.weight_type == 16 ? 1 : 2) : 0];
                if (checked) return;
                const void* inputs[6];
                for (int j = 0; j < 6; ++j) inputs[j] = a + j * step;
                for (int sample = 0; sample < 16; ++sample) {
                    const uint8_t* row = w + ((size_t) sample * (count - 1) / 15) * stride;
                    float expected[1][kUses], got[1][kUses];
                    for (int m = 1; m <= 6; ++m) {
                        products(ref, cols, 1, m, expected, row, stride, inputs);
                        products(impl, cols, 1, m, got, row, stride, inputs);
#ifdef STRATA_DS41_R2_CUDA
                        if (ordered_verify && impl.iq2_window) {
                            // Keep the mismatch with historical batched math observable.
                            // The ordered mode's independent reference is the original
                            // one-token AVX2 dot on each of the same input rows.
                            if (std::memcmp(expected,got,sizeof(float)*m)!=0 &&
                                !Dsv41Groups::enabled("STRATA_POLY_DS41_RD10_LIGHT"))
                                std::fprintf(stderr,"RD09_LEGACY_DIFF type=%d n=%d rows=%d sample=%d\n",
                                             impl.weight_type,cols,m,sample);
                            for(int j=0;j<m;++j) {
                                float one[1][kUses];
                                products(ref,cols,1,1,one,row,stride,inputs+j);
                                expected[0][j]=one[0][0];
                            }
                        }
#endif
                        if (std::memcmp(expected, got, sizeof(float) * m) != 0)
                            throw std::runtime_error("DS41 dot mismatch type=" + std::to_string(impl.weight_type) +
                                                     " m=" + std::to_string(m) + " n=" + std::to_string(cols));
                        if (impl.iq2_window) scope->iq2_checks += m;
                        else scope->iq1_checks += m;
                    }
                }
                checked = true;
            };
            check(checked_g, tg, base_g, n_embd, n_ff, experts[0].gate, gu_row, actp, a_bytes);
            // The GPU produces its own hidden values. Never probe an unwritten CPU row.
            if (!work) check(checked_d, td, base_d, n_ff, n_embd, experts[0].down, d_row, hqp, h_bytes);
        }
#endif
    }
}

}  // namespace strata::poly
