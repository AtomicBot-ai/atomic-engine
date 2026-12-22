// DS41 Linux memory and CPU dispatch. No model or GPU is required.
#include "cpu_experts.hpp"
#include "dsv41_groups.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

namespace P = strata::poly;
namespace Q = strata::quant;
using Memory = P::Dsv41Memory;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

static void memory(bool trace) {
    setenv("STRATA_POLY_DS41_EXPERT_RAM_TRACE", trace ? "1" : "0", 1);
    setenv("STRATA_POLY_DS41_KEEP_DECODE", "1", 1);
    setenv("STRATA_POLY_DS41_MATCH_DECODE", "1", 1);
    int owner = 0;
    Memory mem(&owner, true);
    CHECK(Memory::active == &mem && mem.select_history && mem.prefer);
    const size_t page = (size_t) sysconf(_SC_PAGESIZE), bytes = 9 * page;
    auto* f = std::tmpfile();
    CHECK(f && ftruncate(fileno(f), 2 * bytes) == 0);
    auto* p = (uint8_t*) mmap(nullptr, 2 * bytes, PROT_READ, MAP_PRIVATE, fileno(f), 0);
    CHECK(p != MAP_FAILED);
    const std::vector<int32_t> one{1, 2, 3, 4, 5, 6, 7, 8, 9}, other{9, 8, 7, 6, 5, 4};
    unsigned checks = 0;
    mem.after_experts = [&] { ++checks; };
    auto use = [&](const uint8_t* key, bool verify) {
        const auto before = checks;
        const P::CpuExpert e{key, key + page * 3, key + page * 6, 1.f};
        const int order[] = {0}, runs[] = {0, 1};
        const auto start = mem.visit(&e, order, runs, 1, bytes, verify);
        CHECK(*static_cast<const volatile uint8_t*>(e.gate + page) == 0);
        mem.finish(start);
        CHECK(checks == before + 1 && mem.stats.peak_after_dispatch >= mem.live_bytes);
    };
    mem.change(0);
    mem.predict(one);
    use(p, false);
    CHECK(mem.priority(p) == 0 && mem.live_bytes == bytes);
    mem.change(1);
    use(p, true);
    CHECK(mem.priority(p) == 2 && mem.live_bytes == bytes);
    mem.change(2);
    mem.record();
    mem.change(0);
    mem.predict(other);
    CHECK(!mem.match && mem.priority(p) == 1);
    mem.change(1);
    use(p + bytes, true);
    CHECK(mem.live_bytes == 2 * bytes);
    mem.change(2);
    mem.record();
    mem.change(0);
    auto similar = one;
    similar.back() = 99;
    mem.predict(similar);
    CHECK(mem.match == 2 && mem.priority(p) == 1 && mem.priority(p + bytes) == 0);
    CHECK(madvise(p + bytes, bytes, MADV_DONTNEED) == 0);
    mem.drop(p + bytes);
    mem.drop(p + bytes);
    CHECK(mem.held(p) && !mem.held(p + bytes) && mem.live_bytes == bytes);
    mem.change(1);
    use(p + bytes, true);
    use(p + bytes, true);
    CHECK(mem.held(p + bytes) && mem.live_bytes == 2 * bytes);
    if (trace) CHECK(mem.stats.returned[0] == 1 && mem.stats.samples == 6 && !mem.stats.bad_samples);
    CHECK(mem.priority(p + bytes) == 2);
    mem.change(2);
    mem.record();
    mem.change(-1);
    munmap(p, 2 * bytes);
    std::fclose(f);
}

static void grouped_iq() {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
    if (!Q::isa_ok(Q::Isa::Avx2)) return;
    setenv("STRATA_POLY_DS41_IQ1M", "1", 1);
    setenv("STRATA_POLY_DS41_IQ2", "1", 1);
    setenv("STRATA_POLY_DS41_EXPERT_TRACE", "1", 1);
    constexpr int dim = 5120, ff = 2304, rows = 6;
    P::Workers workers(2);
    std::mt19937 rng(1214);
    std::vector<float> x(dim * rows), base(x.size()), grouped(x.size());
    for (auto& f : x) f = (float(int(rng() % 256) - 128)) / 128.f;
    P::CpuExpert jobs[rows]{};
    for (const auto q : {Q::Type::IQ1_M, Q::Type::IQ2_XXS, Q::Type::IQ2_XS}) {
        const int type = int(q);
        const size_t step = Q::row_bytes(type, 256);
        std::vector<uint8_t> weights(step * (dim * ff / 256));
        for (auto& b : weights) b = (uint8_t) rng();
        for (size_t b = 0; b < weights.size(); b += step) {
            // Fixed finite block scale. IQ1_M stores one nibble per scale word.
            if (q == Q::Type::IQ1_M) {
                for (int j = 0; j < 4; ++j) {
                    auto& h = weights[b + step - 7 + 2 * j];
                    h = (h & 15) | (((0x2400 >> (4 * j)) & 15) << 4);
                }
            } else {
                weights[b] = 0;
                weights[b + 1] = 0x20;
            }
        }
        const auto* w = weights.data();
        for (int j = 0; j < rows; ++j) jobs[j] = {w, w, w, 1.f, j};
        auto run = [&](float* out) {
            P::cpu_experts(workers, jobs, rows, rows, type, type, type, dim, ff, x.data(), 10.f, false, out);
        };
        run(base.data());
        P::Dsv41Groups scope;
        run(grouped.data());
        CHECK(scope.groups == 1 && scope.calls == 1);
        CHECK(scope.iq1_fast + scope.xxs_fast + scope.xs_fast == 3);
        CHECK(scope.iq1_checks + scope.iq2_checks == 672); // 2 projections x 16 samples x widths 1..6
        CHECK(std::all_of(grouped.begin(), grouped.end(), [](float v) { return std::isfinite(v); }));
        CHECK(std::any_of(grouped.begin(), grouped.end(), [](float v) { return v != 0; }));
        CHECK(std::memcmp(grouped.data(), base.data(), x.size() * sizeof(float)) == 0);
        std::printf("DS41 CPU type=%d equal=%zu sampled=672\n", type, x.size());
    }
#endif
}

int main() {
    unsetenv("STRATA_POLY_DS41_KEEP_DECODE");
    unsetenv("STRATA_POLY_DS41_MAPPED");
    unsetenv("STRATA_POLY_DS41_EXPERT_RAM_TRACE");
    { Memory off(nullptr, true); CHECK(!Memory::active); }
    CHECK(Memory::linux_budget(32, 60, 20) == 32);
    CHECK(Memory::linux_budget(32, 25, 20) == 5);
    CHECK(Memory::linux_budget(32, 9, 20) == 0);
    CHECK(Memory::linux_budget(32, 0, 20) == 32);
    memory(false);
    memory(true);
    CHECK(!Memory::active);
    std::puts("DS41 mmap, history and budget passed");
    grouped_iq();
}
