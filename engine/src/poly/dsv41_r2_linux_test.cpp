// Linux host-side regression checks for the R2 CUDA worker. No weights or
// GPU required. Run in its own process (the scheduler reads flags once).
#include "dsv41_prefill_batch.hpp"
#include "dsv41_schedule.hpp"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

namespace P = strata::poly;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

static void residency() {
    using M = P::Dsv41Memory;
    const auto page = size_t(sysconf(_SC_PAGESIZE));
    const auto size = 1026 * page;
    auto* p = static_cast<uint8_t*>(mmap(nullptr, size, PROT_READ | PROT_WRITE,
                                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    CHECK(p != MAP_FAILED);
    madvise(p, size, MADV_NOHUGEPAGE);  // isolate individual 4 KiB faults
    CHECK(!M::in_working_set(nullptr, 1));
    CHECK(!M::in_working_set(p, 0));
    CHECK(!M::in_working_set(p, SIZE_MAX));
    CHECK(!M::in_working_set(p, size));
    p[0] = 1;
    CHECK(M::in_working_set(p+1, page-1));
    CHECK(!M::in_working_set(p+1, page));
    for (size_t i = page; i < size; i += page) p[i] = 1;
    CHECK(M::in_working_set(p+1, size-2));
    CHECK(!madvise(p+size-page, page, MADV_DONTNEED));
    CHECK(!M::in_working_set(p+1, size-2));
    CHECK(!munmap(p, size));
    CHECK(!M::in_working_set(p, 1));

    // A read-only mapping of an already cached file may not have a PTE.
    auto* f = std::tmpfile();
    CHECK(f && ftruncate(fileno(f), 2*page)==0);
    CHECK(pwrite(fileno(f), "a", 1, 0)==1 && pwrite(fileno(f), "b", 1, page)==1);
    auto* mapped = static_cast<uint8_t*>(mmap(nullptr, 2*page, PROT_READ, MAP_PRIVATE, fileno(f), 0));
    CHECK(mapped != MAP_FAILED && M::in_working_set(mapped+page-1, 2));
    CHECK(!munmap(mapped, 2*page));
    CHECK(!std::fclose(f));
}

static void context() {
    using Batch = P::Ds41PrefillBatch;
    using Index = P::Ds41IndexLayout;
    CHECK(!Batch::long_spark(15) && !Batch::long_spark(1048577));
    for (int c : {16, 63, 64, 384, 512, 513, 8192, 8193, 16384, 16385, 32768, 65536, 1048575, 1048576}) {
        CHECK(Batch::long_spark(c));
        CHECK(Batch::prompt_rows(c) == std::min(64, c));
        const Index layout{c};
        CHECK(layout.maxima_stride() == (c > 16384 ? (c + 7) / 8 : 0));
        CHECK(layout.list_bytes() + layout.key_bytes(128) == (c > 16384 ? 4202496u : 0u));
    }
    // A mixed prefill or verification tile can begin on any alignment.
    for (int n : {6, 64}) {
        for (int t = 0; t < n; ++t) {
            const int end = 16384 - n / 2 + t + 1;
            const int skipped = std::max(0, (end + 7) / 8 - 2048);
            CHECK(Index::visible_keys(end) == end - 8 * skipped);
        }
    }
    CHECK(Index::visible_keys(1048575) == 16383 && Index::visible_keys(1048576) == 16384);
    CHECK(!setenv("STRATA_POLY_DS41_PREFILL_RELEASE", "1", 1));
    CHECK(!Batch::long_spark(384));
    CHECK(!setenv("STRATA_POLY_DS41_PREFILL_RELEASE", "0", 1));
}

static void schedule() {
    for (const char* name : {"SCHEDULE","AUTO_MEMORY","ASYNC_SEED","SEED_IDLE","SEED_DEMAND",
                             "SEED_RESIDENT","PREFILL_WIDE","HYBRID","EXPERT_RAM_TRACE",
                             "KEEP_DECODE","MATCH_DECODE","LONG","GPU_BATCH","DRAFT_CACHE",
                             "PERSIST","DIRECT_VRAM"})
        CHECK(!setenv((std::string("STRATA_POLY_DS41_")+name).c_str(),"1",1));
    setenv("STRATA_POLY_DS41_DSPARK", "test", 1);
    setenv("STRATA_POLY_DS41_MICRO_HEAD", "test", 1);
    setenv("STRATA_POLY_DS41_MICRO_PHASE", "both", 1);
    setenv("STRATA_POLY_DS41_MICRO_CAP", "35", 1);
    setenv("STRATA_POLY_DS41_PREFILL_PAGES", "slices", 1);
    setenv("STRATA_POLY_DS41_PREFILL_RELEASE", "0", 1);
    setenv("STRATA_POLY_DS41_DECODE_FORECAST", "0", 1);
    int owner;
    P::Dsv41Memory m(&owner, true);
    CHECK(m.active == &m && m.direct_vram && !m.forecast);
    context();
    CHECK(P::Ds41PrefillBatch::phase_head(0) && P::Ds41PrefillBatch::phase_head(1));
    P::Ds41Schedule small, large;
    CHECK(small.enabled() && small.background() && small.idle_only());
    small.workspace(1216*small.MiB, 1024*small.MiB);
    small.configure(33, 33);
    CHECK(small.compact && small.down_only && small.draft_limit == 32*small.MiB);
    large.workspace(4096*large.MiB, 1024*large.MiB);
    large.configure(2000, 96);
    CHECK(!large.compact && !large.down_only && large.width(6)==6);
    large.seeded = large.direct = true;
    P::Dsv41HybridStats h{};
    h.groups=5; h.cpu_ms=6; h.wait_ms=2;
    for (int i=0; i<4; ++i) large.observe(6, 2, 6, 1, 6, 20, h);
    CHECK(!large.direct && large.cap < 5 && large.width(6)==3);
    h.joint_routes=18; h.wait_ms=0;
    for (int i=0; i<4; ++i) large.observe(6, 2, 6, 1, 6, 20, h);
    CHECK(large.direct && large.width(6)==6);
}
int main() {
    residency();
    schedule();
    std::puts("DS41 Linux R2 residency and scheduling passed");
}
