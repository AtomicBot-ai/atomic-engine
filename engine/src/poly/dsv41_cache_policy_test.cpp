#include "dsv41_schedule.hpp"
#include "dsv41_memory_plan.hpp"
#include <cassert>

int main() {
    using namespace strata::poly::ds41_budget;
    assert(auto_floor(32*GiB, 21*GiB) == 10*GiB);
    assert(auto_floor(64*GiB, 53*GiB) == 20*GiB);
    assert(auto_floor(48*GiB, 36*GiB) == 15*GiB);
    assert(auto_floor(128*GiB, 14*GiB) == 11*GiB);
    assert(!auto_floor(32*GiB, 12*GiB-1));
    assert(!auto_floor(0, 20*GiB));
    const auto host = plan(14*GiB, auto_floor(48*GiB, 14*GiB));
    assert(host.reserve == 11*GiB && host.experts == GiB);
    constexpr size_t need = strata::poly::Ds41Schedule::full_min;
    const auto threshold = GiB + 12*GiB/32 + (128 + 512 + need*4)*MiB;
    assert(!can_seed(threshold-1, 12*GiB, GiB, need));
    assert(can_seed(threshold, 12*GiB, GiB, need));
    assert(!can_seed(GiB, 24*GiB, GiB, need));
    strata::poly::Ds41Schedule s;
    assert(!s.prefer_cpu_retention(false));
    s.planned = true;
    s.configure(33,33); // down-only, even if a stale seed flag survives
    s.seeded = s.direct = true;
    assert(!s.prefer_cpu_retention(false));
    s.configure(4867,96);
    s.seeded = false;
    assert(!s.prefer_cpu_retention(false)); // preload was skipped
    s.seeded = true;
    assert(s.prefer_cpu_retention(false));
    assert(!s.prefer_cpu_retention(true)); // async load only queued
    s.coverage = .18;
    assert(s.prefer_cpu_retention(true));
    s.direct = false;
    assert(!s.prefer_cpu_retention(false));
    s.direct = true;
    assert(s.prefer_cpu_retention(false));
}
