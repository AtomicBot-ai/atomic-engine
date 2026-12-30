// Scheduling and eligibility only. The owner performs changes between requests.
#pragma once

#include "memory_policy.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/poly/vram_budget.hpp"
#include <chrono>

namespace strata::poly {

struct MemoryTargets {
    uint64_t host = 0, gpu = 0;
    bool physical_ram = false;
    bool grow = false;
};

// One deficit per physical domain. Never satisfy a commit or process limit by
// dropping GPU pages. File-backed memory may help a physical RAM shortfall only.
inline MemoryTargets memory_targets(const MemorySnapshot& s, bool recovery,
                                    const MemorySnapshot* primary = nullptr) {
    MemoryTargets t;
    if (s.incomplete || !s.unified) return t;
    const auto plan = memory_plan(s);
    if (!plan.device_first) {
        t.host = plan.host.deficit.value_or(0);
        t.physical_ram = t.host && s.ram_reserve && s.ram_available &&
                         vram_saturating_sub(*s.ram_reserve, *s.ram_available) == t.host;
    }
    if ((!plan.shared || plan.device_first) && !plan.wait_for_prompt)
        t.gpu = plan.gpu.deficit.value_or(0);
    if (!recovery || t.host || t.gpu || s.gpu_prompt_loan.value_or(0)) return t;

    // Recovery needs positive evidence of headroom, including the host that
    // stages uploads. Retain the same hysteresis as the admission policies.
    const auto& host = primary ? *primary : s;
    if (host.incomplete || !host.ram_reserve || !host.ram_available || !s.gpu_free || !s.gpu_reserve) return t;
    const auto recover = core::HostRamPressurePolicy(*host.ram_reserve).recover_bytes();
    if (*host.ram_available < recover) return t;
    if (host.commit_reserve && (!host.host_commit_free || *host.host_commit_free <= *host.commit_reserve)) return t;
    if (host.host_limit && (!host.host_charged || *host.host_charged >= *host.host_limit)) return t;
    const auto refill = s.gpu_stage_retired.value_or(0)
        ? vram_saturating_add(*s.gpu_stage_retired, kUploadRestoreSlack)
        : kDefaultArenaHysteresisBytes;
    const auto margin = vram_saturating_add(*s.gpu_reserve, refill);
    if (*s.gpu_free < margin || (s.gpu_budget && (!s.gpu_usage ||
        vram_saturating_sub(*s.gpu_budget, *s.gpu_usage) < margin))) return t;
    t.grow = true;
    return t;
}

// Timers belong to the worker, not a background thread. One idle pass per
// second. A refill waits for five seconds without observed pressure.
class MemoryBalanceClock {
    using Clock = std::chrono::steady_clock;
    Clock::time_point next_{}, recover_{};
    bool reduced_ = false;
public:
    bool due(Clock::time_point now) {
        if (now < next_) return false;
        next_ = now + std::chrono::seconds(1);
        return true;
    }
    bool recovery(Clock::time_point now) const { return reduced_ && now >= recover_; }
    void pressure(Clock::time_point now, bool reduced) {
        recover_ = now + std::chrono::seconds(5);
        reduced_ |= reduced;
    }
    void tried_growth(Clock::time_point now) { recover_ = now + std::chrono::seconds(5); }
};

} // namespace strata::poly
