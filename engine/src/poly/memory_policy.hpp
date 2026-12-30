// Shared by the shadow report and the idle controller. A target is never a measured release.
#pragma once
#include "memory_snapshot.hpp"
#include <algorithm>

namespace strata::poly {

struct MemoryAdvice {
    const char* reason = "unknown";
    const char* action = "observe";
    std::optional<uint64_t> deficit;
    uint64_t target = 0;

    void check(std::optional<uint64_t> available, std::optional<uint64_t> floor, const char* why) {
        if (!available || !floor) return;
        const uint64_t need = *floor - std::min(*floor, *available);
        if (!deficit || need > *deficit) {
            deficit = need;
            reason = need ? why : "within_budget";
            action = need ? "no_candidate" : "hold";
        }
    }

    // Pick one step and re-sample before proposing another. The same page can back several views.
    void suggest(const char* what, std::optional<uint64_t> bytes) {
        if (!target && deficit && bytes && *bytes && *deficit) {
            target = std::min(*deficit, *bytes);
            action = what;
        }
    }
};

struct MemoryPlan {
    MemoryAdvice host, gpu;
    bool shared = false;
    bool device_first = false;
    bool wait_for_prompt = false;
};

inline MemoryPlan memory_plan(const MemorySnapshot& s) {
    MemoryPlan p;
    p.host.check(s.ram_available, s.ram_reserve, "ram_reserve");
    p.host.check(s.host_commit_free, s.commit_reserve, "commit_reserve");
    p.host.check(s.host_limit, s.host_charged, "host_limit");
    p.gpu.check(s.gpu_free, s.gpu_reserve, "gpu_reserve");
    p.gpu.check(s.gpu_budget, s.gpu_usage, "gpu_budget");
    if (s.gpu_allocated) p.gpu.check(s.gpu_total, s.gpu_allocated, "working_set");
    // On unified memory consider the largest shortfall only. A host-only release cannot
    // fix an exceeded GPU working set, so prefer the GPU constraint on a tie.
    p.shared = s.unified.value_or(false);
    const bool gpu_first = p.shared && p.gpu.deficit && *p.gpu.deficit >= p.host.deficit.value_or(0);
    p.device_first = gpu_first;
    if (gpu_first) p.host = p.gpu;
    MemoryAdvice& device = p.shared ? p.host : p.gpu;
    if (!gpu_first) {
        p.host.suggest("release_prefill_scratch", s.host_scratch_reclaimable);
        if (std::strcmp(p.host.reason, "host_limit") != 0)
            p.host.suggest("reduce_muse_tiles", s.cpu_tiles_reclaimable);
        // File-backed or shared checkpoints have no guaranteed RSS savings.
        p.host.suggest("review_parked_chats", s.chat_parked);
    }
    // take_prompt deliberately runs with less free space. Wait for end_read before
    // shrinking a second time, unless an actual device budget has been exceeded.
    const bool over_budget = (s.gpu_usage && s.gpu_budget && *s.gpu_usage > *s.gpu_budget) ||
                             (s.gpu_allocated && s.gpu_total && *s.gpu_allocated > *s.gpu_total);
    if (!over_budget && std::strcmp(device.reason, "gpu_reserve") == 0 &&
        s.gpu_prompt_loan.value_or(0) >= device.deficit.value_or(UINT64_MAX)) {
        device.action = "recheck_after_prefill";
        p.wait_for_prompt = true;
    } else if (!p.shared || gpu_first || std::strcmp(p.host.reason, "ram_reserve") == 0) {
        device.suggest("release_gpu_pool", s.gpu_pool);
        device.suggest("reduce_nano_cache", s.gpu_stage_reclaimable);
        if (s.elastic.value_or(false)) device.suggest("shrink_expert_cache", s.gpu_expert_reclaimable);
    }
    if (!gpu_first) {
        p.host.suggest("reduce_cpu_tiles_next_load", s.cpu_tiles);
        p.host.suggest("review_mirror_next_load", s.host_mirror_duplicate);
    }
    return p;
}

} // namespace strata::poly
