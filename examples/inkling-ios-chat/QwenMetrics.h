#pragma once

#include "llama-atomic.h"
#include <mach/mach.h>
#include <os/proc.h>

// Called only between synchronous evaluations. The expert profile includes
// nested host intervals and GPU service time, not an additive time breakdown.
class QwenMetrics {
    llama_context * context;
    llama_expert_streaming_data previous{};
    bool enabled;
    bool profile;
public:
    QwenMetrics(llama_context * ctx, bool measure, bool timings) :
        context(ctx), enabled(measure && llama_get_expert_streaming_stats(ctx, &previous)),
        profile(enabled && timings && llama_expert_profile_set(ctx, true)) {}

    QwenMetrics(const QwenMetrics &) = delete;
    QwenMetrics & operator=(const QwenMetrics &) = delete;

    ~QwenMetrics() {
        if (profile) llama_expert_profile_set(context, false);
    }

    void snapshot(const char * phase, int steps) {
        llama_expert_streaming_data now{};
        if (!enabled || !llama_get_expert_streaming_stats(context, &now)) return;
        llama_budget_data ledger{};
        const bool budgeted = llama_memory_budget_get(context, &ledger);
        task_vm_info_data_t vm{};
        mach_msg_type_number_t size = TASK_VM_INFO_COUNT;
        const bool haveVM = task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&vm), &size) == KERN_SUCCESS;
        NSMutableDictionary *fields = [@{
            @"phase": @(phase), @"steps": @(steps), @"context": @(llama_n_ctx(context)),
            @"ubatch": @(llama_n_ubatch(context)), @"available": @(os_proc_available_memory()),
            @"thermal": @(NSProcessInfo.processInfo.thermalState),
            @"logical_bytes": @(now.logical_read_bytes - previous.logical_read_bytes),
            @"hits": @(now.hits - previous.hits), @"misses": @(now.misses - previous.misses),
            @"evictions": @(now.evictions - previous.evictions),
            @"submissions": @(now.submissions - previous.submissions),
            @"combined_moe": @(now.combined_moe - previous.combined_moe),
            @"pipeline_groups": @(now.moe_pipeline_groups - previous.moe_pipeline_groups),
            @"resident_starts": @(now.moe_resident_starts - previous.moe_resident_starts),
            @"ledger_peak": @(now.high_water)
        } mutableCopy];
        if (haveVM) fields[@"footprint"] = @(vm.phys_footprint);
        if (budgeted) {
            fields[@"budget"] = @(ledger.applied);
            fields[@"weights"] = @(ledger.categories[0]);
            fields[@"experts"] = @(ledger.categories[1]);
            fields[@"state"] = @(ledger.categories[2]);
            fields[@"scratch"] = @(ledger.categories[3]);
            fields[@"io"] = @(ledger.categories[5]);
            fields[@"runtime"] = @(ledger.runtime_envelope);
        }
        llama_expert_profile_data p{};
        if (profile && llama_expert_profile_get(context, &p)) {
            fields[@"timings_ns"] = @{
                @"projection": @(p.projection_ns), @"acquire": @(p.acquire_ns),
                @"read": @(p.read_ns), @"queue_wait": @(p.demand_queue_wait_ns),
                @"prefetch_wait": @(p.next_prefetch_wait_ns), @"setup": @(p.graph_setup_ns),
                @"submit": @(p.submit_ns), @"wait": @(p.wait_ns),
                @"gpu": @(p.gpu_command_ns), @"readback": @(p.readback_ns)
            };
            fields[@"gpu_timed_submissions"] = @(p.gpu_timed_submissions);
            fields[@"prefetch_bytes"] = @(p.next_prefetch_bytes);
            fields[@"useful_prefetch_bytes"] = @(p.next_prefetch_used_bytes);
            llama_expert_profile_set(context, true); // Reset for the next phase.
        }
        NSData *json = [NSJSONSerialization dataWithJSONObject:fields options:0 error:nil];
        fprintf(stderr, "Qwen4 stats %.*s\n", (int)json.length, (const char *)json.bytes);
        previous = now;
    }
};
