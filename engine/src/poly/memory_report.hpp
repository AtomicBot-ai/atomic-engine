// Worker-side sampling only. No budget creation, GPU synchronization or changes to admission.
#pragma once
#include "memory_balance.hpp"
#include "host_budget.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/platform/memory.hpp"
#include <cstdio>
#include <string>
#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace strata::poly {

inline void sample_process(MemorySnapshot& s, std::optional<uint64_t> floor, const HostBudget* budget) {
    s.ram_reserve = floor;
    s.ram_available = core::available_host_bytes();
    if (auto total = platform::total_physical_memory()) s.ram_total = total;
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) s.host_commit_free = status.ullAvailPageFile;
    PROCESS_MEMORY_COUNTERS_EX pm{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pm), sizeof(pm))) {
        s.process_rss = pm.WorkingSetSize;
        s.process_private = pm.PrivateUsage;
    }
#elif defined(__APPLE__)
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t n = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &n) == KERN_SUCCESS)
        s.process_rss = info.resident_size;
#elif defined(__linux__)
    if (auto* f = std::fopen("/proc/self/statm", "r")) {
        unsigned long long pages = 0;
        const long page = sysconf(_SC_PAGESIZE);
        if (page > 0 && std::fscanf(f, "%*s %llu", &pages) == 1) s.process_rss = pages * uint64_t(page);
        std::fclose(f);
    }
#endif
    if (budget) {
        const auto v = budget->view();
        s.ram_reserve = std::max(floor.value_or(0), v.physical_floor);
        s.commit_reserve = v.commit_floor;
        s.host_limit = v.limit;
        uint64_t charged = 0;
        for (uint64_t bytes : v.used) charged += std::min(bytes, UINT64_MAX - charged);
        s.host_charged = charged;
    }
}

inline const char* memory_backend() {
#if defined(STRATA_GPU_METAL)
    return "metal";
#elif defined(STRATA_GPU_SYCL)
    return "sycl";
#elif defined(STRATA_USE_HIP)
    return "hip";
#else
    return "cuda";
#endif
}

// Only compile-time labels and numbers enter this line. No paths, tokens or conversation IDs.
inline void write_memory_report(const char* phase, const MemorySnapshot& s,
                                const char* operation = nullptr) {
    const bool advice = memory_mode() != MemoryMode::stats;
    std::string line = "POLY_MEMORY {\"v\":1,\"mode\":\"";
    line += memory_auto() ? "auto" : advice ? "shadow" : "stats";
    if (operation) {
        line += "\",\"operation\":\"";
        line += operation;
    }
    line += "\",\"backend\":\"";
    line += memory_backend();
    line += "\",\"phase\":\"";
    line += phase;
    line += "\",\"device\":";
    line += s.device < 0 ? "null" : std::to_string(s.device);
    const auto flag = [](std::optional<bool> x) { return x ? (*x ? "true" : "false") : "null"; };
    line += ",\"unified\":";
    line += flag(s.unified);
    line += ",\"elastic\":";
    line += flag(s.elastic);
    line += ",\"incomplete\":";
    line += flag(s.incomplete);
    s.fields([&](const char* key, std::optional<uint64_t> x) {
        if (!x) return;
        line += ",\"";
        line += key;
        line += "\":" + std::to_string(*x);
    });
    if (advice) {
        auto append = [&](const char* domain, const MemoryAdvice& a) {
            line += ",\"";
            line += domain;
            line += "\":{\"reason\":\"";
            line += a.reason;
            line += "\",\"action\":\"";
            line += a.action;
            line += "\",\"deficit\":";
            line += a.deficit ? std::to_string(*a.deficit) : "null";
            line += ",\"target\":" + std::to_string(a.target) + "}";
        };
        const auto plan = memory_plan(s);
        if (plan.shared) append("shared", plan.host);
        else {
            append("host", plan.host);
            append("gpu", plan.gpu);
        }
    }
    std::fprintf(stderr, "%s}\n", line.c_str());
}

template<class Sample>
void report_memory(const char* phase, Sample sample) noexcept {
    if (!memory_trace()) return;
    try {
        MemorySnapshot s;
        sample(s);
        write_memory_report(phase, s);
    } catch (...) {
        std::fprintf(stderr, "strata-poly: memory sample unavailable at %s\n", phase);
    }
}

// Keep sampler/log failures separate from allocator failures. An exception while
// modifying a device must propagate to the worker's normal error handling.
template<class Sample, class Apply>
bool balance_memory(MemoryBalanceClock& timer, std::chrono::steady_clock::time_point now,
                    Sample sample, Apply apply, const MemorySnapshot* primary = nullptr) {
    if (!memory_auto()) return false;
    MemorySnapshot before;
    try {
        sample(before);
    } catch (...) {
        return false;
    }
    const auto targets = memory_targets(before, timer.recovery(now), primary);
    if (!targets.host && !targets.gpu && !targets.grow) return false;
    const char* operation = apply(before, targets);
    if (targets.grow) timer.tried_growth(now);
    else timer.pressure(now, operation != nullptr);
    if (!operation) return false;
    if (!memory_trace()) return true;
    try {
        write_memory_report("balance_before", before, operation);
        MemorySnapshot after;
        sample(after);
        write_memory_report("balance_after", after, operation);
    } catch (...) {
        std::fprintf(stderr, "strata-poly: memory sample unavailable after %s\n", operation);
    }
    return true;
}

} // namespace strata::poly
