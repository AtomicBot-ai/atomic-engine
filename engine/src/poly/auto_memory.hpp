#pragma once

#include <cstdint>
#include <cstdlib>

#if defined(__linux__)
#include "strata/platform/cgroup_mem.hpp"
#include "strata/platform/memory.hpp"
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#endif

namespace strata::poly {

inline bool auto_ple_io_available() noexcept {
#if defined(_WIN32)
    // The Windows direct reader has independent operator controls.
    return !std::getenv("STRATA_POLY_AUTO_PLE_DIRECT") && !std::getenv("STRATA_POLY_WIN_DIRECT");
#else
    return true;
#endif
}

/// Host memory ceiling in bytes, or zero if unknown. Compare the whole
/// model with this capacity without subtracting current memory use.
inline uint64_t auto_memory_budget() noexcept {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
    uint64_t budget = 0;
    const auto constrain = [&budget](uint64_t bytes) {
        if (bytes && (!budget || bytes < budget)) budget = bytes;
    };
#if defined(__linux__)
    try {
        const uint64_t ram = platform::total_physical_memory();
        constrain(ram);
        const auto limit = platform::cgroup_mem::probe_cgroup_room(ram).limit_bytes;
        if (limit != platform::cgroup_mem::kUnlimited) constrain(limit);
    } catch (...) {
        // The cgroup probe allocates strings and reads streams during startup.
        return 0;
    }
#elif defined(_WIN32)
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (GlobalMemoryStatusEx(&memory)) constrain(memory.ullTotalPhys);

    // Job limits cap committed memory. Ignore soft working-set targets
    // because Windows can grow the working set beyond them.
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION job{};
    if (QueryInformationJobObject(nullptr, JobObjectExtendedLimitInformation, &job, sizeof(job), nullptr)) {
        const DWORD flags = job.BasicLimitInformation.LimitFlags;
        if (flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY) constrain(job.ProcessMemoryLimit);
        if (flags & JOB_OBJECT_LIMIT_JOB_MEMORY) constrain(job.JobMemoryLimit);
    }
    SIZE_T low = 0, high = 0;
    DWORD flags = 0;
    if (GetProcessWorkingSetSizeEx(GetCurrentProcess(), &low, &high, &flags) &&
        (flags & QUOTA_LIMITS_HARDWS_MAX_ENABLE))
        constrain(high);
#elif defined(__APPLE__)
    uint64_t ram = 0;
    size_t size = sizeof(ram);
    if (sysctlbyname("hw.memsize", &ram, &size, nullptr, 0) == 0 && size == sizeof(ram)) constrain(ram);
    struct rlimit limit{};
    if (getrlimit(RLIMIT_AS, &limit) == 0 && limit.rlim_cur != RLIM_INFINITY) constrain(limit.rlim_cur);
#endif
    return budget;
#else
    return 0;
#endif
}

}  // namespace strata::poly
