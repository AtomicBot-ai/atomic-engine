// Shared by the worker's expert planner, pinned scratch and conversation blobs.
// The worker allocates. The spill writer can return a charge after the request ends.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <string>

namespace strata::poly {

struct HostCounters {
    std::optional<uint64_t> physical;
    std::optional<uint64_t> commit;
};

enum class HostUse { experts, mapped_target, scratch, conversations };

struct HostRoom {
    uint64_t bytes;
    const char* reason;
};

struct HostBudgetView {
    HostCounters os;
    uint64_t limit, physical_floor, commit_floor;
    std::array<uint64_t, 4> used;

    uint64_t bytes(HostUse use) const { return used[static_cast<size_t>(use)]; }

    const char* admission_error() const {
        if (!os.physical) return "physical_unknown";
        if (!os.commit) return "commit_unknown";
        if (*os.physical < physical_floor) return "physical_reserve";
        if (*os.commit < commit_floor) return "commit_reserve";
        return nullptr;
    }

    // Express commit pressure on the same scale as the physical floor, for the existing hysteresis policy.
    std::optional<uint64_t> pressure_available() const {
        if (!os.physical || !os.commit) return {};
        const uint64_t delta = physical_floor - commit_floor;
        return std::min(*os.physical, *os.commit + std::min(UINT64_MAX - *os.commit, delta));
    }

    HostRoom room(bool private_memory = true, uint64_t pending_private = 0) const {
        if (!os.physical) return {0, "physical_unknown"};
        if (!os.commit) return {0, "commit_unknown"};
        uint64_t remaining = limit;
        for (uint64_t bytes : used) remaining -= std::min(bytes, remaining);
        HostRoom result{remaining, "managed_budget"};
        auto constrain = [&](uint64_t available, uint64_t floor, const char* why) {
            uint64_t headroom = available - std::min(available, floor);
            if (headroom <= result.bytes) result = {headroom, why};
        };
        constrain(*os.physical, physical_floor, "physical_reserve");
        if (private_memory || pending_private > 0) {
            uint64_t commit_room = *os.commit - std::min(*os.commit, commit_floor);
            if (pending_private > commit_room) return {0, "commit_reserve"};
            if (private_memory) constrain(*os.commit, commit_floor, "commit_reserve");
        }
        result.bytes -= std::min(result.bytes, pending_private);
        return result;
    }
};

// The ordinary Windows layout spends one quarter on private slots and the rest on file-backed pages.
// The locked layout spends the whole allowance on private slots or cold LUTs.
inline HostRoom expert_room(HostBudgetView v, bool private_only, uint64_t pending, uint64_t standby) {
    if (v.os.physical) *v.os.physical -= std::min(*v.os.physical, standby);
    auto room = v.room(false, pending);
    auto priv = v.room(true, pending);
    const uint64_t factor = private_only ? 1 : 4;
    const uint64_t bound = priv.bytes > UINT64_MAX / factor ? UINT64_MAX : priv.bytes * factor;
    return bound < room.bytes ? HostRoom{bound, priv.reason} : room;
}

inline size_t fitting_slots(size_t desired, size_t experts, size_t slot_bytes, size_t remaining) {
    return slot_bytes ? std::min({desired, experts, remaining / slot_bytes}) : 0;
}

class HostBudget {
public:
    using Probe = std::function<HostCounters()>;
    static constexpr uint64_t reserve = uint64_t(4) << 30;

    HostBudget(uint64_t bytes, uint64_t floor, Probe probe)
        : limit_(bytes), physical_floor_(std::max(floor, reserve)), probe_(std::move(probe)) {}

    HostBudgetView view() const {
        std::lock_guard<std::mutex> guard(mutex_);
        return {probe_(), limit_, physical_floor_, reserve, used_};
    }

    bool acquire(HostUse use, size_t bytes, const char** denied = nullptr) {
        if (bytes == 0) return true;
        std::lock_guard<std::mutex> guard(mutex_);
        HostBudgetView v{probe_(), limit_, physical_floor_, reserve, used_};
        const HostRoom room = v.room(use != HostUse::mapped_target);
        if (bytes > room.bytes) {
            if (denied) *denied = room.reason;
            return false;
        }
        used_[static_cast<size_t>(use)] += bytes;
        return true;
    }

    void release(HostUse use, size_t bytes) {
        std::lock_guard<std::mutex> guard(mutex_);
        used_[static_cast<size_t>(use)] -= bytes;
    }

private:
    uint64_t limit_, physical_floor_;
    Probe probe_;
    mutable std::mutex mutex_;
    std::array<uint64_t, 4> used_{};
};

} // namespace strata::poly
