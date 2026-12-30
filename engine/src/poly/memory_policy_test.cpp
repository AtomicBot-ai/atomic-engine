#include "memory_balance.hpp"
#include <cstdio>
#include <string_view>

using namespace strata::poly;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed: %s\n", #x); return 1; } } while (0)

int main() {
    using namespace std::literals;
    const auto mode_is = [](const char* value, MemoryMode mode, bool trace) {
        const auto config = parse_memory_config(value);
        return config.mode == mode && config.trace == trace;
    };
    CHECK(mode_is(nullptr, MemoryMode::automatic, false));
    CHECK(mode_is("", MemoryMode::automatic, false));
    CHECK(mode_is("auto", MemoryMode::automatic, true));
    CHECK(mode_is("stats", MemoryMode::stats, true));
    CHECK(mode_is("shadow", MemoryMode::shadow, true));
    CHECK(mode_is("off", MemoryMode::off, false));
    CHECK(mode_is("0", MemoryMode::off, false));
    CHECK(mode_is("unknown", MemoryMode::off, false));

    MemorySnapshot s;
    auto p = memory_plan(s);
    CHECK(!p.host.deficit && !p.gpu.deficit && p.host.action == "observe"sv);

    // Discrete budgets are independent. The DXGI excess is larger than the free-space shortfall.
    s.unified = false;
    s.ram_available = 30;
    s.ram_reserve = 80;
    s.gpu_free = 20;
    s.gpu_reserve = 40;
    s.gpu_budget = 120;
    s.gpu_usage = 155;
    s.gpu_pool = 10;
    s.gpu_expert_reclaimable = 90;
    s.elastic = true;
    s.host_scratch_reclaimable = 70;
    s.chat_parked = 500;
    s.cpu_tiles = 1000;
    p = memory_plan(s);
    CHECK(!p.shared && p.host.deficit == 50 && p.gpu.deficit == 35);
    CHECK(p.host.action == "release_prefill_scratch"sv && p.host.target == 50);
    CHECK(p.gpu.action == "release_gpu_pool"sv && p.gpu.target == 10);
    s.gpu_pool = 0;
    s.gpu_stage_reclaimable = 17;
    CHECK(memory_plan(s).gpu.action == "reduce_nano_cache"sv && memory_plan(s).gpu.target == 17);
    s.gpu_stage_reclaimable = 0;
    CHECK(memory_plan(s).gpu.action == "shrink_expert_cache"sv);
    s.elastic = false;
    s.gpu_kv = 200;
    CHECK(memory_plan(s).gpu.action == "no_candidate"sv);

    // A real prefill loan can consume the reserve until the last token.
    MemorySnapshot read;
    read.gpu_free = 152;
    read.gpu_reserve = 384;
    read.gpu_prompt_loan = 506;
    read.gpu_expert_reclaimable = 3776;
    read.elastic = true;
    const auto pending = memory_plan(read).gpu;
    CHECK(pending.deficit == 232 && pending.action == "recheck_after_prefill"sv && pending.target == 0);
    read.gpu_budget = 100;
    read.gpu_usage = 101;
    CHECK(memory_plan(read).gpu.action == "shrink_expert_cache"sv);
    read.gpu_usage = 90;
    read.gpu_prompt_loan = 0;
    CHECK(memory_plan(read).gpu.action == "shrink_expert_cache"sv);
    read.gpu_free = 426;
    CHECK(memory_plan(read).gpu.action == "hold"sv);

    // Counts of pinned, active and mapped bytes cannot be used as eviction candidates.
    s.host_scratch_reclaimable = 0;
    s.cpu_tiles_reclaimable = 40;
    CHECK(memory_plan(s).host.action == "reduce_muse_tiles"sv && memory_plan(s).host.target == 40);
    s.cpu_tiles_reclaimable = 0;
    s.host_commit_free = 5;
    s.commit_reserve = 100;
    s.host_limit = 100;
    s.host_charged = 162;
    p = memory_plan(s);
    CHECK(p.host.reason == "commit_reserve"sv && p.host.deficit == 95);
    CHECK(p.host.action == "review_parked_chats"sv);
    s.chat_parked = 0;
    s.chat_active = s.chat_pinned = s.mapped_model = UINT64_MAX;
    s.host_commit_free.reset();
    CHECK(memory_plan(s).host.reason == "host_limit"sv);
    CHECK(memory_plan(s).host.action == "reduce_cpu_tiles_next_load"sv);
    s.cpu_tiles = 0;
    CHECK(memory_plan(s).host.action == "no_candidate"sv);

    // Shared physical pages. A GPU-only limit cannot be met by dropping a host checkpoint.
    s = {};
    s.unified = true;
    s.ram_available = 10;
    s.ram_reserve = 40;
    s.gpu_free = 0;
    s.gpu_reserve = 20;
    s.gpu_allocated = 120;
    s.gpu_total = 100;
    s.host_scratch_reclaimable = 100;
    p = memory_plan(s);
    CHECK(p.shared && p.host.deficit == 30 && p.host.target == 30);
    s.gpu_allocated = 150;
    p = memory_plan(s);
    CHECK(p.host.reason == "working_set"sv && p.host.deficit == 50 && p.host.target == 0);
    s.ram_available = 40;
    s.gpu_allocated = 80;
    s.gpu_free = 20;
    CHECK(memory_plan(s).host.action == "hold"sv);

    // The automatic controller uses byte deficits, never the text of the advice.
    CHECK(memory_targets(read, false).gpu == 0);
    read.gpu_free = 152;
    read.unified = false;
    CHECK(memory_targets(read, false).gpu == 232);
    read.gpu_prompt_loan = 506;
    CHECK(memory_targets(read, false).gpu == 0);
    read.gpu_prompt_loan = 0;
    read.incomplete = true;
    CHECK(memory_targets(read, false).gpu == 0);
    read.incomplete = false;
    read.ram_reserve = 100;
    read.ram_available = 10;
    auto action = memory_targets(read, false);
    CHECK(action.host == 90 && action.gpu == 232 && action.physical_ram);
    read.unified = true;
    action = memory_targets(read, false);
    CHECK(action.host == 0 && action.gpu == 232);
    read.gpu_free = 380;
    action = memory_targets(read, false);
    CHECK(action.host == 90 && action.gpu == 0 && action.physical_ram);
    read.host_commit_free = 0;
    read.commit_reserve = 110;
    action = memory_targets(read, false);
    CHECK(action.host == 110 && action.gpu == 0 && !action.physical_ram);

    using namespace std::chrono_literals;
    MemoryBalanceClock timer;
    const auto now = std::chrono::steady_clock::time_point{};
    CHECK(timer.due(now) && !timer.due(now + 999ms) && timer.due(now + 1s));
    CHECK(!timer.recovery(now + 20s));
    timer.pressure(now, true);
    timer.pressure(now + 2s, false);
    CHECK(!timer.recovery(now + 6s) && timer.recovery(now + 7s));
    timer.tried_growth(now + 7s);
    CHECK(!timer.recovery(now + 8s));
    s.ram_available = 1000;
    s.gpu_free = kDefaultArenaHysteresisBytes + 20;
    CHECK(!memory_targets(s, false).grow && memory_targets(s, true).grow);
    s.gpu_free = kDefaultArenaHysteresisBytes;
    CHECK(!memory_targets(s, true).grow);
    // A retired fixed staging buffer has a known cost. Check its exact threshold.
    s.gpu_stage_retired = 43253760;
    s.gpu_free = *s.gpu_reserve + *s.gpu_stage_retired + kUploadRestoreSlack;
    CHECK(memory_targets(s, true).grow && !memory_targets(s, false).grow);
    --*s.gpu_free;
    CHECK(!memory_targets(s, true).grow);
    s.gpu_stage_retired.reset();
    s.gpu_free = kDefaultArenaHysteresisBytes + 20;
    const auto primary = s;
    s.ram_available.reset();
    CHECK(!memory_targets(s, true).grow);
    CHECK(memory_targets(s, true, &primary).grow);
    s.ram_reserve.reset();
    s.gpu_free = 0;
    CHECK(memory_targets(s, false, &primary).gpu == 20);
    return 0;
}
