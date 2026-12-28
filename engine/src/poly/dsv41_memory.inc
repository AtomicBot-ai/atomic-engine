// Included in namespace strata::poly after CpuExpert and the platform headers.
// The session owns all state. No model pointers escape into subsequent engines.
#if defined(_WIN32) || defined(__linux__)
static std::size_t ds41_page_bytes() {
    static const std::size_t page = []() -> std::size_t {
#ifdef _WIN32
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return si.dwPageSize;
#else
        const long n = sysconf(_SC_PAGESIZE);
        if (n <= 0) throw std::runtime_error("DS41 cannot query Linux page size");
        return (std::size_t) n;
#endif
    }();
    return page;
}
#endif


// No policy changes during a response. When returning to the normal
// policy, discard stale heat and device hints, not token or KV history.
void Dsv41Memory::choose_retention() {
    if (!auto_keep) return;
    const bool cpu = Ds41Schedule::enabled() &&
                     ds41_sched.prefer_cpu_retention(Ds41Schedule::background());
    if (keep_cpu && !cpu) {
        for (auto& pair : state) {
            pair.second.device = false;
            pair.second.heat = 0;
            pair.second.seen = 0;
        }
    }
    keep_cpu = cpu;
    std::fprintf(stderr,"DS41_IO_POLICY request=%u keep_cpu=%d seeded=%d direct=%d\n",
                 request,int(cpu),int(ds41_sched.seeded),int(ds41_sched.direct));
}

Dsv41Memory::Dsv41Memory(const void* engine, bool eligible) : owner(engine) {
#if defined(_WIN32) || defined(__linux__)
    if (!eligible) return;
    trace = Dsv41Groups::enabled("STRATA_POLY_DS41_EXPERT_RAM_TRACE");
    prefer = Dsv41Groups::enabled("STRATA_POLY_DS41_KEEP_DECODE");
    select_history = prefer && Dsv41Groups::enabled("STRATA_POLY_DS41_MATCH_DECODE");
    forecast = trace && select_history && Dsv41Groups::enabled("STRATA_POLY_DS41_DECODE_FORECAST");
    keep_cpu = !forecast && trace && select_history && Dsv41Groups::enabled("STRATA_POLY_DS41_IO_KEEP");
    if (keep_cpu) std::fprintf(stderr,"DS41_IO_KEEP decode=1\n");
    const char* mode = std::getenv("STRATA_POLY_DS41_IO_KEEP");
    auto_keep = !forecast && trace && select_history && mode && !std::strcmp(mode,"auto");
    if (auto_keep) choose_retention();
    // Keep the combined experiment intact. Direct dispatch alone leaves
    // the host eviction and read-ahead policies at their baseline values.
    direct_vram = forecast || (trace && select_history && Dsv41Groups::enabled("STRATA_POLY_DS41_DIRECT_VRAM"));
    if (direct_vram)
        std::fprintf(stderr, "DS41_DIRECT_VRAM enabled=1 forecast=%d\n", int(forecast));
    if (!trace && !prefer) return;
    state.reserve(40 * 384);
    active = this;
#else
    (void) eligible;
#endif
}

// Query only. Reading an evicted matrix to fill an idle slot can make the
// next request wait for SSD I/O. Reject the entire expert on an unknown page.
bool Dsv41Memory::in_working_set(const uint8_t* data, size_t bytes) {
    if (!data || !bytes) return false;
    const auto page = ds41_page_bytes();
    const auto addr = reinterpret_cast<uintptr_t>(data);
    auto cursor = addr - addr % page;
    const auto last = addr + bytes - 1;
    if (last < addr) return false;
    PSAPI_WORKING_SET_EX_INFORMATION probe[256]{};
    for (;;) {
        const auto count = std::min<size_t>(256, 1 + (last - cursor) / page);
        for (size_t i = 0; i < count; ++i)
            probe[i].VirtualAddress = reinterpret_cast<void*>(cursor + i * page);
        if (!QueryWorkingSetEx(GetCurrentProcess(), probe, DWORD(count * sizeof(*probe)))) return false;
        for (size_t i = 0; i < count; ++i)
            if (!probe[i].VirtualAttributes.Valid) return false;
        if (last - cursor < count * page) return true;
        cursor += count * page;
    }
}

Dsv41Memory::Snapshot Dsv41Memory::snapshot(bool working) {
    (void) working;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pm{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pm, sizeof(pm)))
        throw std::runtime_error("DS41 process memory counters unavailable");
    return {(std::uint32_t) pm.PageFaultCount, (std::uint64_t) pm.WorkingSetSize};
#else
    return {};
#endif
}

void Dsv41Memory::change(int next) {
    if (trace && phase >= 0) {
        const auto now = snapshot();
        const auto& s = stats;
        const auto count = [](std::uint64_t n) { return (unsigned long long) n; };
        std::fprintf(stderr,
            "strata-poly: DS41_MEMORY request=%u phase=%d prefer=%d faults=%u cpu_faults=%llu affected_faults=%llu "
            "calls=%llu groups=%llu new_groups=%llu from_prompt=%llu from_decode=%llu from_end=%llu bytes=%llu "
            "absent_returned=%llu absent_other=%llu samples=%llu bad_samples=%llu trims=%llu hot_trims=%llu "
            "released=%llu dropped_decode=%llu ranked=%llu trim_ms=%.3f ws_before=%llu ws_after=%llu\n",
            request, phase, (int) prefer, (unsigned) (now.faults - initial.faults), count(s.cpu_faults),
            count(s.affected_faults), count(s.calls), count(s.groups), count(s.new_groups), count(s.returned[0]),
            count(s.returned[1]), count(s.returned[2]), count(s.return_bytes), count(s.absent_returned),
            count(s.absent_other), count(s.samples), count(s.bad_samples), count(s.trims), count(s.hot_trims),
            count(s.released), count(s.dropped_decode), count(s.ranked), s.trim_ms,
            count(initial.working), count(now.working));
    }
    if ((forecast || keep_cpu) && phase == 1) {
        size_t eligible = 0, repeated = 0, gpu = 0;
        for (const auto& pair : state) {
            const Entry& e = pair.second;
            if (e.last_decode != request) continue;
            if (e.device) ++gpu;
            else if (e.dropped < 0) {
                ++eligible;
                if (demand(e) >= 1.5f) ++repeated;
            }
        }
        std::fprintf(stderr, "%s request=%u host_candidates=%zu high_priority=%zu device_last=%zu\n",
                     keep_cpu ? "DS41_IO_RETAIN" : "DS41_FORECAST",
                     request, eligible, repeated, gpu);
    }
    if (next == 0) {
        ++request;
        if (forecast || keep_cpu) step += 40; // one window of decay across a turn boundary
    }
    if (next == 1 && auto_keep) choose_retention();
    phase = next;
    stats = {};
    if (trace && phase >= 0) initial = snapshot();
}

// Select a previous answer before any expert pages of this request are
// trimmed. Only overlap of four-token spans is used. Work and storage are
// bounded even when a caller passes a long shared prefix.
void Dsv41Memory::predict(const std::vector<std::int32_t>& ids) {
    match = 0;
    pending.id = request;
    auto& q = pending.grams;
    q.clear();
    constexpr size_t limit = 512, span = 4;
    const size_t start = ids.size() > limit ? ids.size() - limit : 0;
    for (size_t i = start + span; i <= ids.size(); ++i) {
        std::uint64_t h = 14695981039346656037ull;
        for (size_t j = i - span; j < i; ++j)
            h = (h ^ static_cast<std::uint32_t>(ids[j])) * 1099511628211ull;
        q.push_back(h);
    }
    std::sort(q.begin(), q.end());
    q.erase(std::unique(q.begin(), q.end()), q.end());

    // Require at least half the spans by Dice similarity. Prefer the
    // newest answer on ties. Use the original recency rule on a miss.
    unsigned source = 0;
    size_t best = 0, denom = 1;
    for (int k = 0; k < history_size && history[k].id; ++k) {
        const auto& g = history[k].grams;
        size_t overlap = 0, n = g.size() + q.size();
        for (size_t a = 0, b = 0; a < g.size() && b < q.size();) {
            if (g[a] < q[b]) ++a;
            else if (g[a] > q[b]) ++b;
            else { ++overlap; ++a; ++b; }
        }
        if (overlap && 4 * overlap >= n && overlap * denom > best * n) {
            source = history[k].id;
            match = 1u << k;
            best = overlap;
            denom = n;
        }
    }
    if (trace) {
        unsigned predicted = 0, dropped = 0;
        for (const auto& pair : state) {
            if (!(pair.second.history & match)) continue;
            ++predicted;
            dropped += pair.second.dropped >= 0;
        }
        std::fprintf(stderr,
            "strata-poly: DS41_MATCH request=%u source=%u permille=%u predicted=%u dropped=%u\n",
            request, source, (unsigned) (2000 * best / denom), predicted, dropped);
    }
}

void Dsv41Memory::record() {
    unsigned used = 0, overlap = 0;
    for (const auto& pair : state) {
        if (pair.second.last_decode != request) continue;
        ++used;
        overlap += (pair.second.history & match) != 0;
    }
    if (trace)
        std::fprintf(stderr, "strata-poly: DS41_REUSE request=%u unique=%u overlap=%u\n", request, used, overlap);
    match = 0;
    if (!used || pending.grams.empty()) return;
    for (int k = history_size - 1; k > 0; --k) history[k] = std::move(history[k - 1]);
    history[0] = std::move(pending);
    for (auto& pair : state) {
        auto& e = pair.second;
        e.history = static_cast<unsigned char>(((e.history << 1) | (e.last_decode == request))
                                               & ((1u << history_size) - 1u));
    }
}

// A layer occurs once per 40-layer verification window. Count one
// observation per distinct expert in a window, not per draft sibling.
// Halve the contribution of older windows about every four visits.
float Dsv41Memory::demand(const Entry& e) const {
    static constexpr float weights[] = {1.f,.84f,.71f,.59f,.50f,.42f,.35f,.30f,
                                        .25f,.21f,.18f,.15f,.125f,.105f,.088f,.074f};
    const auto age = (step - e.seen) / 40;
    const float recent = age < 16 ? e.heat * weights[age] : 0.f;
    return recent + ((e.history & match) ? .5f : 0.f);
}

// Rank only pages that could still be held. Do not spend the host
// budget twice for triples already served in full on the device.
float Dsv41Memory::retention(const std::uint8_t* key) const {
    if (!forecast && !rank_cpu()) return priority(key);
    const auto it = state.find(key);
    if (it == state.end() || it->second.dropped >= 0 || it->second.device) return 0.f;
    return demand(it->second);
}

// Current verification takes priority. The normal frequency rank breaks
// ties and ram_keep still accounts for bytes in all tiers.
float Dsv41Memory::priority(const std::uint8_t* key) const {
    const auto it = state.find(key);
    if (it == state.end() || !it->second.last_decode) return 0.f;
    if (forecast || rank_cpu()) {
        // Hot sweeps compare exact integer tiers. Even the top tier
        // remains reclaimable when the system is under pressure.
        const float score = retention(key);
        return score >= 1.5f ? 2.f : score > 0.f ? 1.f : 0.f;
    }
    const unsigned age = request - it->second.last_decode;
    if (age == 0) return 2.f;
    if (match) return (it->second.history & match) ? 1.f : 0.f;
    return age == 1 ? 1.f : 0.f;
}

void Dsv41Memory::drop(const std::uint8_t* key) {
    const auto it = state.find(key);
    if (it == state.end() || it->second.dropped >= 0) return;
    if (priority(key) > 0) ++stats.dropped_decode;
    it->second.dropped = phase;
    ++stats.released;
}

std::uint32_t Dsv41Memory::visit(const CpuExpert* jobs, const int* order, const int* runs, int count,
                                std::uint64_t bytes, bool verification) {
    if (phase < 0) return 0;
    if ((forecast || rank_cpu()) && verification) ++step;
    ++stats.calls;
    stats.groups += count;
    affected = false;
#ifdef _WIN32
    // Sample one interior page of each matrix without touching the model file.
    // The full count comes from the process counters around the worker calls.
    constexpr int batch = 48;
    PSAPI_WORKING_SET_EX_INFORMATION probes[3 * batch];
    bool after_drop[batch];
    int at = 0;
#endif
    for (int u = 0; u < count; ++u) {
        const CpuExpert& e = jobs[order[runs[u]]];
        auto entry = state.try_emplace(e.gate);
        auto& item = entry.first->second;
        // The CPU-only policy learns from verified target batches. Never
        // change admission for the prompt, the draft or the CUDA cache.
        if (forecast || (rank_cpu() && verification)) {
            // The previous-turn prior is not accumulated into the heat.
            const float recent = demand(item) - ((item.history & match) ? .5f : 0.f);
            item.heat = verification ? recent + 1.f : std::max(recent, .5f);
            item.seen = step;
        }
        if (verification) item.last_decode = request;
        const bool returning = item.dropped >= 0;
        if (!trace) continue;
        if (entry.second) ++stats.new_groups;
        if (returning) {
            ++stats.returned[item.dropped];
            stats.return_bytes += bytes;
            item.dropped = -1;
            affected = true;
        }
#ifdef _WIN32
        after_drop[at] = returning;
        int j = 3 * at++;
        for (auto* ptr : {e.gate, e.up, e.down}) {
            probes[j] = {};
            probes[j++].VirtualAddress = const_cast<std::uint8_t*>(ptr + ds41_page_bytes());
        }
        if (at == batch || u + 1 == count) {
            if (QueryWorkingSetEx(GetCurrentProcess(), probes, (DWORD) (3 * at * sizeof(probes[0])))) {
                stats.samples += 3 * at;
                for (int k = 0; k < 3 * at; ++k)
                    if (!probes[k].VirtualAttributes.Valid)
                        ++(after_drop[k / 3] ? stats.absent_returned : stats.absent_other);
            } else stats.bad_samples += 3 * at;
            at = 0;
        }
#endif
    }
    return trace ? snapshot(false).faults : 0;
}

void Dsv41Memory::finish(std::uint32_t before) {
    if (phase < 0) return;
    if (trace) {
        const auto delta = snapshot(false).faults - before;
        stats.cpu_faults += delta;
        if (affected) stats.affected_faults += delta;
    }
}
