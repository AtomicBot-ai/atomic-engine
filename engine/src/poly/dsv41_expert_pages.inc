// DS41 CUDA research build. Only active in the traced hybrid
// verification path or the opt-in prompt trial. Files stay mapped through the pool join.
struct Ds41ExpertPages {
    using Clock = std::chrono::steady_clock;
    // Size prompt page reads and the optional resident GPU split for
    // every route in a batch, independently of the DSpark verify window.
    static constexpr int limit = Ds41PrefillBatch::routes;
    static_assert(limit >= Dsv41Hybrid::max_routes);
    enum Mode { disabled, control, split, overlap, slices };
    static Mode prompt_mode() {
        static const Mode mode = [] {
            const char* s = std::getenv("STRATA_POLY_DS41_PREFILL_PAGES");
            if (!s || !*s) return disabled;
            if (!std::strcmp(s, "control")) return control;
            if (!std::strcmp(s, "slices")) return slices;
            throw std::invalid_argument("invalid DS41_PREFILL_PAGES");
        }();
        return mode;
    }
    static Mode requested() {
        static const Mode mode = [] {
            const char* s = std::getenv("STRATA_POLY_DS41_EXPERT_PAGES");
            if (!s || !*s) return disabled;
            if (!std::strcmp(s, "control")) return control;
            if (!std::strcmp(s, "split")) return split;
            if (!std::strcmp(s, "overlap")) return overlap;
            if (!std::strcmp(s, "slices")) return slices;
            throw std::invalid_argument("invalid DS41_EXPERT_PAGES");
        }();
        return mode;
    }
    struct Range {
        const uint8_t* data;
        size_t bytes;
        int group, matrix;
    };
    Range ranges[3 * limit];
    int tasks[3 * limit];
    static constexpr int max_parts = 16;
    Range pieces[max_parts];
    int parts = 0, gu_splits = 0;
    Clock::time_point batch_start;
    double done_us[3 * limit];
    int count = 0, cold = 0, gate_cold = 0, scheduled = 0;
    uint64_t cold_bytes = 0, scheduled_bytes = 0;
    size_t page = 0;
    Mode mode = disabled;
    double load_us = 0, check_us = 0;
    uint32_t load_faults = 0, check_faults = 0;

    static double elapsed(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::micro>(b-a).count();
    }
    void read(const uint8_t* p, size_t bytes) const noexcept {
        // Cover the first partial page, then the first byte of every
        // subsequent page. Never touch one byte beyond the mapped span.
        auto* v = static_cast<const volatile uint8_t*>(p);
        (void)v[0];
        for (size_t j = page - reinterpret_cast<uintptr_t>(p) % page; j < bytes; j += page)
            (void)v[j];
    }
    void touch(const Range& r) const noexcept { read(r.data, r.bytes); }

    void setup(Workers& pool, const CpuExpert* jobs, const int* by, const int* run, int groups,
               size_t g, size_t u, size_t d, int* order) {
        if (groups < 1 || groups > limit || !g || !u || !d)
            throw std::logic_error("DS41 mapped group bounds");
        page = ds41_page_bytes();

        // Two interior samples are a scheduling hint only. The split
        // experiment always demands every page of every selected matrix.
        for (int i = 0; i < groups; ++i) {
            const auto& e = jobs[by[run[i]]];
            ranges[count++] = {e.gate,g,i,0};
            ranges[count++] = {e.up,  u,i,1};
            ranges[count++] = {e.down,d,i,2};
        }
#ifdef _WIN32
        PSAPI_WORKING_SET_EX_INFORMATION probe[6 * limit]{};
        for (int i = 0; i < count; ++i) {
            const auto& r = ranges[i];
            probe[2*i].VirtualAddress = const_cast<uint8_t*>(r.data + r.bytes / 4);
            probe[2*i+1].VirtualAddress = const_cast<uint8_t*>(r.data + 3 * r.bytes / 4);
        }
        if (!QueryWorkingSetEx(GetCurrentProcess(),probe,DWORD(2*count*sizeof(probe[0]))))
            throw std::runtime_error("DS41 working set query");
#endif
        bool miss[limit]{};
        for (int i = 0; i < count; ++i) {
            const auto& r = ranges[i];
#ifdef _WIN32
            if (probe[2*i].VirtualAttributes.Valid && probe[2*i+1].VirtualAttributes.Valid) continue;
#else
            if (Dsv41Memory::in_working_set(r.data + r.bytes / 4, 1) &&
                Dsv41Memory::in_working_set(r.data + 3 * r.bytes / 4, 1)) continue;
#endif
            if (r.matrix != 2) miss[r.group] = true;
            cold_bytes += r.bytes;
            tasks[cold++] = i;
        }
        for (int i = 0; i < groups; ++i) gate_cold += int(miss[i]);
        if (mode == overlap || mode == slices) {
            // Gate/up tiles have separate destinations. Only change their
            // execution order. Down reduction still uses the original routes.
            int ready = 0, pending = groups - gate_cold;
            for (int i = 0; i < groups; ++i) order[miss[i] ? pending++ : ready++] = i;
        }
        if (mode != split) return;
        // Diagnostic barrier. A second touch of the same spans measures
        // the loop and pool overhead. Neither pass runs in the time trial.
        auto sweep = [&] {
            pool.run(count, [&](int t) { touch(ranges[t]); });
        };
        auto f0 = Dsv41Memory::snapshot(false).faults;
        auto t0 = Clock::now();
        sweep();
        auto t1 = Clock::now();
        auto f1 = Dsv41Memory::snapshot(false).faults;
        auto t2 = Clock::now();
        sweep();
        auto t3 = Clock::now();
        auto f2 = Dsv41Memory::snapshot(false).faults;
        load_us = elapsed(t0,t1);
        check_us = elapsed(t2,t3);
        load_faults = f1-f0;
        check_faults = f2-f1;
    }
    int schedule(const Dsv41Hybrid::Split* work, int threads) {
        if (mode != overlap && mode != slices) return 0;
        if (work && count > 3 * Dsv41Hybrid::Split::capacity)
            throw std::logic_error("DS41 page groups exceed the GPU split");
        for (int i = 0; i < cold; ++i) {
            const int k = tasks[i];
            const auto& r = ranges[k];
            // The hybrid upload worker or a cached GPU slot already
            // handles these weights. Leave its copies entirely alone.
            if (work && work->on_gpu[r.group] &&
                (r.matrix == 2 || !work->down_only || work->gpu_gate[r.group])) continue;
            tasks[scheduled++] = k;
            scheduled_bytes += r.bytes;
        }
        // For a short queue, shorten the longest matrix reads. Leave at
        // least a fifth of the workers for the resident gate/up products.
        // Long queues keep the original matrix order and granularity.
        const int cap = std::min(max_parts, threads * 4 / 5);
        if (mode == slices && scheduled > 0 && scheduled < cap) {
            for (int i = 0; i < scheduled; ++i) pieces[i] = ranges[tasks[i]];
            parts = scheduled;
            constexpr size_t align = 64 * 1024, minimum = 256 * 1024;
            while (parts < cap) {
                int best = -1;
                size_t score = 0;
                for (int i = 0; i < parts; ++i) {
                    const auto& r = pieces[i];
                    if (r.bytes < 2 * minimum + align) continue;
                    // Give similar-size gate/up reads priority over down.
                    const size_t weight = r.bytes + (r.matrix == 2 ? 0 : r.bytes / 8);
                    if (weight > score) { best = i; score = weight; }
                }
                if (best < 0) break;
                auto& r = pieces[best];
                const size_t mid = r.bytes / 2;
                const size_t cut = mid + align / 2 -
                    (reinterpret_cast<uintptr_t>(r.data + mid) + align / 2) % align;
                if (cut < minimum || cut > r.bytes - minimum || align % page)
                    throw std::logic_error("DS41 page boundary");
                pieces[parts++] = {r.data + cut, r.bytes - cut, r.group, r.matrix};
                r.bytes = cut;
                gu_splits += int(r.matrix != 2);
            }
            uint64_t covered = 0;
            for (int i = 0; i < parts; ++i) covered += pieces[i].bytes;
            if (covered != scheduled_bytes) throw std::logic_error("DS41 split coverage");
        }
        if (scheduled) batch_start = Clock::now();
        return parts ? parts : scheduled;
    }
    void serve(int i) noexcept {
        touch(parts ? pieces[i] : ranges[tasks[i]]);
        // Each task has a single writer, observed after the pool joins.
        done_us[i] = elapsed(batch_start, Clock::now());
    }
    void report(int layer, int rows, int groups, uint32_t faults, Clock::time_point begin,
                Clock::time_point gate, Clock::time_point end, int prompt_threads = 0,
                const float* prompt_output = nullptr) const {
        const int jobs = parts ? parts : scheduled;
        const double tail = jobs ? *std::max_element(done_us,done_us + jobs) : 0.;
        static const bool rd10_light=Dsv41Groups::enabled("STRATA_POLY_DS41_RD10_LIGHT");
        if (rd10_light) {
            // Sum only the counters. The timing path must not hash prompt output.
            static thread_local int grouped=0, cold_count=0, ntasks=0;
            static thread_local unsigned long long miss=0, copied=0, pf=0;
            if (layer%40==0) { grouped=0;cold_count=0;ntasks=0;miss=0;copied=0;pf=0; }
            grouped+=groups;cold_count+=cold;miss+=cold_bytes;ntasks+=scheduled;copied+=scheduled_bytes;pf+=faults;
            if (layer%40==39)
                std::fprintf(stderr,"RD10_PAGES phase=%d rows=%d groups=%d cold=%d cold_bytes=%llu tasks=%d bytes=%llu faults=%llu\n",
                    prompt_output?0:1,rows,grouped,cold_count,miss,ntasks,copied,pf);
            return;
        }
        if (prompt_output) {
            // Same fingerprint as verification, but independent for each
            // layer. Keep this outside the expert timers in both arms.
            uint64_t mark = 14695981039346656037ull;
            // Compare individual positions even when tile boundaries differ.
            char row_marks[16 * Ds41PrefillBatch::rows + 1]{};
            for (int r = 0; r < rows; ++r) {
                uint64_t row_mark = 14695981039346656037ull;
                const float* row = prompt_output + size_t(r) * Dsv41Hybrid::width;
                for (int i = 0; i < Dsv41Hybrid::width; ++i) {
                    uint32_t bits;
                    std::memcpy(&bits, row + i, sizeof(bits));
                    mark = (mark ^ bits) * 1099511628211ull;
                    row_mark = (row_mark ^ bits) * 1099511628211ull;
                }
                std::snprintf(row_marks + 16 * r, 17, "%016llx", (unsigned long long)row_mark);
            }
            std::fprintf(stderr,
                "strata-poly: DS41_PREFILL mode=%d batch=%d layer=%d rows=%d threads=%d groups=%d "
                "cold=%d cold_bytes=%llu tasks=%d bytes=%llu jobs=%d gu_splits=%d faults=%u "
                "read_tail_us=%.2f gate_us=%.2f down_us=%.2f total_us=%.2f mark=%llu row_marks=%s\n",
                int(mode),layer/40,layer%40,rows,prompt_threads,groups,cold,(unsigned long long)cold_bytes,
                scheduled,(unsigned long long)scheduled_bytes,jobs,gu_splits,unsigned(faults),
                tail,elapsed(begin,gate),elapsed(gate,end),elapsed(begin,end),(unsigned long long)mark,row_marks);
            return;
        }
        std::fprintf(stderr,
            "strata-poly: DS41_PAGES mode=%d layer=%d rows=%d groups=%d cold=%d gate_cold=%d cold_bytes=%llu "
            "tasks=%d bytes=%llu first_us=%.2f repeat_us=%.2f first_faults=%u repeat_faults=%u "
            "faults=%u gate_us=%.2f down_us=%.2f total_us=%.2f jobs=%d gu_splits=%d read_tail_us=%.2f\n",
            int(mode),layer,rows,groups,cold,gate_cold,(unsigned long long)cold_bytes,scheduled,
            (unsigned long long)scheduled_bytes,load_us,check_us,unsigned(load_faults),unsigned(check_faults),
            unsigned(faults),elapsed(begin,gate),elapsed(gate,end),elapsed(begin,end),jobs,gu_splits,tail);
    }
};
