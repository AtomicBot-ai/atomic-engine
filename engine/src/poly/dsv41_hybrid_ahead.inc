// CUDA diagnostic. Only the serving thread evaluates predictions
// and records the real routes. Readers only touch immutable mapped weights.
struct Ds41Ahead {
    static inline thread_local Ds41Ahead* active = nullptr;
    static int distance() {
        // Fixed for the process. The CUDA graph captures the future router.
        static const int depth = [] {
            if (!Dsv41Groups::enabled("STRATA_POLY_DS41_HYBRID")) return 0;
            const char* v = std::getenv("STRATA_POLY_DS41_HYBRID_AHEAD");
            if (!v || !*v || !std::strcmp(v, "0")) return 0;
            if (v[0] >= '1' && v[0] <= '3' && !v[1]) return int(v[0] - '0');
            throw std::invalid_argument("DS41 hybrid ahead must be 0, 1, 2 or 3");
        }();
        return depth;
    }
    static bool enabled() { return distance() != 0; }

    static int reader_count(int depth) {
        const char* r=std::getenv("STRATA_POLY_DS41_RD11_READERS");
        if(!r || !*r)return depth==1?1:2;
        if(depth!=2 || (std::strcmp(r,"1") && std::strcmp(r,"2")))throw std::invalid_argument("RD11 readers/depth");
        return r[0]-'0';
    }
    static int narrow() {
        static int value=[]{
            const char* v=std::getenv("STRATA_POLY_DS41_RD11_NARROW");
            if(!v || !*v)return 0;
            if(v[0]<'1'||v[0]>'5'||v[1])throw std::invalid_argument("RD11 narrow");
            return int(*v-'0');
        }();
        return value;
    }
    struct Forecast {
        std::array<float, 384> scores{};
        int chosen[2] = {-1,-1};
        std::atomic<bool> ready[2]{};
    };
    struct Task {
        int layer, rank;
        const uint8_t* ptr[3];
        size_t bytes[3];
    };
    const void* owner;
    unsigned request;
    int rows;
    const int depth = distance(), readers = reader_count(depth);
    const int picks = rows <= narrow() ? 1 : readers;
    const bool diagnostic=Dsv41Groups::enabled("STRATA_POLY_DS41_RD11_AUDIT");
    int proposed[2]{}, hit[2]{}, timely[2]{}, filtered[2]{};
    std::array<Forecast, 40> target{};
    int layers = 0, selections = 0, overlap = 0, needed = 0, offered = 0, matched = 0;
    int early = 0, busy = 0, pressure = 0, hot = 0, no_pick = 0;
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;
    Task queue[2]{};
    int head = 0, queued = 0, working = 0, peak = 0, peak_queue = 0;
    std::atomic<int> deadline{-1};
    std::thread worker[2];
    struct Stats { uint64_t bytes = 0; int started = 0, done = 0, started_by[2]{}, done_by[2]{}; uint64_t full_by[2]{}, bytes_by[2]{}; };
    Stats stats[2]{};

    Ds41Ahead(const void* engine, int n, unsigned seq) : owner(engine), request(seq), rows(n) {
        if (active) throw std::logic_error("nested DS41 ahead window");
        try {
            for (int i = 0; i < readers; ++i)
                worker[i] = std::thread([this, i] { serve(stats[i]); });
        } catch (...) {
            shutdown();
            throw;
        }
        active = this;
    }
    void shutdown() {
        deadline.store(40);
        {
            std::lock_guard<std::mutex> lock(mu);
            stop = true;
        }
        cv.notify_all();
        for (auto& t : worker) if (t.joinable()) t.join();
    }
    ~Ds41Ahead() {
        active = nullptr;
        shutdown();
        if(diagnostic)for(int i=0;i<2;++i){
            auto& a=stats[0];auto& b=stats[1];
            auto full=a.full_by[i]+b.full_by[i], touched=a.bytes_by[i]+b.bytes_by[i];
            int started=a.started_by[i]+b.started_by[i],complete=a.done_by[i]+b.done_by[i];
            std::fprintf(stderr,"RD11_PICK rank=%d rows=%d issued=%d started=%d matched=%d early=%d micro=%d miss=%d done=%d unstarted=%d partial=%d full_bytes=%llu partial_bytes=%llu\n",
                i+1,rows,proposed[i],started,hit[i],timely[i],filtered[i],proposed[i]-hit[i]-filtered[i],complete,
                proposed[i]-started,started-complete,(unsigned long long)full,(unsigned long long)(touched-full));
        }
        std::fprintf(stderr,
            "strata-poly: DS41_AHEAD request=%u rows=%d layers=%d depth=%d readers=%d predictions=%d overlap=%d "
            "actual=%d issued=%d matched=%d early=%d complete=%d busy=%d pressure=%d hot=%d no_pick=%d "
            "bytes=%llu peak=%d queued_peak=%d started0=%d started1=%d\n",
            request, rows, layers, depth, readers, selections, overlap, needed, offered, matched, early,
            stats[0].done + stats[1].done, busy, pressure, hot, no_pick,
            static_cast<unsigned long long>(stats[0].bytes + stats[1].bytes),
            peak, peak_queue, stats[0].started, stats[1].started);
    }

    void serve(Stats& s) {
        for (;;) {
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock, [this] { return queued || stop; });
            if (stop) return;
            const Task task = queue[head];
            head = (head + 1) % 2;
            --queued;
            if (deadline.load() >= task.layer) continue;
            ++s.started;
            if(diagnostic) ++s.started_by[task.rank];
            ++working;
            peak = std::max(peak, working);
            lock.unlock();
            bool all = true;
            for (int i = 0; i < 3 && all; ++i) {
                for (size_t pos = 0; pos < task.bytes[i];) {
                    if (deadline.load() >= task.layer) { all = false; break; }
                    const size_t count = std::min<size_t>(task.bytes[i] - pos, 128 * 1024);
                    touch_pages(task.ptr[i] + pos, count);
                    s.bytes += count;
                    if(diagnostic) s.bytes_by[task.rank]+=count;
                    pos += count;
                }
            }
            if (all) {
                ++s.done;
                if(diagnostic) {
                    ++s.done_by[task.rank];
                    s.full_by[task.rank]+=task.bytes[0]+task.bytes[1]+task.bytes[2];
                }
                target[task.layer].ready[task.rank].store(true);
            }
            lock.lock();
            --working;
        }
    }

    // One writer per forecast, one task per rank. Read readiness exactly
    // when the real route becomes available. Never wait for a speculative read.
    void consume(int il, const int* ids, int stride, int m, const unsigned* omit) {
        if (il != layers || m != rows || il >= 40)
            throw std::logic_error("DS41 ahead routing shape");
        ++layers;
        const auto& f = target[il];
        const bool ready[2] = {f.ready[0].load(), f.ready[1].load()};
        deadline.store(il);
        if (il < depth) return;
        std::array<bool, 384> seen{};
        for (int r = 0; r < m; ++r) for (int k = 0; k < 6; ++k) {
            if (omit && (omit[r] & (1u << k))) continue;
            const int id = ids[r * stride + k];
            if (id < 0 || id >= 384) throw std::logic_error("DS41 ahead target ID");
            if (seen[id]) continue;
            seen[id] = true;
            ++needed;
            overlap += f.scores[id] > 0;
            for (int i = 0; i < readers; ++i)
                if (f.chosen[i] == id) {
                    ++matched; early += ready[i];
                    if(diagnostic){++hit[i];timely[i]+=ready[i];}
                }
        }
        if(diagnostic && omit) {
            for(int i=0;i<readers;++i) {
                int id=f.chosen[i];
                if(id<0 || seen[id])continue;
                bool routed=false;
                for(int r=0;r<m;++r)for(int k=0;k<6;++k)routed|=ids[r*stride+k]==id;
                filtered[i]+=routed;
            }
        }
    }

    void offer(const Layer& next, int il, const Dsv41Memory& memory) {
        if(stop)return;
        auto& f = target[il];
        int pick[2] = {-1,-1};
        for (int id = 0; id < 384; ++id) {
            if (!(f.scores[id] > 0.f)) continue;
            ++selections;
            const auto it = memory.state.find(next.exp_gate + size_t(id) * next.gu_stride);
            if (it != memory.state.end()) {
                const auto& prior = it->second;
                if (prior.dropped < 0 || (memory.forecast && prior.device)) { ++hot; continue; }
                // Tilt the existing two-layer router prediction towards
                // recurring misses. Never increase the speculative I/O cap.
                if (memory.forecast)
                    f.scores[id] *= 1.f + .25f * std::min(4.f, memory.demand(prior));
            }
            if (pick[0] < 0 || f.scores[id] > f.scores[pick[0]]) {
                pick[1] = pick[0];
                pick[0] = id;
            } else if (pick[1] < 0 || f.scores[id] > f.scores[pick[1]]) {
                pick[1] = id;
            }
        }
        const int count = pick[0] < 0 ? 0 : (picks == 2 && pick[1] >= 0 ? 2 : 1);
        no_pick += picks - count;
        if (!count) return;
#ifdef _WIN32
        MEMORYSTATUSEX avail{};
        avail.dwLength = sizeof(avail);
        if (!GlobalMemoryStatusEx(&avail) || avail.ullAvailPhys < ds41_budget::active.ahead()) {
#else
        // Honour the same cgroup and operator limits as the seed worker.
        const auto avail = strata::core::available_host_bytes();
        if (!avail || *avail < ds41_budget::active.ahead()) {
#endif
            pressure += count;
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            for (int i = 0; i < count; ++i) {
                if (queued >= readers || (readers == 1 && working)) { ++busy; continue; }
                const size_t e = size_t(pick[i]);
                queue[(head + queued) % 2] =
                    {il, i, {next.exp_gate + e * next.gu_stride, next.exp_up + e * next.u_stride,
                             next.exp_down + e * next.d_bytes}, {next.gu_bytes, next.u_bytes, next.d_bytes}};
#ifdef STRATA_DS41_WIN_AHEAD
                if(Rd11Touches::policy()>=2)Rd11Touches::get(owner).touch(il,pick[i]);
#endif
                f.chosen[i] = pick[i];
                if(diagnostic)++proposed[i];
                ++queued;
                ++offered;
            }
            peak_queue = std::max(peak_queue, queued);
        }
        cv.notify_all();
    }
};
