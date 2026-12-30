    // The CUDA stream writes reserved slots only. Keys are published by
    // the inference thread at a layer boundary, never by the copy thread.
    struct SeedWork {
        struct Job {
            const uint8_t *gate, *up, *down;
            uint8_t *pair_dst, *down_dst;
            size_t gu_bytes, down_bytes, slot;
        };
        std::vector<Job> jobs;
        // Demand mode is a bounded single-producer queue. The caller
        // announces only keys from the preceding, already evaluated layer.
        // Entries and their destination slots never change after launch.
        bool demand = false;
        std::unordered_map<const uint8_t*,size_t> wanted;
        std::vector<size_t> order;
        size_t offered = 0;
        std::atomic<size_t> queued{0}, visible{0};
        // The copy thread may decline a job. Keep its input ring separate
        // from order[], the append-only list of completed GPU slots.
        struct RamQueue {
            std::vector<size_t> ring;
            std::vector<std::atomic<bool>> claimed;
            std::atomic<size_t> consumed{0};
            std::vector<uint8_t> missed; // private to the copy thread
            size_t checks = 0, skips = 0, retries = 0, recovered = 0;
            explicit RamQueue(size_t n) : ring(n), claimed(n), missed(n) {}
        };
        std::unique_ptr<RamQueue> ram;
#if defined(_WIN32) || defined(__linux__)
        static bool resident_triple(const Job& j) {
            return Dsv41Memory::in_working_set(j.gate,j.gu_bytes) &&
                   Dsv41Memory::in_working_set(j.up,j.gu_bytes) &&
                   Dsv41Memory::in_working_set(j.down,j.down_bytes);
        }
#endif
        // Idle fills have no background thread. The server calls step()
        // only after DONE and only while its command queue is empty.
        struct Idle {
            std::unique_ptr<Ds41Stream> stream;
            std::vector<uint64_t> uses;
            size_t matrix = 0, offset = 0, bytes = 0;
            unsigned request = 0;
            bool drained = false, resident_only = false;
            size_t scan = 0, skipped = 0;
            uint64_t blocked = 0;
            SparkClock::time_point started;
            double max_ms = 0;
            static constexpr size_t slice = 512u << 10;
        };
        std::unique_ptr<Idle> idle;
        bool step(unsigned request) {
            auto& w = *idle;
            const size_t cursor = visible.load();
            if (request!=w.request) {
                w.request=request;
                w.drained=false;
                w.blocked=0;
                w.bytes=0;
                w.scan=cursor;
                w.skipped=0;
                w.max_ms=0;
                w.started=SparkClock::now();
                // Do not reorder published slots or a partially copied triple.
                const size_t fixed=cursor+size_t(w.matrix!=0 || w.offset!=0);
                std::stable_sort(order.begin()+fixed,order.begin()+offered,[&](size_t x,size_t y) {
                    if (w.uses[x]!=w.uses[y]) return w.uses[x]>w.uses[y];
                    return x<y;
                });
                std::fprintf(stderr,"DS41_IDLE state=start request=%u loaded=%zu target=%zu\n",
                             request,cursor,offered);
            }
            if (w.drained) return false;
            const auto finish = [&](const char* reason) {
                w.drained=true;
                std::fprintf(stderr,"DS41_IDLE state=end request=%u loaded=%zu target=%zu reason=%s "
                             "bytes=%zu skipped=%zu ms=%.3f max_slice_ms=%.3f\n",request,visible.load(),offered,
                             reason,w.bytes,w.skipped,spark_elapsed(w.started),w.max_ms);
                return false;
            };
            if (cursor==offered) return finish("complete");
#if defined(_WIN32) || defined(__linux__)
            if (w.resident_only && !w.matrix && !w.offset) {
                if (w.scan==offered) return finish("filtered");
                const auto& pick=jobs[order[w.scan]];
                if (!resident_triple(pick)) {
                    ++w.scan;
                    ++w.skipped;
                    return true; // service queued requests before scanning the next candidate
                }
            }
#endif
            const auto& job=jobs[order[w.matrix || w.offset ? cursor : w.scan]];
            if (!w.offset) {
                size_t free=0, total=0;
                ck(cudaMemGetInfo(&free,&total),"DS41 idle headroom");
                if (free<vram_floor) return finish("vram");
                const auto avail=strata::core::available_host_bytes();
                if (!avail || *avail<host_floor+2*(2*job.gu_bytes+job.down_bytes)) {
                    const auto now=tick();
                    if (!w.blocked) w.blocked=now;
                    if (now-w.blocked>=2500) return finish("host");
                    return false; // normal server pressure check, then retry
                }
                w.blocked=0;
            }
            // Publish in completion order. Unselected candidates stay
            // in the tail so they can be reconsidered after a later turn.
            if (!w.matrix && !w.offset && cursor!=w.scan)
                std::swap(order[cursor],order[w.scan]);
            const auto t0=SparkClock::now();
            const auto* src=w.matrix==0 ? job.gate : w.matrix==1 ? job.up : job.down;
            auto* dst=w.matrix==2 ? job.down_dst : job.pair_dst+w.matrix*job.gu_bytes;
            const size_t len=w.matrix==2 ? job.down_bytes : job.gu_bytes;
            const size_t n=std::min(Idle::slice,len-w.offset);
            std::memcpy(scratch,src+w.offset,n);
            ck(cudaMemcpyAsync(dst+w.offset,scratch,n,cudaMemcpyHostToDevice,w.stream->p),"DS41 idle upload");
            ck(cudaStreamSynchronize(w.stream->p),"DS41 idle visibility");
            w.max_ms=std::max(w.max_ms,spark_elapsed(t0));
            w.bytes+=n;
            w.offset+=n;
            if (w.offset==len) {
                w.offset=0;
                if (++w.matrix==3) {
                    w.matrix=0;
                    ++w.scan;
                    visible.store(cursor+1,std::memory_order_release);
                    if (cursor==7)
                        std::fprintf(stderr,"DS41_IDLE state=progress request=%u loaded=8 target=%zu\n",
                                     request,offered);
                    if (cursor+1==offered) return finish("complete");
                }
            }
            return true;
        }
        size_t index(size_t n) const { return demand ? order[n] : n; }
        void offer(const Batch& b, int n) {
            if (idle) {
                // Capture demand only. Weight bytes are never read here.
                for (int j=0; j<n; ++j) {
                    const auto it=wanted.find(b.jobs[j].gate);
                    if (it!=wanted.end() && idle->uses[it->second]++==0)
                        order[offered++]=it->second;
                }
                return;
            }
            if (offered!=queued.load(std::memory_order_relaxed)) {
                queued.store(offered,std::memory_order_release);
                queued.notify_one();
            }
            for (int j=0; j<n; ++j) {
                const auto it=wanted.find(b.jobs[j].gate);
                if (it==wanted.end()) continue;
                if (ram) {
                    const size_t id=it->second;
                    // At most one outstanding copy per slot. Only another
                    // real route after a failed probe can request it again.
                    if (ram->claimed[id].load(std::memory_order_acquire)) continue;
                    if (offered-ram->consumed.load(std::memory_order_acquire)>=ram->ring.size()) break;
                    ram->claimed[id].store(true,std::memory_order_relaxed);
                    ram->ring[offered++ % ram->ring.size()]=id;
                } else {
                    order[offered++]=it->second;
                    wanted.erase(it);
                }
            }
        }
        std::atomic<bool> stop{false}, finished{false};
        std::atomic<uint64_t> last_use{0};
        std::thread thread;
        std::exception_ptr failure;
        size_t published = 0, stride = 0, vram_floor = 0;
        uint64_t host_floor = 0;
        bool triples = false;
        int device = -1;
        uint8_t* scratch = nullptr;

        static uint64_t tick() {
            return uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
        }
        void cancel() noexcept {
            stop.store(true);
            // The retryable queue can pass jobs.size() many times.
            queued.store(size_t(-1));
            queued.notify_one();
            if (thread.joinable()) thread.join();
        }
        ~SeedWork() {
            cancel();
            if (scratch) cudaFreeHost(scratch);
        }
        void run() noexcept {
            const auto t0 = SparkClock::now();
            size_t bytes = 0, pauses = 0, active = 0;
            const char* reason = "complete";
            bool pressure = false;
            try {
                ck(cudaSetDevice(device), "DS41 fill device");
                Ds41Stream stream;
                struct SyncOnExit {
                    cudaStream_t stream;
                    ~SyncOnExit() { cudaStreamSynchronize(stream); }
                } sync{stream.p};
                uint64_t blocked = 0;
                size_t completed=0;
                for (size_t cursor=0; completed<jobs.size(); ++cursor) {
                    if (demand) {
                        auto limit=queued.load(std::memory_order_acquire);
                        while (cursor==limit && !stop.load()) {
                            queued.wait(limit);
                            limit=queued.load(std::memory_order_acquire);
                        }
                        if (stop.load() || limit==size_t(-1)) { reason="shutdown"; break; }
                    }
                    const size_t id=ram ? ram->ring[cursor % ram->ring.size()] : index(cursor);
                    if (ram) ram->consumed.store(cursor+1,std::memory_order_release);
                    const auto& job = jobs[id];
                    const size_t amount = job.down_bytes + (triples ? 2*job.gu_bytes : 0);
                    // The foreground owns trimming and all cache metadata.
                    // Give it priority under pressure. No waiting on a miss.
                    while (!stop.load()) {
                        const auto avail = strata::core::available_host_bytes();
                        size_t free = 0, total = 0;
                        ck(cudaMemGetInfo(&free, &total), "DS41 fill headroom");
                        if (free < vram_floor) { reason = "vram"; pressure = true; break; }
                        if (avail && *avail >= host_floor + 2*amount) { blocked = 0; break; }
                        const auto now = tick();
                        if (!blocked) blocked = now;
                        if (now-blocked >= 3000 && now-last_use.load() >= 1500) {
                            reason = "host"; pressure = true; break;
                        }
                        ++pauses;
                        std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    }
                    if (stop.load()) { reason = "cancel"; break; }
                    if (pressure) break;
#if defined(_WIN32) || defined(__linux__)
                    // Probe after a possible headroom wait, immediately before
                    // touching mapped bytes. The working set is a snapshot.
                    if (ram) {
                        ++ram->checks;
                        ram->retries += ram->missed[id];
                        if (!resident_triple(job)) {
                            ++ram->skips;
                            ram->missed[id]=1;
                            ram->claimed[id].store(false,std::memory_order_release);
                            continue;
                        }
                    }
#endif
                    // Stage immutable mappings outside CUDA. A disk fault
                    // must not hold the CUDA context lock or a default stream.
                    auto* down = scratch;
                    if (triples) {
                        std::memcpy(scratch, job.gate, job.gu_bytes);
                        std::memcpy(scratch+job.gu_bytes, job.up, job.gu_bytes);
                        down += 2*stride;
                    }
                    std::memcpy(down, job.down, job.down_bytes);
                    if (stop.load()) { reason = "cancel"; break; }
                    if (triples)
                        ck(cudaMemcpyAsync(job.pair_dst, scratch, 2*job.gu_bytes,
                                           cudaMemcpyHostToDevice, stream.p), "DS41 fill GU");
                    ck(cudaMemcpyAsync(job.down_dst, down, job.down_bytes,
                                       cudaMemcpyHostToDevice, stream.p), "DS41 fill down");
                    ck(cudaStreamSynchronize(stream.p), "DS41 fill visibility");
                    bytes += amount;
                    if (ram) {
                        ram->recovered += ram->missed[id];
                        order[completed]=id;
                    }
                    visible.store(++completed, std::memory_order_release);
                    const auto last = last_use.load();
                    if (last && tick()-last < 200) {
                        ++active;
                        if (triples && !demand) std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    }
                }
            } catch (...) {
                failure = std::current_exception();
                reason = "error";
            }
            if (ram)
                std::fprintf(stderr,"DS41_BG state=ram_end checked=%zu skipped=%zu retries=%zu recovered=%zu\n",
                             ram->checks,ram->skips,ram->retries,ram->recovered);
            std::fprintf(stderr, "DS41_BG state=end reason=%s mode=%s planned=%zu loaded=%zu "
                         "bytes=%zu pauses=%zu concurrent=%zu ms=%.3f\n",
                         reason, triples?"full":"down", jobs.size(), visible.load(),
                         bytes, pauses, active, spark_elapsed(t0));
            finished.store(true, std::memory_order_release);
        }
    };
    std::unique_ptr<SeedWork> filling_;

    void publish_seed(bool retire = false) {
        if (!filling_) return;
        auto& f = *filling_;
        if (retire) {
            f.cancel();
            // The caller may now release the arena. Never resume a
            // suspended idle copy into a retired device pointer.
            if (f.idle) f.finished.store(true,std::memory_order_release);
        }
        const bool ended = f.finished.load(std::memory_order_acquire);
        if (!ended) f.last_use.store(SeedWork::tick());
        const size_t n = f.visible.load(std::memory_order_acquire);
        const size_t old = f.published;
        if (f.idle && n>old) ds41_sched.direct=true;
        for (; f.published<n; ++f.published) {
            const auto& job = f.jobs[f.index(f.published)];
            // A down-only key may have been used in a normal miss slot
            // while its seed was still in flight. This boundary is idle.
            if (!f.triples) {
                const int prior = find(job.gate);
                if (prior>=0 && size_t(prior)>=seed_count_) slots_[prior] = {};
            } else {
                resident_[job.slot] = {job.gate,job.up,job.gu_bytes,clock_,1.,false,job.down};
            }
            slots_[job.slot] = {job.gate,clock_,1,false};
        }
        if (n!=old && (f.demand || old==0 || old/128!=n/128 || ended))
            std::fprintf(stderr, "DS41_BG state=publish loaded=%zu clock=%llu\n",n,(unsigned long long)clock_);
        if (!ended) return;
        if (f.thread.joinable()) f.thread.join();
        if (f.failure) std::rethrow_exception(f.failure);
        // Static jobs occupy a prefix. A demand fill has scattered
        // protected slots, so keep its arena reserved on a short fill.
        seed_count_ = f.demand && n ? f.jobs.size() : n;
        if (!n && f.triples) ds41_sched.direct = ds41_sched.seeded = false;
        // The small pinned tile stays alive until shutdown. Freeing pinned
        // memory here can synchronize unrelated foreground CUDA work.
        completed_fill_ = std::move(filling_);
    }
    std::unique_ptr<SeedWork> completed_fill_;

    void launch_seed(const std::vector<Layer>& layers, int experts,
                     const std::vector<size_t>& rank, size_t count, bool full) {
        if (!count) return;
        auto fill = std::make_unique<SeedWork>();
        fill->stride = stride_;
        fill->device = device_;
        fill->triples = full;
        fill->host_floor = ds41_budget::active.reserve;
        fill->vram_floor = full ? floor_ : ds41_sched.reserve_bytes;
        for (size_t i=0; i<count; ++i) {
            const size_t id=rank[i], e=id%experts;
            const auto& l=layers[id/experts];
            if (!l.moe || l.mixed() || !l.exp_gate || !l.exp_down ||
                !supported(int(l.d_type)) || !l.d_bytes || l.d_bytes>stride_ ||
                (full && (!l.exp_up || !supported(int(l.gu_type)) || !l.gu_bytes ||
                          l.gu_bytes!=l.u_bytes || l.gu_bytes>stride_)))
                throw std::runtime_error("DS41 unsupported fill layout");
            fill->jobs.push_back({l.exp_gate+e*l.gu_stride, full ? l.exp_up+e*l.u_stride : nullptr,
                l.exp_down+e*l.d_bytes, full ? pair_ptr(i) : nullptr, down_ptr(i),
                l.gu_bytes, l.d_bytes, i});
        }
        if (full && Dsv41Groups::enabled("STRATA_POLY_DS41_SEED_DEMAND")) {
            fill->demand=true;
            fill->order.resize(count);
            for (size_t j=0; j<count; ++j) fill->wanted.emplace(fill->jobs[j].gate,j);
            std::fprintf(stderr,"DS41_BG state=demand candidates=%zu\n",count);
        }
        if (Ds41Schedule::idle_only()) {
            if (!full || !fill->demand || count!=fill->wanted.size())
                throw std::invalid_argument("DS41 idle fill needs unique complete expert slots");
            fill->idle=std::make_unique<SeedWork::Idle>();
            fill->idle->stream=std::make_unique<Ds41Stream>();
            fill->idle->uses.resize(count);
            fill->idle->resident_only=Dsv41Groups::enabled("STRATA_POLY_DS41_SEED_RESIDENT");
            std::fprintf(stderr,"DS41_IDLE state=policy resident=%d\n",int(fill->idle->resident_only));
        }
        if (!fill->idle && Dsv41Groups::enabled("STRATA_POLY_DS41_SEED_RESIDENT")) {
#if defined(_WIN32) || defined(__linux__)
            if (!full || !fill->demand || count!=fill->wanted.size())
                throw std::invalid_argument("DS41 RAM filter needs unique complete demand slots");
            fill->ram=std::make_unique<SeedWork::RamQueue>(count);
            std::fprintf(stderr,"DS41_BG state=ram_start candidates=%zu\n",count);
#else
            throw std::invalid_argument("DS41 residency filter needs Windows or Linux");
#endif
        }
        const size_t bytes=fill->idle ? SeedWork::Idle::slice : (full?3:1)*stride_;
        ck(cudaMallocHost(reinterpret_cast<void**>(&fill->scratch), bytes), "DS41 fill tile");
        seed_count_=count;
        if (full) {
            ds41_sched.seeded = ds41_sched.direct = true;
            ceiling_=allocated();
        }
        std::fprintf(stderr,"DS41_BG state=start mode=%s planned=%zu staging=%zu\n",
                     full?"full":"down",count,bytes);
        filling_=std::move(fill);
        if (filling_->idle) {
            std::fprintf(stderr,"DS41_IDLE state=armed candidates=%zu slice=%zu loaded=0\n",count,bytes);
        } else {
            filling_->thread=std::thread([f=filling_.get()] { f->run(); });
        }
    }
