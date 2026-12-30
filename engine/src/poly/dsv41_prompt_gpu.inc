// Use only complete resident triples. A prompt has its own CPU dispatch
// scope, never a speculative verification window or a cache admission.
const Dsv41Hybrid::Split* Ds41CudaExperts::submit_prompt(const Batch& b) {
    if (running_) throw std::logic_error("DS41 fill while prompt in flight");
    publish_seed();
#ifdef STRATA_DS41_R2_CUDA
    const auto* mem=Dsv41Memory::active;
    if (adaptive_ && adaptive_->owner && mem && mem->owner==adaptive_->owner && mem->phase==0 &&
        mem->request && mem->request!=adaptive_->request && b.groups>0) {
        auto& a=*adaptive_;
        if (a.prompt_request!=mem->request) {
            a.prompt_request=mem->request;
            a.prompt_rows=0;
            a.ready=false;
        }
        size_t id=0;
        for (int u=0;u<b.groups;++u) {
            id=a.ids.at(b.jobs[b.by[b.starts[u]]].gate);
            a.scores.prompt_use(mem->request,id,b.starts[u+1]-b.starts[u]);
        }
        // Count rows once per tile. A one-row remainder alone is not an
        // end marker. Require the full unread PrefillScope and the last layer.
        if (id/384==39) {
            a.prompt_rows+=b.rows;
            a.ready=b.rows==1 && a.prompt_rows==a.owner->prefill_request_tokens();
        }
    }
#endif
    const auto* work=submit_resident(b, nullptr);
#ifdef STRATA_DS41_R2_CUDA
    // A miss has no worker and hence no join. The CPU split is already fixed.
    if (!work && adaptive_ && adaptive_->ready) finish_prompt_cache();
#endif
    return work;
}

// Shared scratch layout, but preserve the verification reduction order.
const Dsv41Hybrid::Split* Ds41CudaExperts::submit_resident(const Batch& b, Dsv41HybridStats* verify) {
    static_assert(Ds41PrefillBatch::routes <= Split::capacity);
    if (running_) throw std::logic_error("overlapping DS41 prompt submissions");
    if (!ceiling_ || !down_only_ || !gu_ ||
        !ordered_type(b.gate_type) || !ordered_type(b.down_type) ||
        !b.input_q8k || !b.down_q8k || !b.quantize || b.groups < 1 ||
        b.groups > Split::capacity || b.rows < 1 || b.rows > Ds41PrefillBatch::rows ||
        !b.gate_bytes || b.gate_bytes > stride_ || !b.down_bytes || b.down_bytes > stride_)
        return nullptr;
    const int n = b.starts[b.groups];
    if (n < b.groups || n > b.rows * Ds41PrefillBatch::used) return nullptr;
    if (!verify && filling_ && filling_->demand) filling_->offer(b,n);

#ifdef STRATA_DS41_R2_CUDA
    // A hit and a miss both count. Save IDs, never borrowed Batch pointers.
    // The accepted prefix is known only after the whole window has returned.
    static const bool swap_on = Dsv41Groups::enabled("STRATA_POLY_DS41_VERIFY_SWAP");
    if (verify && swap_on && prompt_cache_active() && adaptive_->done && seed_count_) {
        auto& a = *adaptive_;
        auto& v = a.swap;
        const auto* mem = Dsv41Memory::active;
        if (mem && mem->owner == a.owner && mem->phase == 1 && mem->request && mem->request == a.request) {
            if (v.request != mem->request) {
                v = {};
                v.request = mem->request;
                v.counts.resize(ds41_budget::max_entries);
                v.pending.reserve(40 * max_routes);
            }
            if (!v.finished) {
                if (!verify->swap_pending) {
                    v.pending.clear();
                    verify->swap_pending = true;
                }
                for (int u = 0; u < b.groups; ++u) {
                    const int start = b.starts[u];
                    const auto it = a.ids.find(b.jobs[b.by[start]].gate);
                    if (it == a.ids.end()) continue;
                    int row = b.rows;
                    for (int k = start; k < b.starts[u+1]; ++k)
                        row = std::min(row, b.jobs[b.by[k]].row);
                    v.pending.push_back({it->second, row});
                }
            }
        }
    }
#endif
    prompt_jobs_.clear();
    split_ = {};
    int groups = 0, routes = 0;
    for (int u = 0; u < b.groups; ++u) {
        const int start = b.starts[u], end = b.starts[u+1];
        const auto& e = b.jobs[b.by[start]];
        const int down = find(e.gate);
        if (down < 0) continue;
        // Packed seed entries, including the mutable tail, are always
        // installed and trimmed as triples. Avoid a second full scan.
        const bool paired = compact_end_ && size_t(down) < seed_count_;
        const size_t first_pair = paired ? size_t(down) : 0;
        const size_t last_pair = paired ? first_pair+1 : resident_.size();
        int pair = -1;
        for (size_t j = first_pair; j < last_pair; ++j) {
            const auto& r = resident_[j];
            if (r.gate == e.gate && r.up == e.up && r.down == e.down && r.bytes == b.gate_bytes) {
                pair = int(j);
                break;
            }
        }
        if (pair < 0) continue;
        for (int k = start; k < end; ++k) {
            const auto& x = b.jobs[b.by[k]];
            if (x.row < 0 || x.row >= b.rows || x.gate_scale != 1.f || x.up_scale != 1.f ||
                x.up != e.up || x.down != e.down) return nullptr;
        }
        split_.on_gpu[u] = split_.gpu_gate[u] = true;
        ++groups;
        routes += end-start;
        // Match CPU products() tile boundaries. The verification kernels
        // normally force scalar order, whereas prompts use grouped IQ2.
        for (int k = start; k < end; k += prompt_tile)
            prompt_jobs_.push_back({u, std::min(prompt_tile, end-k), down, 0, pair, 0., k-start});
    }
    if (verify) {
        auto& s = *verify;
        s.split += int(routes > 0);
        s.groups += groups;
        s.hits += groups;
        s.gu_groups += groups;
        s.joint_hits += groups;
        s.gu_hits += groups;
        s.routes += routes;
        s.hit_routes += routes;
        s.gu_routes += routes;
        s.gu_hit_routes += routes;
        s.joint_routes += routes;
        s.gu_saved += size_t(groups) * 2 * b.gate_bytes;
        s.gu_slots = int(resident_.size());
        s.gu_occupied = int(std::count_if(resident_.begin(), resident_.end(),
                                         [](const Resident& r){ return r.gate != nullptr; }));
    } else {
        std::fprintf(stderr, "DS41_PROMPT_GPU rows=%d groups=%d hits=%d routes=%d offloaded=%d\n",
                     b.rows, b.groups, groups, n, routes);
    }
    if (!routes) return nullptr;
    partial_.resize(size_t(std::max(max_routes,n)) * width);
    split_.output = partial_.data();
    batch_ = b;
    resident_verify_ = verify;
    prompt_running_ = running_ = true;
    worker_.start(launch_);
    return &split_;
}

#ifdef STRATA_DS41_R2_CUDA
// Only the serving thread changes the seeded prefix. Never queue work into
// the next window: adjust_cache() may trim either arena on the next submit.
void Ds41CudaExperts::after_verify(int kept) {
    if (!prompt_cache_active() || running_ || filling_ || !seed_count_ || !ordered_) return;
    auto& a = *adaptive_;
    auto& v = a.swap;
    const auto* mem = Dsv41Memory::active;
    if (v.finished || v.pending.empty() || !mem || mem->owner != a.owner || mem->phase != 1 ||
        mem->request != v.request || a.request != v.request || !a.done) return;

    // A single wide window must not qualify a candidate by itself.
    const auto setting = [](const char* key, long fallback, long low, long high) -> size_t {
        const char* s = std::getenv(key);
        if (!s || !*s) return size_t(fallback);
        char* end = nullptr;
        const auto n = std::strtol(s, &end, 10);
        return !*end && n >= low && n <= high ? size_t(n) : 0;
    };
    static const size_t period = setting("STRATA_POLY_DS41_VERIFY_SWAP_EVERY",32,4,128);
    static const size_t batch = setting("STRATA_POLY_DS41_VERIFY_SWAP_MAX",16,1,32);
    static const size_t cap = setting("STRATA_POLY_DS41_VERIFY_SWAP_TOTAL",512,1,512);
    if (!period || !batch || !cap) {
        v.finished = true;
        std::fprintf(stderr,"DS41_VERIFY_SWAP request=%u copied=0 reason=invalid_config\n",v.request);
        return;
    }
    if (v.windows % period == 0) std::fill(v.counts.begin(), v.counts.end(), 0);
    for (const auto& use : v.pending)
        if (use.first_row >= 0 && use.first_row < kept) ++v.counts[use.id];
    v.pending.clear();
    if (++v.windows % period) return;

    const auto started = SparkClock::now();
    static const bool trace = Dsv41Groups::enabled("STRATA_POLY_DS41_VERIFY_SWAP_TRACE");
    constexpr double budget_ms = 12.;
    const size_t limit = std::min({batch, seed_count_/4, cap-v.copied});
    size_t scanned = 0, copied = 0, bytes = 0, cold = 0, duplicate = 0;
    const auto required = ds41_budget::active.reserve + (64ull<<20);
    uint64_t available = 0;
    const auto report = [&](const char* reason) {
        v.finished = v.copied >= cap;
        std::fprintf(stderr,"DS41_VERIFY_SWAP request=%u window=%u seed=%zu limit=%zu scanned=%zu cold=%zu "
                     "duplicate=%zu copied=%zu total=%zu bytes=%zu available=%llu required=%llu ms=%.3f reason=%s\n",
                     v.request,v.windows,seed_count_,limit,scanned,cold,duplicate,copied,v.copied,bytes,
                     (unsigned long long)available,(unsigned long long)required,spark_elapsed(started),reason);
    };
    if (!ds41_sched.direct) return report("schedule");
    if (!limit || seed_count_ > std::min(resident_.size(),slots_.size())) return report("slots");

    // Prefer the tail of the seed. Never displace a group used this period.
    // Exclude all incumbents from the ranking before taking the top misses.
    std::vector<size_t> victims, ids;
    for (size_t i = seed_count_; i-- > 0;) {
        const auto& r = resident_[i];
        const auto& d = slots_[i];
        const auto id = seed_id(i,*a.prompt_layers);
        if (id == ds41_budget::max_entries) return report("unpaired");
        auto& count = v.counts[id];
        if (i >= compact_end_ && !count && !r.busy && !d.busy && victims.size() < limit)
            victims.push_back(i);
        count = 0;
    }
    if (victims.empty()) return report("slots");
    for (size_t id = 0; id < v.counts.size(); ++id)
        if (v.counts[id] >= 3) ids.push_back(id);
    if (ids.empty()) return report("no_candidates");
    const size_t probes = std::min<size_t>(64, ids.size());
    std::partial_sort(ids.begin(), ids.begin()+probes, ids.end(), [&](size_t x, size_t y) {
        return v.counts[x] != v.counts[y] ? v.counts[x] > v.counts[y] : x < y;
    });
    while (scanned < probes && copied < victims.size()) {
        if (spark_elapsed(started) >= budget_ms) return report("timeout");
        available = Dsv41Memory::cache_available(a.owner->effective_host_avail_bytes().value_or(0));
        if (available < required) return report("ram");
        const auto id = ids[scanned++];
        const auto& l = (*a.prompt_layers)[id/384];
        const auto e = id%384;
        const auto* gate = l.exp_gate + e*l.gu_stride;
        const auto* up = l.exp_up + e*l.u_stride;
        const auto* down = l.exp_down + e*l.d_bytes;
        // A transient down hit or an unpaired GU left by a trim also excludes this ID.
        if (cached_matrix(gate)) {
            ++duplicate;
            continue;
        }
        if (!Dsv41Memory::in_working_set(gate,l.gu_bytes) ||
            !Dsv41Memory::in_working_set(up,l.u_bytes) ||
            !Dsv41Memory::in_working_set(down,l.d_bytes)) {
            ++cold;
            continue;
        }
        if (spark_elapsed(started) >= budget_ms) return report("timeout");
        const auto slot = victims[copied];
        const size_t old = trace ? a.ids.at(slots_[slot].key) : 0;
        upload_triple(slot,l,gate,up,down);
        ++copied;
        ++v.copied;
        bytes += l.gu_bytes + l.u_bytes + l.d_bytes;
        if (trace)
            std::fprintf(stderr,"DS41_VERIFY_MOVE request=%u window=%u slot=%zu old=%zu new=%zu uses=%u\n",
                         v.request,v.windows,slot,old,id,v.counts[id]);
    }
    report(copied == limit ? "limit" : copied == victims.size() ? "slots" : "scanned");
}

// Ordered verifier only. Each route is independent until the existing
// router-order reduction after join. No weight DMA or new device storage.
void Ds41CudaExperts::execute_resident_routes(int capacity) {
    const auto& b = batch_;
    auto& stats = *resident_verify_;
    auto st = compute_.p;
    auto* h = reinterpret_cast<uint8_t*>(hx_);
    auto* d = reinterpret_cast<uint8_t*>(dx_);
    auto& gu = gu_->pairs[0];
    auto& down = moves_[0];
    static_assert(q8k_bytes <= input_bytes && 2 * hidden <= width);
    if (capacity < prompt_tile || capacity > max_routes)
        throw std::logic_error("DS41 resident route capacity");

    // Narrow Q5_K lanes fit only 21 input rows in dx_, but their output
    // and device activation scratch already cover the full 36 routes.
    // Resident verification has no weight uploads: borrow the first pinned
    // weight slot. GU reads gate_ before SwiGLU overwrites it on this stream.
    // Quantized down inputs still go to dx_, disjoint from both projections.
    static const bool quick_gpu = Dsv41Groups::enabled("STRATA_POLY_DS41_QUICK_GPU");
    static_assert(input_bytes <= hidden * sizeof(float) && max_routes * q8k_bytes <= x_bytes);
    auto* gu_input = d;
    if (quick_gpu && b.starts[b.groups] > capacity && device_activation() &&
        stride_ >= size_t(max_routes) * input_bytes) {
        int routes = 0;
        for (const auto& job : prompt_jobs_) routes += job.uses;
        if (routes > capacity) {
            static const bool announced = (std::fprintf(stderr,
                "DS41_QUICK_GPU active=1 old_capacity=%d capacity=%d routes=%d\n",
                capacity, max_routes, routes), true);
            (void)announced;
            capacity = max_routes;
            h = h_;
            gu_input = reinterpret_cast<uint8_t*>(gate_);
        }
    }

    size_t i = 0;
    while (i < prompt_jobs_.size()) {
        Ds41RouteWeights pairs{}, downs{};
        int ids[max_routes];
        int n = 0;
        while (i < prompt_jobs_.size()) {
            const auto& job = prompt_jobs_[i];
            if (n + job.uses > capacity) break;
            for (int k = 0; k < job.uses; ++k, ++n) {
                const int id = b.by[b.starts[job.group] + job.offset + k];
                ids[n] = id;
                pairs.ptr[n] = pair_ptr(job.gu_slot);
                downs.ptr[n] = down_ptr(job.slot);
                std::memcpy(h + n * input_bytes, b.input_q8k + b.jobs[id].row * input_bytes, input_bytes);
            }
            ++i;
        }
        ck(cudaMemcpyAsync(gu_input, h, n * input_bytes, cudaMemcpyHostToDevice, st), "DS41 packed GU input");
        gu.start.record(st);
        if (!ds41_ordered_routes(true, b.gate_type, pairs, gu_input, dout_, n, st))
            throw std::logic_error("DS41 packed GU format");
        gu.done.record(st);
        if (device_activation()) {
            activate_resident(n, d, st);
        } else {
            ck(cudaMemcpyAsync(hout_, dout_, size_t(n) * 2 * hidden * sizeof(float), cudaMemcpyDeviceToHost, st),
               "DS41 packed GU output");
            ck(cudaStreamSynchronize(st), "DS41 packed GU sync");

            // Same scalar host activation as finish_gu(). The previous H2D
            // has completed, so quantize directly into its pinned staging area.
            const auto start = SparkClock::now();
            for (int r = 0; r < n; ++r) {
                float* row = hout_ + r * 2 * hidden;
                for (int j = 0; j < hidden; ++j) {
                    const float g = std::min(row[j], b.limit);
                    const float u = std::clamp(row[j + hidden], -b.limit, b.limit);
                    row[j] = g / (1.f + std::exp(-g)) * u;
                }
                b.quantize(row, h + r * q8k_bytes, hidden);
            }
            stats.gu_activation_ms += spark_elapsed(start);
            ck(cudaMemcpyAsync(d, h, n * q8k_bytes, cudaMemcpyHostToDevice, st), "DS41 packed down input");
        }
        down.start.record(st);
        if (!ds41_ordered_routes(false, b.down_type, downs, d, dout_, n, st))
            throw std::logic_error("DS41 packed down format");
        down.done.record(st);
        ck(cudaMemcpyAsync(hout_, dout_, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToHost, st),
           "DS41 packed output");
        // The last CUDA batch is in flight. Hint only the CPU's matrices
        // while it computes, without delaying any remaining kernel launch.
        if (i == prompt_jobs_.size()) readahead_.issue(b, &split_);
        ck(cudaStreamSynchronize(st), "DS41 packed output sync");
        for (int r = 0; r < n; ++r)
            std::memcpy(split_.output + ids[r] * width, hout_ + r * width, width * sizeof(float));
        const double gu_ms = gu.start.until(gu.done);
        stats.gu_kernel_ms += gu_ms;
        stats.gpu_ms += gu_ms + down.start.until(down.done);
    }
}
#endif

// No CPU-gate barrier or weight DMA. Only the worker touches the projection
// scratch until join. CPU and CUDA write disjoint rows of partial_.
void Ds41CudaExperts::execute_prompt() {
    // With resident Q5_K attention, the lane has the smaller input
    // scratch. Its two-pair staging limit concerns weight uploads only.
    // These are cache hits, so pack by actual activation bytes instead.
    constexpr int narrow_routes = int(x_bytes / input_bytes);
    static_assert(narrow_routes >= prompt_tile && prompt_tile <= max_routes);
    const int capacity = gu_limit_ == max_groups ? max_routes : std::min(max_routes,narrow_routes);
#ifdef STRATA_DS41_R2_CUDA
    // ordered_projection forces IQ2_XXS runs of 5/6 into 4 + remainder,
    // so every verifier dot uses the single-row reduction.
    if (resident_verify_ && ordered_ && batch_.rows <= 6) {
        static const bool batch_resident = Dsv41Groups::enabled("STRATA_POLY_DS41_BATCH_RESIDENT");
        if (batch_resident && std::all_of(prompt_jobs_.begin(), prompt_jobs_.end(),
                [](const Candidate& job) { return job.uses >= 1 && job.uses <= 6; })) {
            static const bool announced = (std::fprintf(stderr,
                "DS41_BATCH_RESIDENT active=1 capacity=%d\n", capacity), true);
            (void)announced;
            return execute_resident_routes(capacity);
        }
    }
#endif
    size_t i = 0;
    while (i < prompt_jobs_.size()) {
        count_ = routes_ = 0;
        while (i < prompt_jobs_.size() && count_ < max_groups) {
            const auto& a = prompt_jobs_[i];
            if (routes_ + a.uses > capacity) break;
            auto& m = moves_[count_];
            m.job = a;
            m.slot = a.slot;
            auto& pair = gu_->pairs[count_];
            pair.move = count_++;
            pair.slot = a.gu_slot;
            pair.resident = true;
            routes_ += a.uses;
            ++i;
        }
        gu_count_ = count_;
        queue_gu();
        if (!device_activation()) {
            finish_gu();
            execute_down();
        }
        if (resident_verify_ && i == prompt_jobs_.size()) readahead_.issue(batch_, &split_);
        return_rows();
        if (resident_verify_) {
            resident_verify_->gu_activation_ms += gu_->activation_ms;
            for (int j = 0; j < count_; ++j) {
                const auto& g = gu_->pairs[j];
                const auto& d = moves_[j];
                const double ms = g.start.until(g.done);
                resident_verify_->gu_kernel_ms += ms;
                resident_verify_->gpu_ms += ms + d.start.until(d.done);
            }
        }
    }
}
