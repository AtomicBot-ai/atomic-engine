// Use only complete resident triples. A prompt has its own CPU dispatch
// scope, never a speculative verification window or a cache admission.
const Dsv41Hybrid::Split* Ds41CudaExperts::submit_prompt(const Batch& b) {
    if (running_) throw std::logic_error("DS41 fill while prompt in flight");
    publish_seed();
    return submit_resident(b, nullptr);
}

// Shared scratch layout, but preserve the verification reduction order.
const Dsv41Hybrid::Split* Ds41CudaExperts::submit_resident(const Batch& b, Dsv41HybridStats* verify) {
    static_assert(Ds41PrefillBatch::routes <= Split::capacity);
    if (running_) throw std::logic_error("overlapping DS41 prompt submissions");
    const auto supported_dot = [](int type) { return type == 16 || type == 17 || type == 29; };
    if (!ceiling_ || !down_only_ || !gu_ ||
        !supported_dot(b.gate_type) || !supported_dot(b.down_type) ||
        !b.input_q8k || !b.down_q8k || !b.quantize || b.groups < 1 ||
        b.groups > Split::capacity || b.rows < 1 || b.rows > Ds41PrefillBatch::rows ||
        !b.gate_bytes || b.gate_bytes > stride_ || !b.down_bytes || b.down_bytes > stride_)
        return nullptr;
    const int n = b.starts[b.groups];
    if (n < b.groups || n > b.rows * Ds41PrefillBatch::used) return nullptr;
    if (!verify && filling_ && filling_->demand) filling_->offer(b,n);

    prompt_jobs_.clear();
    split_ = {};
    int groups = 0, routes = 0;
    for (int u = 0; u < b.groups; ++u) {
        const int start = b.starts[u], end = b.starts[u+1];
        const auto& e = b.jobs[b.by[start]];
        const int down = find(e.gate);
        if (down < 0) continue;
        int pair = -1;
        for (size_t j = 0; j < resident_.size(); ++j) {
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

// No CPU-gate barrier or weight DMA. Only the worker touches the projection
// scratch until join. CPU and CUDA write disjoint rows of partial_.
void Ds41CudaExperts::execute_prompt() {
    // With resident Q5_K attention, the lane has the smaller input
    // scratch. Its two-pair staging limit concerns weight uploads only.
    // These are cache hits, so pack by actual activation bytes instead.
    constexpr int narrow_routes = int(x_bytes / input_bytes);
    static_assert(narrow_routes >= prompt_tile && prompt_tile <= max_routes);
    const int capacity = gu_limit_ == max_groups ? max_routes : std::min(max_routes,narrow_routes);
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
        if (!resident_verify_ || !Ds41Schedule::enabled()) {
            finish_gu();
            execute_down();
        }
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
