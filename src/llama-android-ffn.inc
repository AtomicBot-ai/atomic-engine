// Included inside llama_expert_executor::impl by the Android reference build.
// The outer CPU graph still owns routing, weighting and reduction.
struct android_ffn {
    const projection * up;
    const projection * gate;
    const projection * down;
};

size_t android_fallback_offset = 0;
bool android_checked_ffn[GGML_TYPE_COUNT] {};

// A budget shrink can make it impossible to pin all three projections.
// Use the ordinary streamed projections and the admitted host tail in that case.
void android_separate(const android_ffn & f, ggml_tensor * dst) {
    auto intermediate = *dst;
    intermediate.ne[0] = f.up->output;
    for (int i = 1; i < 4; ++i) {
        intermediate.nb[i] = intermediate.nb[i-1] * intermediate.ne[i-1];
    }
    float * up = host.get() + android_fallback_offset;
    const size_t count = ggml_nelements(&intermediate);
    float * gate = up + count;
    intermediate.data = up;
    compute(*f.up, &intermediate);
    intermediate.data = gate;
    compute(*f.gate, &intermediate);
    for (size_t i = 0; i < count; ++i) {
        gate[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
    }
    auto output = *dst;
    output.src[0] = &intermediate;
    compute(*f.down, &output);
}

void android_decode(const android_ffn & f, ggml_tensor * dst) {
    constexpr size_t routes = 8;
    const auto memory = budget->snapshot(llama_memory_domain::host);
    const size_t fixed = memory.used() - store->storage_bytes();
    if (memory.applied < fixed + max_expert_payload + 3 * routes * max_expert_allocation) {
        android_separate(f, dst);
        return;
    }
    llama_expert_timer total(profile ? &profile->projection_ns : nullptr);
    llama_allocation_scope explicit_admission;
    const auto * ids = dst->src[1];
    const auto * x = static_cast<const float *>(dst->src[0]->data);
    std::array<int64_t, routes> index;
    for (size_t i = 0; i < routes; ++i) {
        index[i] = id_at(ids, i, 0);
        if (index[i] < 0 || index[i] >= f.up->experts) { throw std::runtime_error("Invalid Android expert ID"); }
    }
    std::array<llama_expert_store::lease, routes> up, gate, down;
    llama_expert_timer phase(profile ? &profile->acquire_ns : nullptr);
    // All three sets of routes are known. Give storage the full layer of
    // demand misses before waiting on the first projection.
    llama_expert_timer advice(profile ? &profile->android_advice_ns : nullptr);
    if (overlap) {
        const projection * weights[] = {f.up, f.gate, f.down};
        // Only issue hints here. Demand still validates files and admits leases
        // in route order. No exception may escape an OpenMP region.
#pragma omp parallel for num_threads(4) schedule(dynamic, 1)
        for (int i = 0; i < 24; ++i) {
            try { store->advise_expert(weights[i / routes]->name, index[i % routes]); }
            catch (...) { /* Optional hint. Demand reports any persistent error. */ }
        }
    } else {
        for (auto * p : {f.up, f.gate, f.down}) {
            for (auto id : index) { store->advise_expert(p->name, id); }
        }
    }
    advice.next(nullptr);
    auto load = [&](const projection & p, auto & leases) {
        store->acquire_many(p.name, index.data(), routes, leases.data());
    };
    load(*f.up, up);
    load(*f.gate, gate);
    load(*f.down, down);
    phase.next(profile ? &profile->graph_setup_ns : nullptr);
    ggml_reset(ctx.get());
    auto * graph = ggml_new_graph_custom(ctx.get(), 128, false);
    const auto type = down[0].tensor()->type;
    const bool check = !android_checked_ffn[type];
    auto * base = static_cast<char *>(ggml_backend_buffer_get_base(buffer.get()));
    const auto buft = ggml_backend_buffer_get_type(buffer.get());
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    size_t cursor = 0;
    auto bind = [&](ggml_tensor * t) {
        const size_t bytes = ggml_backend_buft_get_alloc_size(buft, t);
        if (cursor > ids_offset || bytes > ids_offset - cursor ||
                ggml_backend_tensor_alloc(buffer.get(), t, base + cursor) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Android FFN exceeds admitted workspace");
        }
        cursor += (bytes + alignment - 1) / alignment * alignment;
        return t;
    };
    auto * input = bind(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, f.up->input, 1));
    std::array<ggml_tensor *, routes> u, g, act, out;
    auto add = [&](ggml_tensor * t) {
        bind(t);
        if (!ggml_backend_supports_op(backend.get(), t)) { return false; }
        ggml_build_forward_expand(graph, t);
        return true;
    };
    bool supported = true;
    const size_t row = f.up->output * sizeof(float);
    if (overlap && row % alignment == 0) {
        // Expand all producers first. The two dense aliases cover exactly their
        // output ranges, so Vulkan tracks the write/read hazards by buffer offset.
        auto project = [&](auto & weights, auto & rows) {
            auto * matrix = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, f.up->output, routes);
            const size_t start = cursor;
            for (size_t i = 0; i < routes; ++i) {
                rows[i] = ggml_mul_mat(ctx.get(), weights[i].tensor(), input);
                if (!add(rows[i]) || cursor != start + (i + 1) * row) { supported = false; return matrix; }
            }
            supported = ggml_backend_tensor_alloc(buffer.get(), matrix, base + start) == GGML_STATUS_SUCCESS;
            return matrix;
        };
        auto * ups = project(up, u);
        auto * gates = supported ? project(gate, g) : nullptr;
        if (supported) {
            auto * values = ggml_swiglu_split(ctx.get(), gates, ups);
            supported = add(values);
            for (size_t i = 0; i < routes && supported; ++i) {
                act[i] = ggml_view_1d(ctx.get(), values, f.up->output, i * row);
                supported = ggml_backend_view_init(act[i]) == GGML_STATUS_SUCCESS;
            }
            if (supported && profile) { ++profile->android_grouped; }
        }
    } else {
        for (size_t i = 0; i < routes && supported; ++i) {
            supported = add(u[i] = ggml_mul_mat(ctx.get(), up[i].tensor(), input)) &&
                        add(g[i] = ggml_mul_mat(ctx.get(), gate[i].tensor(), input));
        }
        for (size_t i = 0; i < routes && supported; ++i) {
            supported = add(act[i] = ggml_swiglu_split(ctx.get(), g[i], u[i]));
        }
    }
    const size_t first = cursor;
    for (size_t i = 0; i < routes && supported; ++i) {
        supported = add(out[i] = ggml_mul_mat(ctx.get(), down[i].tensor(), act[i]));
    }
    if (!supported) {
        ggml_reset(ctx.get());
        up = {}; gate = {}; down = {};
        phase.next(nullptr);
        total.next(nullptr);
        android_separate(f, dst);
        return;
    }
    if (check) {
        ggml_set_output(u[0]);
        ggml_set_output(g[0]);
        ggml_set_output(act[0]);
    }
    // Results are consecutive in route order. One read preserves Vulkan's
    // host visibility barrier, including any alignment gaps between rows.
    const size_t span = cursor - first;
    GGML_ASSERT(span <= check_offset * sizeof(float));
    auto * range = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, span / sizeof(float));
    if (ggml_backend_tensor_alloc(buffer.get(), range, base + first) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("Cannot bind Android FFN output range");
    }
    phase.next(profile ? &profile->input_ns : nullptr);
    ggml_backend_tensor_set(input, x, 0, ggml_nbytes(input));
    phase.next(profile ? &profile->submit_ns : nullptr);
    llama_expert_timer compute_time(profile ? &profile->compute_ns : nullptr);
    ggml_status status;
    try {
        if (route_graph && row % alignment == 0) {
            std::array<ggml_tensor *, 24> rows;
            std::copy(u.begin(), u.end(), rows.begin());
            std::copy(g.begin(), g.end(), rows.begin() + routes);
            std::copy(out.begin(), out.end(), rows.begin() + 2 * routes);
            status = route_graph(backend.get(), graph, rows.data(), act[0]->view_src, check,
                                 profile ? &profile->android_dispatches : nullptr);
        } else {
            status = ggml_backend_graph_compute_async(backend.get(), graph);
        }
    } catch (...) {
        // A driver can fail after submitting a prefix. Drain it before
        // unwinding the leases that keep every weight buffer alive.
        ggml_backend_synchronize(backend.get());
        throw;
    }
    phase.next(profile ? &profile->wait_ns : nullptr);
    ggml_backend_synchronize(backend.get());
    compute_time.next(nullptr);
    if (status != GGML_STATUS_SUCCESS) { throw std::runtime_error("Android Vulkan FFN failed"); }
    if (profile && route_graph && route_time && row % alignment == 0) {
        const uint64_t ns = route_time(backend.get());
        profile->gpu_command_ns += ns;
        profile->gpu_timed_submissions += ns != 0;
    }
    phase.next(profile ? &profile->readback_ns : nullptr);
    ggml_backend_tensor_get(range, host.get(), 0, span);
    if (check) {
        float * a = host.get() + android_fallback_offset;
        float * b = a + f.up->output;
        float * c = b + f.up->output;
        ggml_backend_tensor_get(u[0], a, 0, ggml_nbytes(u[0]));
        ggml_backend_tensor_get(g[0], b, 0, ggml_nbytes(g[0]));
        ggml_backend_tensor_get(act[0], c, 0, ggml_nbytes(act[0]));
        check_projection(u[0], x, a, true);
        check_projection(g[0], x, b, true);
        for (int64_t j = 0; j < f.up->output; ++j) {
            const float ref = b[j] / (1.0f + std::exp(-b[j])) * a[j];
            if (!std::isfinite(c[j]) || std::abs(c[j] - ref) > 1e-5f * (1 + std::abs(ref))) {
                throw std::runtime_error("Vulkan SwiGLU differs from CPU. Select CPU.");
            }
        }
        check_projection(out[0], c, host.get(), true);
        android_checked_ffn[type] = true;
    }
    phase.next(profile ? &profile->scatter_ns : nullptr);
    for (size_t i = 0; i < routes; ++i) {
        const size_t offset = uintptr_t(out[i]->data) - uintptr_t(base) - first;
        GGML_ASSERT(offset <= span && ggml_nbytes(out[i]) <= span - offset);
        std::memcpy(static_cast<char *>(dst->data) + i * dst->nb[1],
                    reinterpret_cast<char *>(host.get()) + offset, ggml_nbytes(out[i]));
    }
    ggml_reset(ctx.get());
    n_projections += 3;
    n_matmuls += 3 * routes;
    ++n_submissions;
}

static void android_callback(ggml_tensor * dst, int ith, int, void * userdata) noexcept {
    if (ith != 0) { return; }
    auto & owner = *static_cast<impl *>(userdata);
    if (!owner.failed.load()) {
        android_ffn f;
        std::memcpy(&f, reinterpret_cast<const char *>(dst->op_params) + sizeof(ggml_custom_op_params), sizeof(f));
        try { owner.android_decode(f, dst); return; }
        catch (const std::exception & e) { std::snprintf(owner.failure, sizeof(owner.failure), "%s", e.what()); }
        catch (...) { std::snprintf(owner.failure, sizeof(owner.failure), "Android expert execution failed"); }
        owner.failed.store(true);
    }
    std::memset(dst->data, 0, ggml_nbytes(dst));
}

// The join retains both inputs and the output in the CPU graph allocator.
struct worker {
    std::mutex mutex;
    std::condition_variable ready;
    ggml_tensor * job = nullptr;
    bool stop = false;
    std::thread thread;

    explicit worker(impl * owner) : thread([this, owner] {
#ifdef __ANDROID__
        kmp_set_blocktime(0);
#endif
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            ready.wait(lock, [&] { return job || stop; });
            if (!job) { return; }
            auto * dst = job;
            lock.unlock();
            android_callback(dst, 0, 1, owner);
            lock.lock();
            job = nullptr;
            ready.notify_all();
        }
    }) {}

    void drain() {
        std::unique_lock<std::mutex> lock(mutex);
        ready.wait(lock, [&] { return !job; });
    }
    ~worker() {
        { std::lock_guard<std::mutex> lock(mutex); stop = true; }
        ready.notify_all();
        thread.join();
    }
};
uint64_t (*route_time)(ggml_backend_t) = nullptr;
ggml_status (*route_graph)(ggml_backend_t, ggml_cgraph *, ggml_tensor * const *, ggml_tensor *, bool, uint64_t *) = nullptr;
std::unique_ptr<worker> overlap;
~impl() { overlap.reset(); }

static void launch(ggml_tensor * dst, int ith, int, void * user) {
    if (ith) { return; }
    auto & w = *static_cast<impl *>(user)->overlap;
    std::lock_guard<std::mutex> lock(w.mutex);
    GGML_ASSERT(!w.job);
    w.job = dst;
    w.ready.notify_one();
}
static void join(ggml_tensor * dst, int ith, int, void * user) {
    if (ith) { return; }
    auto & owner = *static_cast<impl *>(user);
    llama_expert_timer wait(owner.profile ? &owner.profile->android_join_ns : nullptr);
    owner.overlap->drain();
    wait.next(nullptr);
    if (owner.profile) { ++owner.profile->android_joins; }
    std::memcpy(dst->data, dst->src[0]->data, ggml_nbytes(dst));
}

ggml_tensor * build_android_decode(ggml_context * context, const ggml_tensor * up, const ggml_tensor * gate,
                                  const ggml_tensor * down, ggml_tensor * input, ggml_tensor * ids) {
    if (!mobile_vk || workspace_groups < 8 || tracing || class_policy || route_observer || early || preview ||
            ids->type != GGML_TYPE_I32 || ids->ne[0] != 8 || ids->ne[1] != 1 ||
            input->type != GGML_TYPE_F32 || input->nb[0] != sizeof(float) || ggml_nelements(input) != input->ne[0] ||
            !projections.count(up) || !projections.count(gate) || !projections.count(down)) { return nullptr; }
    android_ffn f{&projections.at(up), &projections.at(gate), &projections.at(down)};
    if (f.up->on_cpu || f.gate->on_cpu || f.down->on_cpu || f.up->input != input->ne[0] ||
            f.gate->input != f.up->input || f.gate->output != f.up->output || f.down->input != f.up->output ||
            f.up->experts != f.gate->experts || f.up->experts != f.down->experts) { return nullptr; }
    ggml_tensor * args[] = {input, ids};
    auto * result = ggml_custom_4d(context, GGML_TYPE_F32, f.down->output, 8, 1, 1, args, 2, android_callback, 1, this);
    static_assert(sizeof(ggml_custom_op_params) + sizeof(f) <= GGML_MAX_OP_PARAMS);
    std::memcpy(reinterpret_cast<char *>(result->op_params) + sizeof(ggml_custom_op_params), &f, sizeof(f));
    return result;
}
