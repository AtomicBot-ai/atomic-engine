// The private executor expands each set of eight producers before any
// consumer. Keep all graph nodes for Vulkan range tracking and issue their
// products together at the first producer. Leases pin every device address.
static bool android_route_dispatch(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    if (!ctx->android_rows) { return false; }
    for (unsigned group = 0; group < 3; ++group) {
        auto rows = ctx->android_rows + group * 8;
        if (std::find(rows, rows + 8, dst) == rows + 8) { continue; }
        if (ctx->android_done & (1u << group)) { return true; }
        if (dst != rows[0] || ctx->num_additional_fused_ops) { return false; }
        const auto type = dst->src[0]->type;
        auto & pipelines = ctx->device->android_routes[type];
        if (!pipelines[0]) { return false; }
        const uint32_t k = dst->src[0]->ne[0], m = dst->ne[0];
        const uint32_t stride = group == 2 ? k : 0;
        android_route_constants pc{k, m, stride, m, 0, 0, {}};
        auto input = ggml_vk_tensor_subbuffer(ctx, dst->src[1]);
        auto output = ggml_vk_tensor_subbuffer(ctx, dst);
        for (unsigned i = 0; i < 8; ++i) {
            auto * row = rows[i];
            if (row->src[0]->type != type || !ggml_is_contiguous(row->src[0]) ||
                    row->src[0]->ne[0] != k || row->ne[0] != m) { return false; }
            const auto a = ggml_vk_tensor_subbuffer(ctx, row->src[0]);
            const auto b = ggml_vk_tensor_subbuffer(ctx, row->src[1]);
            const auto d = ggml_vk_tensor_subbuffer(ctx, row);
            if (!a.buffer->bda_addr || b.buffer != input.buffer || d.buffer != output.buffer ||
                    b.offset != input.offset + i * stride * sizeof(float) ||
                    d.offset != output.offset + i * m * sizeof(float)) { return false; }
            const uint64_t address = a.buffer->bda_addr + a.offset;
            if (address % 4 || address >> 48) { return false; }
            pc.addresses[3*i] = uint32_t(address);
            pc.addresses[3*i+2] = uint32_t(address >> 32);
        }
        // Mixed quant types retain separate projections.
        if (group == 0 && pipelines[1] && ctx->android_activation) {
            bool pair = true;
            for (unsigned i = 0; i < 8; ++i) {
                const auto * gate = rows[8+i]->src[0];
                if (gate->type != type || gate->ne[0] != k || gate->ne[1] != m ||
                        !ggml_is_contiguous(gate) || rows[8+i]->src[1] != dst->src[1]) { pair = false; break; }
                const auto a = ggml_vk_tensor_subbuffer(ctx, gate);
                const uint64_t address = a.buffer->bda_addr + a.offset;
                if (!a.buffer->bda_addr || address % 4 || address >> 48) { pair = false; break; }
                pc.addresses[3*i+1] = uint32_t(address);
                pc.addresses[3*i+2] |= uint32_t(address >> 32) << 16;
            }
            if (pair) {
                pc.pair = 1;
                pc.flags = ctx->android_check;
                output = ggml_vk_tensor_subbuffer(ctx, ctx->android_activation);
                ctx->android_done |= 2u | 8u;
            }
        }
        auto & pipeline = pipelines[pc.pair];
        input.size = (k + 7 * stride) * sizeof(float);
        output.size = 8 * m * sizeof(float);
        ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
        // The existing CPU check samples route zero. Expose both products
        // from the actual paired shader on that first invocation only.
        auto up = pc.flags ? ggml_vk_tensor_subbuffer(ctx, rows[0]) : output;
        auto gate = pc.flags ? ggml_vk_tensor_subbuffer(ctx, rows[8]) : output;
        ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, {input, input, output, up, gate}, pc, {m, 8, 1});
        ctx->android_done |= 1u << group;
        return true;
    }
    return false;
}

static ggml_status android_route_graph(ggml_backend_t backend, ggml_cgraph * graph,
                                       ggml_tensor * const * rows, ggml_tensor * activation, bool check, uint64_t * count) {
    auto * ctx = static_cast<ggml_backend_vk_context *>(backend->context);
    struct clear {
        ggml_backend_vk_context * ctx;
        bool previous = android_register_routes;
        ~clear() {
            android_register_routes = previous;
            ctx->android_rows = nullptr;
            ctx->android_activation = nullptr;
            ctx->android_dispatches = nullptr;
        }
    } guard{ctx};
    android_register_routes = true;
    if (!ctx->android_registered) {
        ggml_vk_load_shaders(ctx->device);
        ctx->android_registered = true;
    }
    ctx->android_started = ctx->android_finished = false;
    if (count && !ctx->android_clock && !ctx->android_mask) {
        const auto queues = ctx->device->physical_device.getQueueFamilyProperties();
        const auto bits = queues[ctx->device->compute_queue->queue_family_index].timestampValidBits;
        ctx->android_mask = bits ? UINT64_MAX >> (64 - bits) : 1;
        if (bits) {
            vk::QueryPoolCreateInfo info{};
            info.queryType = vk::QueryType::eTimestamp;
            info.queryCount = 2;
            try { ctx->android_clock = ctx->device->device.createQueryPool(info); }
            catch (const std::exception &) { /* Timing is optional. */ }
        }
    }
    ctx->android_activation = activation;
    ctx->android_check = check;
    ctx->android_rows = rows;
    ctx->android_done = 0;
    ctx->android_dispatches = count;
    return ggml_backend_graph_compute_async(backend, graph);
}

// Read only after the executor's existing synchronization. Never add a
// fence or wait for an unavailable timestamp in the measurement path.
static uint64_t android_route_time(ggml_backend_t backend) {
    auto * ctx = static_cast<ggml_backend_vk_context *>(backend->context);
    if (!ctx->android_finished) { return 0; }
    uint64_t ticks[2];
    const auto status = ctx->device->device.getQueryPoolResults(ctx->android_clock, 0, 2, sizeof(ticks),
        ticks, sizeof(uint64_t), vk::QueryResultFlagBits::e64);
    if (status != vk::Result::eSuccess) { return 0; }
    return uint64_t(((ticks[1] - ticks[0]) & ctx->android_mask) * double(ctx->device->properties.limits.timestampPeriod));
}
