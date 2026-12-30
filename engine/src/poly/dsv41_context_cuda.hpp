// Host-side CUDA adapter for the 1214 Auto profile. Open just the GGUF
// directories here. The loader owns validation and actual weight placement.
#pragma once
#include "dsv41_context.hpp"
#include "runtime.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"
#include "strata/quant/types.hpp"
#include <climits>
#include <cstdio>

namespace strata::poly::ds41_budget {
inline Weights weights(const Shards& model, const Shards& draft) {
    Weights w;
    const bool tied = !model.find("output.weight");
    bool have_down = false;
    model.each([&](const TensorInfo& t) {
        const auto& name = t.name;
        if (name == "per_layer_token_embd.weight" || (!tied && name == "token_embd.weight")) return;
        const uint64_t bytes = model.payload(t);
        if (name.ends_with("_exps.weight")) {
            w.experts += bytes;
            if (name.ends_with("ffn_down_exps.weight")) have_down = true;
            // A single large gate or up can set the stride for the whole
            // arena. Joined GGUF tensors contain two matrices per expert.
            const size_t matrices = name.ends_with("ffn_gate_up_exps.weight") ? 2 * 384 : 384;
            if (!bytes || bytes % matrices)
                throw std::invalid_argument("DS41 invalid expert matrix size in " + name);
            w.slot = std::max<uint64_t>(w.slot, slot_stride(bytes / matrices));
            return;
        }
        // Engine::upload_as converts non-native matrices to BF16 and
        // reserves FP32 expansion space for the largest such projection.
        const bool fp32 = t.shape.size() == 1 || name.find(".hc_") != std::string::npos ||
                          name.ends_with("engram_gate.weight");
        uint64_t resident = bytes;
        if (fp32) resident = t.elements() * sizeof(float);
        else if (t.type != kTypeF32 && (t.type == kTypeBF16 || !strata::kernels::native_mmvq_supported(int(t.type)))) {
            resident = t.elements() * sizeof(uint16_t);
            w.bf16_scratch = std::max<uint64_t>(w.bf16_scratch, 2 * resident);
        }
        w.target += pad(resident) + kTail;
    });
    if (!have_down || !w.slot || !w.target) throw std::invalid_argument("DS41 missing target or routed expert matrices");

    // Match Dsv41Attention::matrix, including both per-matrix padding tails.
    constexpr uint64_t projection = uint64_t(1280) * 32768 / 256 * 176;
    const char* trunk = std::getenv("STRATA_POLY_DS41_TRUNK");
    if ((!trunk || !std::strcmp(trunk, "q5_k")) &&
        kernels::native_mmvq_supported(int(quant::Type::Q5_K))) {
        w.attention_pair = 2 * (projection + kTail);
        for (int il = 0; il < 40 && w.attention_pair; ++il) {
            const auto prefix = "blk." + std::to_string(il) + ".";
            for (auto name : {"attn_q_b.weight", "attn_output_b.weight"}) {
                const auto* t = model.find(prefix + name);
                if (!t || t->type != uint32_t(quant::Type::Q5_K) || model.payload(*t) != projection)
                    w.attention_pair = 0;
            }
        }
    }

    // load_block_drafter: Q4_0 packs BF16 matrices once. Only FC, KV and
    // FP32 parameters stay on the card. MRE also keeps the second head.
    const char* dense = std::getenv("STRATA_POLY_DS41_DENSE");
    const bool mre = dense && !std::strcmp(dense, "mre");
    draft.each([&](const TensorInfo& t) {
        const uint64_t bytes = draft.payload(t);
        if (t.name.ends_with("_exps.weight")) w.draft_experts += bytes;
        else if (t.type == kTypeF32) w.draft += bytes;
        else {
            const uint64_t packed = mre ? bytes : t.elements() / 32 * 18;
            if (t.name == "fc.weight" || t.name.ends_with(".attn_kv.weight") ||
                (mre && t.name == "markov_w2.weight")) w.draft += packed;
            else w.packed_host += packed;
        }
    });
    const auto type = mre ? quant::Type::Q6_K : quant::Type::Q4_0;
    w.draft += quant::row_bytes(int(type), 8 * 1024) * 5120;  // staging projection
    w.draft += 256 * 3 * 5120 * sizeof(float) + MiB;  // tap ring and five-row activations
    return w;
}

inline Plan configure_context(Options& o, int requested, uint64_t floor, uint64_t& available) {
    uint64_t declared = 0;
    Weights w;
    {
        const Shards model(o.model);
        const auto* meta = model.get("deepseek41.context_length");  // first shard only
        if (!meta || !meta->is_num() || meta->type == MetaType::F32 || meta->type == MetaType::F64 ||
            meta->type == MetaType::BOOL || meta->u > INT64_MAX)
            throw std::invalid_argument("DS41 missing or invalid deepseek41.context_length in the first GGUF");
        declared = meta->u;
        const char* draft = std::getenv("STRATA_POLY_DS41_DSPARK");
        if (!draft || !*draft) throw std::invalid_argument("DS41 needs --ds41-draft PATH");
        w = weights(model, Shards(draft));
    }

    int device = -1;
    size_t free = 0, total = 0;
    if (cudaGetDevice(&device) != cudaSuccess || cudaMemGetInfo(&free, &total) != cudaSuccess)
        throw std::runtime_error("DS41 cannot read free VRAM on the selected CUDA device");
    Capacity cap;
    cap.vram = free;
    cap.reserve = uint64_t(std::max(1024, o.vram_reserve_mib)) * MiB;
    cap.floor = floor;
    cap.expert_mib = o.ram_experts_mib;
    cap.device_prefix = Dsv41Groups::enabled("STRATA_POLY_DS41_DEVICE_PREFIX");
    cap.ram = Dsv41Memory::cache_available(strata::core::available_host_bytes().value_or(0));
    if (o.host_budget_bytes) cap.ram = std::min(cap.ram, o.host_budget_bytes);
    available = cap.ram;
#ifdef _WIN32
    cudaDeviceProp prop{};
    uint64_t budget = 0, usage = 0;
    std::string why;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess)
        throw std::runtime_error("DS41 cannot identify selected CUDA adapter for DXGI");
    if (prop.luidDeviceNodeMask && strata::platform::gpu_local_memory_budget(prop.luid, budget, usage, why)) {
        const uint64_t delta = cap.clamp_local(budget, usage);
        if (cap.reserve / MiB + delta > INT_MAX) throw std::invalid_argument("DS41 VRAM reserve too large");
        o.vram_reserve_mib = int(cap.reserve / MiB + delta);
        std::fprintf(stderr, "DS41_DXGI budget=%llu usage=%llu bytes cuda_reserve_mib=%d\n",
                     (unsigned long long)budget, (unsigned long long)usage, o.vram_reserve_mib);
    }
#endif
    const auto mb = [](uint64_t bytes) { return static_cast<unsigned long long>(bytes / MiB); };
    std::fprintf(stderr, "DS41_CONTEXT_BUDGET device=%d ram=%llu cuda_free=%llu usable_vram=%llu reserve=%llu "
                 "target=%llu draft=%llu bf16_scratch=%llu packed_host=%llu MiB\n",
                 device, mb(cap.ram), mb(free), mb(cap.vram), mb(cap.reserve),
                 mb(w.target), mb(w.draft), mb(w.bf16_scratch), mb(w.packed_host));
    const char* stream = std::getenv("STRATA_POLY_DS41_ATTN_STREAM");
    const int forced = !stream ? -1 : !std::strcmp(stream, "12") ? 12 : !std::strcmp(stream, "1") ? 40 : 0;
    const auto c = place_context(requested, declared, w, cap, forced);
    o.max_context = c.tokens;
    const int pairs = c.memory.staged_attention;
    std::fprintf(stderr, "DS41_CONTEXT_ATTN staged_layers=%d pinned_mib=%llu vram_saved_mib=%llu\n",
                 pairs, mb(pairs * w.attention_pair), mb(std::max(0, pairs - 2) * w.attention_pair));
    std::fprintf(stderr, "DS41_CONTEXT mode=%s gguf=%llu limit=%d selected=%d context_ram=%llu context_vram=%llu "
                 "transition=%llu candidates=%llu draft_pages=%llu cache_room=%llu MiB\n",
                 requested ? "manual" : "auto", static_cast<unsigned long long>(declared), context_limit(declared),
                 c.tokens, mb(c.host), mb(c.device), mb(c.transition), mb(c.candidates), mb(c.draft_pages), mb(c.cache));
    return c.memory;
}
}  // namespace strata::poly::ds41_budget
