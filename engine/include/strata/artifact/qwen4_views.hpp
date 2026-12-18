#pragma once

#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata {

// The generic readers expose split views. The Poly CUDA loader can additionally
// use the original GGUF matrices where the model already stores consecutive rows.
enum class Qwen4Fused { none, gdn, hc, all };

// llama.cpp stores these pairs as consecutive output rows. Both GGUF readers
// expose the same byte ranges under the names used by the existing kernels.
// Keep in sync with qwen4_views in terminal/tools/gguf_reader.py.
template<class Tensor, class Size>
void qwen4_views(std::vector<Tensor>& tensors, uint64_t blocks, uint64_t draft,
                 uint64_t hc, uint64_t inner, Size bytes, bool include_draft = false,
                 Qwen4Fused fused = Qwen4Fused::none) {
    if (!blocks || draft >= blocks) throw std::runtime_error("GGUF: invalid qwen4exp.nextn_predict_layers");
    std::vector<Tensor> views;
    std::set<std::string> names;
    auto add = [&](const Tensor& t) {
        if (!names.insert(t.name).second) throw std::runtime_error("GGUF: duplicate tensor " + t.name);
        views.push_back(t);
    };
    for (const auto& t : tensors) {
        if (t.name.compare(0, 4, "blk.") != 0) { add(t); continue; }
        const auto dot = t.name.find('.', 4);
        const auto layer = std::stoull(t.name.substr(4, dot - 4));
        if (layer >= blocks) throw std::runtime_error("GGUF: layer outside block_count: " + t.name);
        if (!include_draft && layer >= blocks - draft) continue;
        const auto prefix = t.name.substr(0, dot + 1);
        const auto key = t.name.substr(dot + 1);
        std::string first, second;
        uint64_t tail = 0;
        Qwen4Fused group = Qwen4Fused::gdn;
        if (key == "attn_qkv_gate.weight") {
            first = "attn_qkv"; second = "attn_gate"; tail = inner;
        } else if (key == "ssm_beta_alpha.weight") {
            first = "ssm_beta"; second = "ssm_alpha";
            if (t.shape.size() == 2 && t.shape[1] % 2 == 0) tail = t.shape[1] / 2;
        } else if (key == "hc_attn_down_inject.weight" || key == "hc_ffn_down_inject.weight") {
            group = Qwen4Fused::hc;
            first = key.substr(0, key.find("_inject")); second = key.substr(0, key.find("down")) + "inject"; tail = hc;
        } else { add(t); continue; }
        if (t.shape.size() != 2 || !tail || tail >= t.shape[1])
            throw std::runtime_error("GGUF: invalid fused shape: " + t.name);
        Tensor a = t, b = t;
        a.name = prefix + first + ".weight";
        b.name = prefix + second + ".weight";
        a.shape[1] -= tail;
        b.shape[1] = tail;
        const uint64_t size = bytes(t), cut = bytes(a);
        if (!cut || cut >= size || bytes(b) != size - cut || t.offset > (std::numeric_limits<uint64_t>::max)() - size)
            throw std::runtime_error("GGUF: invalid fused rows: " + t.name);
        // Add an alias only for a validated, physically fused trunk tensor.
        // Keep the split names for duplicate checks across shards and fallback.
        if (layer < blocks - draft && (fused == Qwen4Fused::all || fused == group)) add(t);
        b.offset += cut;
        add(a);
        add(b);
    }
    tensors.swap(views);
}

} // namespace strata
