// CPU only. Exercise the same directory transformations as the mapped GGUF loader.
#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

using strata::Qwen4Fused;
using strata::TensorInfo;
using Tensors = std::vector<TensorInfo>;

static const TensorInfo* find(const Tensors& tensors, const char* name) {
    auto it = std::find_if(tensors.begin(), tensors.end(), [name](const auto& t) { return t.name == name; });
    return it == tensors.end() ? nullptr : &*it;
}

static void require(bool value) {
    if (!value) throw std::runtime_error("incorrect Qwen4 GGUF view");
}

int main() {
    // Layer 1 is the optional MTP layer. The first Q6_K tensor has 210 bytes per output row.
    const Tensors input = {
        {"blk.0.attn_qkv_gate.weight", {256, 12}, 14, 32},
        {"blk.0.ssm_beta_alpha.weight", {256, 4}, 14, 2560},
        {"blk.0.hc_attn_down_inject.weight", {256, 6}, 13, 3424},
        {"blk.0.hc_ffn_down_inject.weight", {256, 6}, 13, 4480},
        {"blk.1.ssm_beta_alpha.weight", {256, 4}, 14, 5536},
    };
    auto views = [](Tensors ts, Qwen4Fused mode, bool draft = false) {
        strata::qwen4_views(ts, 2, 1, 2, 4, strata::tensor_payload_bytes, draft, mode);
        return ts;
    };
    const auto split = views(input, Qwen4Fused::none);
    const auto both = views(input, Qwen4Fused::all, true);
    const auto gdn = views(input, Qwen4Fused::gdn);
    const auto hc = views(input, Qwen4Fused::hc);
    require(gdn.size() == split.size() + 2 && hc.size() == split.size() + 2);
    require(find(gdn, "blk.0.attn_qkv_gate.weight") && !find(hc, "blk.0.attn_qkv_gate.weight"));
    require(find(hc, "blk.0.hc_ffn_down_inject.weight") && !find(gdn, "blk.0.hc_ffn_down_inject.weight"));
    for (const auto& src : split) {
        const auto* part = find(both, src.name.c_str());
        require(part && part->offset == src.offset && part->shape == src.shape && part->type == src.type);
    }
    for (const auto& src : input) {
        const auto* original = find(both, src.name.c_str());
        require(!find(split, src.name.c_str()));
        if (src.name.find("blk.1.") == 0) require(!original);
        else require(original && original->offset == src.offset && original->shape == src.shape &&
                     original->type == src.type);
    }
    require(!find(split, "blk.1.ssm_beta.weight") && find(both, "blk.1.ssm_beta.weight"));
    const auto* gate = find(both, "blk.0.attn_gate.weight");
    const auto* alpha = find(both, "blk.0.ssm_alpha.weight");
    require(gate && gate->offset == 32 + 8 * 210 && alpha && alpha->offset == 2560 + 2 * 210);
    // Separate tensors in the file must never be treated as one physical matrix.
    require(views(split, Qwen4Fused::all).size() == split.size());
    auto rejected = [&](Tensors bad) {
        try {
            views(bad, Qwen4Fused::all);
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    auto bad = input;
    bad[1].shape[1] = 3;
    require(rejected(bad));
    bad = input;
    bad.push_back(*alpha);
    require(rejected(bad));
    return 0;
}
