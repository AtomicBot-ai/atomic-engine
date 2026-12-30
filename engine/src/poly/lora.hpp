// src/poly/lora.hpp - llama.cpp-format LoRA adapters (GGUF) for Qwen4 (strata-poly).
//
// An adapter GGUF (general.type = adapter, adapter.type = lora) holds, for each layer and target weight,
// two F16 (or F32) tensors blk.N.<target>.weight.lora_a [n_in, rank] and .lora_b [rank, n_out].  The product of a
// lin() call gets the delta scale * B (A x) added, with scale = adapter.lora.alpha / rank * the user's factor.
// Dense targets: ssm_out, attn_output, ffn_down_shexp, attn_q, attn_k, attn_v, attn_qkv_gate, ssm_beta_alpha,
// ffn_gate_shexp, ffn_up_shexp.  Routed experts: ffn_down_exps, whose tensors add a third
// dimension (the expert): lora_a [n_in, rank, n_expert] and lora_b [rank, n_out, n_expert], applied inside the MoE.
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

struct LoraSlotWeights {
    int n_in = 0, n_out = 0, rank = 0;
    float scale = 1.0f;     ///< alpha / rank * the user's factor
    std::vector<float> a;   ///< [rank][n_in], file order (i + r * n_in)
    std::vector<float> b;   ///< [n_out][rank], file order (r + o * rank)
};

/// One adapter's routed-expert delta for ffn_down_exps: per expert e, A_e [rank][n_in] and B_e [n_out][rank].
struct LoraExpsWeights {
    int n_in = 0, n_out = 0, rank = 0, n_expert = 0;
    float scale = 1.0f;
    std::vector<float> a;   ///< [n_expert][rank][n_in], file order (i + r * n_in + e * n_in * rank)
    std::vector<float> b;   ///< [n_expert][n_out][rank], file order (r + o * rank + e * n_out * rank)
};

struct LoraSet {
    enum Slot {
        kSsmOut = 0, kAttnOut = 1, kFfnDownShexp = 2, kAttnQ = 3, kAttnK = 4, kAttnV = 5,
        kFfnGateSh = 6, kFfnUpSh = 7, kAttnQkvGate = 8, kSsmBetaAlpha = 9, kSlots = 10
    };
    /// layers[il][slot]: the deltas that apply to that layer's target (several adapters stack).
    std::vector<std::array<std::vector<LoraSlotWeights>, kSlots>> layers;
    /// layers_exps[il]: routed-expert deltas for that layer (several adapters stack).
    std::vector<std::vector<LoraExpsWeights>> layers_exps;
    int tensors = 0;        ///< dense target pairs applied (A and B both present)
    int exps_tensors = 0;   ///< routed-expert target pairs applied (A and B both present)

    static float half_to_float(uint16_t h) {
        const uint32_t s = (uint32_t) (h >> 15) << 31;
        const uint32_t e = (h >> 10) & 0x1fu;
        const uint32_t m = h & 0x3ffu;
        if (e == 0) {
            if (m == 0) {
                float f;
                const uint32_t bits = s;
                std::memcpy(&f, &bits, sizeof(f));
                return f;
            }
            const float v = std::ldexp((float) m, -24);
            return s ? -v : v;
        }
        uint32_t bits;
        if (e == 31)
            bits = s | 0x7f800000u | (m << 13);
        else
            bits = s | ((e - 15 + 127) << 23) | (m << 13);
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }

    /// Round-to-nearest F32 -> F16 (finite values; overflow saturates to infinity).
    static uint16_t float_to_half(float f) {
        uint32_t x;
        std::memcpy(&x, &f, sizeof(x));
        const uint16_t sign = (uint16_t) ((x >> 16) & 0x8000u);
        const uint32_t exp = (x >> 23) & 0xffu;
        uint32_t man = x & 0x7fffffu;
        if (exp == 0xffu) return (uint16_t) (sign | 0x7c00u | (man ? 0x200u : 0u));
        const int e = (int) exp - 127 + 15;
        if (e >= 31) return (uint16_t) (sign | 0x7c00u);
        if (e <= 0) {
            if (e < -10) return sign;
            man |= 0x800000u;
            const int shift = 14 - e;
            const uint32_t m = (man + (1u << (shift - 1))) >> shift;
            return (uint16_t) (sign | m);
        }
        const uint32_t m = (man + 0x1000u) >> 13;
        if (m >= 0x400u) return (uint16_t) (sign | ((uint32_t) (e + 1) << 10));
        return (uint16_t) (sign | ((uint32_t) e << 10) | m);
    }

    static void to_float(const uint8_t* src, uint64_t n, uint32_t type, const std::string& name, float* dst) {
        if (type == 0) {   // F32
            std::memcpy(dst, src, (size_t) n * sizeof(float));
            return;
        }
        if (type == 1) {   // F16
            for (uint64_t i = 0; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, src + 2 * i, sizeof(h));
                dst[i] = half_to_float(h);
            }
            return;
        }
        if (type == 30) {   // BF16
            for (uint64_t i = 0; i < n; ++i) {
                uint16_t b;
                std::memcpy(&b, src + 2 * i, sizeof(b));
                const uint32_t u = (uint32_t) b << 16;
                std::memcpy(&dst[i], &u, sizeof(float));
            }
            return;
        }
        throw std::runtime_error(name + ": unsupported LoRA tensor type " + std::to_string(type) +
                                 "; expected F16 or F32");
    }

    static int slot_of(const std::string& target, bool& is_exps) {
        is_exps = false;
        if (target == "ssm_out") return kSsmOut;
        if (target == "attn_output") return kAttnOut;
        if (target == "ffn_down_shexp") return kFfnDownShexp;
        if (target == "attn_q") return kAttnQ;
        if (target == "attn_k") return kAttnK;
        if (target == "attn_v") return kAttnV;
        if (target == "ffn_gate_shexp") return kFfnGateSh;
        if (target == "ffn_up_shexp") return kFfnUpSh;
        if (target == "attn_qkv_gate") return kAttnQkvGate;
        if (target == "ssm_beta_alpha") return kSsmBetaAlpha;
        if (target == "ffn_down_exps") {
            is_exps = true;
            return -1;
        }
        return -1;
    }

    /// Loads one or more --lora FILE[:SCALE] adapters for a model of n_layer layers.  Throws std::runtime_error
    /// with the file and tensor name on any unsupported or malformed input.
    static LoraSet load(const std::vector<std::pair<std::string, float>>& files, int n_layer) {
        LoraSet set;
        if (n_layer <= 0) throw std::runtime_error("--lora: model layer count is not known");
        set.layers.resize((size_t) n_layer);
        set.layers_exps.resize((size_t) n_layer);
        for (const auto& [path, user_scale] : files) {
            strata::GgufFile f(path);
            const strata::MetaValue* arch = f.get("general.architecture");
            if (!arch || arch->s != "qwen4exp")
                throw std::runtime_error(path + ": not a qwen4exp LoRA adapter (general.architecture is '" +
                                         (arch ? arch->s : std::string("missing")) + "')");
            const strata::MetaValue* at = f.get("adapter.type");
            if (at && at->s != "lora")
                throw std::runtime_error(path + ": adapter.type is '" + at->s + "', not 'lora'");
            const strata::MetaValue* av = f.get("adapter.lora.alpha");
            const double alpha = av ? av->num() : 0.0;
            if (av && alpha <= 0.0) throw std::runtime_error(path + ": adapter.lora.alpha must be positive");

            struct Tmp {
                LoraSlotWeights w;
                bool has_a = false, has_b = false;
            };
            struct TmpExps {
                LoraExpsWeights w;
                bool has_a = false, has_b = false;
            };
            std::vector<std::array<Tmp, kSlots>> tmp((size_t) n_layer);
            std::vector<TmpExps> tmp_exps((size_t) n_layer);
            const uint64_t payload = f.file_size() >= f.data_start() ? f.file_size() - f.data_start() : 0;

            for (const strata::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("blk.", 0) != 0) continue;
                const size_t dot = t.name.find('.', 4);
                if (dot == std::string::npos) continue;
                const long il = std::strtol(t.name.c_str() + 4, nullptr, 10);
                const std::string rest = t.name.substr(dot + 1);
                bool is_a = false;
                std::string base;
                if (rest.size() > 7 && rest.compare(rest.size() - 7, 7, ".lora_a") == 0) {
                    is_a = true;
                    base = rest.substr(0, rest.size() - 7);
                } else if (rest.size() > 7 && rest.compare(rest.size() - 7, 7, ".lora_b") == 0) {
                    base = rest.substr(0, rest.size() - 7);
                } else {
                    throw std::runtime_error(path + ": unexpected LoRA tensor name '" + t.name + "'");
                }
                if (base.size() <= 7 || base.compare(base.size() - 7, 7, ".weight") != 0)
                    throw std::runtime_error(path + ": unexpected LoRA tensor name '" + t.name + "'");
                const std::string target = base.substr(0, base.size() - 7);
                bool is_exps = false;
                const int slot = slot_of(target, is_exps);
                if (!is_exps && slot < 0)
                    throw std::runtime_error(path + ": unsupported LoRA target '" + target + "' in '" + t.name +
                                             "' (supported: ssm_out, attn_output, ffn_down_shexp, attn_q, attn_k, attn_v, "
                                             "ffn_gate_shexp, ffn_up_shexp, attn_qkv_gate, ssm_beta_alpha, ffn_down_exps)");
                if (il < 0 || il >= n_layer) continue;   // past the trunk (e.g. a draft block): not attached

                const uint32_t etype = t.type;
                const uint64_t eb = etype == 0 ? 4 : (etype == 1 || etype == 30) ? 2 : 0;
                if (eb == 0)
                    throw std::runtime_error(t.name + ": unsupported LoRA tensor type " + std::to_string(etype) + " (" +
                                             t.type_name() + "); expected F16 or F32");
                const uint64_t need = t.elements() * eb;
                if (t.offset > payload || need > payload - t.offset)
                    throw std::runtime_error(path + ": " + t.name + " is truncated");
                if (is_exps) {
                    if (t.shape.size() != 3)
                        throw std::runtime_error(t.name + ": expected a 3-D tensor ([n_in|rank, rank|n_out, n_expert]), "
                                                 "got " + std::to_string(t.shape.size()) + " dims");
                    TmpExps& q = tmp_exps[(size_t) il];
                    const int d0 = (int) t.shape[0], d1 = (int) t.shape[1], d2 = (int) t.shape[2];
                    if (d0 <= 0 || d1 <= 0 || d2 <= 0)
                        throw std::runtime_error(t.name + ": bad ffn_down_exps LoRA shape");
                    if (is_a) {
                        if (q.has_a) throw std::runtime_error(t.name + ": duplicate lora_a");
                        if (q.has_b && (q.w.rank != d1 || q.w.n_expert != d2))
                            throw std::runtime_error(t.name + ": lora_a shape does not match lora_b");
                        q.w.n_in = d0;
                        q.w.rank = d1;
                        q.w.n_expert = d2;
                        q.w.a.resize((size_t) t.elements());
                        to_float(f.tensor_data(t), t.elements(), etype, t.name, q.w.a.data());
                        q.has_a = true;
                    } else {
                        if (q.has_b) throw std::runtime_error(t.name + ": duplicate lora_b");
                        if (q.has_a && (q.w.rank != d0 || q.w.n_expert != d2))
                            throw std::runtime_error(t.name + ": lora_b shape does not match lora_a");
                        q.w.rank = d0;
                        q.w.n_out = d1;
                        q.w.n_expert = d2;
                        q.w.b.resize((size_t) t.elements());
                        to_float(f.tensor_data(t), t.elements(), etype, t.name, q.w.b.data());
                        q.has_b = true;
                    }
                    continue;
                }
                if (t.shape.size() != 2)
                    throw std::runtime_error(t.name + ": expected a 2-D tensor, got " + std::to_string(t.shape.size()) +
                                             " dims");
                Tmp& q = tmp[(size_t) il][(size_t) slot];
                if (is_a) {
                    if (q.has_a) throw std::runtime_error(t.name + ": duplicate lora_a");
                    if (q.has_b && q.w.rank != (int) t.shape[1])
                        throw std::runtime_error(t.name + ": lora_a rank " + std::to_string(t.shape[1]) +
                                                 " does not match lora_b rank " + std::to_string(q.w.rank));
                    q.w.n_in = (int) t.shape[0];
                    q.w.rank = (int) t.shape[1];
                    q.w.a.resize((size_t) (t.elements()));
                    to_float(f.tensor_data(t), t.elements(), etype, t.name, q.w.a.data());
                    q.has_a = true;
                } else {
                    if (q.has_b) throw std::runtime_error(t.name + ": duplicate lora_b");
                    if (q.has_a && (int) t.shape[0] != q.w.rank)
                        throw std::runtime_error(t.name + ": lora_b rank " + std::to_string(t.shape[0]) +
                                                 " does not match lora_a rank " + std::to_string(q.w.rank));
                    q.w.rank = (int) t.shape[0];
                    q.w.n_out = (int) t.shape[1];
                    q.w.b.resize((size_t) (t.elements()));
                    to_float(f.tensor_data(t), t.elements(), etype, t.name, q.w.b.data());
                    q.has_b = true;
                }
            }
            (void) user_scale;
            for (int il = 0; il < n_layer; ++il) {
                for (int s = 0; s < kSlots; ++s) {
                    Tmp& q = tmp[(size_t) il][(size_t) s];
                    if (!q.has_a && !q.has_b) continue;
                    if (!q.has_a || !q.has_b)
                        throw std::runtime_error(path + ": layer " + std::to_string(il) +
                                                 ": LoRA target has only one of lora_a / lora_b");
                    if (q.w.n_in <= 0 || q.w.n_out <= 0 || q.w.rank <= 0)
                        throw std::runtime_error(path + ": layer " + std::to_string(il) + ": bad LoRA shape");
                    q.w.scale = (float) (((alpha > 0.0 ? alpha : (double) q.w.rank) / (double) q.w.rank) *
                                         (double) user_scale);
                    set.layers[(size_t) il][(size_t) s].push_back(std::move(q.w));
                    ++set.tensors;
                }
                TmpExps& ex = tmp_exps[(size_t) il];
                if (!ex.has_a && !ex.has_b) continue;
                if (!ex.has_a || !ex.has_b)
                    throw std::runtime_error(path + ": layer " + std::to_string(il) +
                                             ": ffn_down_exps LoRA has only one of lora_a / lora_b");
                if (ex.w.n_in <= 0 || ex.w.n_out <= 0 || ex.w.rank <= 0 || ex.w.n_expert <= 0)
                    throw std::runtime_error(path + ": layer " + std::to_string(il) + ": bad ffn_down_exps LoRA shape");
                ex.w.scale = (float) (((alpha > 0.0 ? alpha : (double) ex.w.rank) / (double) ex.w.rank) *
                                      (double) user_scale);
                set.layers_exps[(size_t) il].push_back(std::move(ex.w));
                ++set.exps_tensors;
            }
        }
        return set;
    }
};

}  // namespace strata::poly
