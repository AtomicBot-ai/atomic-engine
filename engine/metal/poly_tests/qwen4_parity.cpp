#include "test_utils.hpp"
#include "../src/poly/quantized.hpp"
#include "qwen4_ops.hpp"
#include "qwen4_df_vocab_test.hpp"
#include "ggml.h"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include <string_view>
#include <numeric>
#include <algorithm>
#include <random>

using namespace strata::poly;
namespace {
struct Matrix {
    int cols;
    std::vector<float> w;
    std::vector<unsigned char> data;
    Matrix(int rows, int width, ggml_type type)
        : cols(width), w(rows * width), data(rows * ggml_row_size(type, width)) {
        std::mt19937 rng(rows + width);
        for (float& v : w)
            v = std::uniform_real_distribution<float>(-.04f, .04f)(rng);
        if (type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS ||
            type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_XS) {
            // Every code is valid. Set finite block scales and use ggml as the reference decoder.
            for (auto& byte : data)
                byte = static_cast<unsigned char>(rng());
            for (size_t i = 0; i < data.size(); i += ggml_type_size(type)) {
                data[i] = 0;
                data[i + 1] = 0x10;
            }
        } else {
            ggml_quantize_chunk(type, w.data(), data.data(), 0, rows, width, nullptr);
        }
        ggml_get_type_traits(type)->to_float(data.data(), w.data(), w.size());
    }
    float dot(int row, const float* x) const {
        const float* p = w.data() + row * cols;
        return float(std::inner_product(p, p + cols, x, 0.0));
    }
    void upload(Buffer& b) const { b.put(data.data(), data.size()); }
};

int shared(g::Stream s, bool six, bool pair = false) {
    Matrix w(1024, 2048, six ? GGML_TYPE_Q6_K : GGML_TYPE_Q8_0);
    auto x = values(4096), router = values(257 * 2048, .002f), d = values(16 * 2048), weights = values(16, .15f),
         fo = values(4096, .2f), inj = values(8), residual = values(16384);
    Buffer input(x), r(router), gate(w.data.size() / 2), up(w.data.size() / 2), scores(512 * 4), sg(8),
        hidden(1024 * 4), experts(d), wt(weights), down(fo), inject(inj), out(residual);
    gate.put(w.data.data(), w.data.size() / 2);
    up.put(w.data.data() + w.data.size() / 2, w.data.size() / 2);
    // Keep the shared router in a separate allocation, as in the model.
    Buffer scalar(2048 * 4);
    scalar.put(router.data() + 256 * 2048, 2048 * 4);
    q4_dispatch(s, pair ? 193 : 386,
                Q4SharedArgs{{input.ptr, r.ptr, scalar.ptr, gate.ptr, up.ptr, scores.ptr, sg.ptr, hidden.ptr}, .3f},
                pair  ? (six ? "q4_shared_q6_pair" : "q4_shared_pair")
                : six ? "q4_shared_q6"
                      : "q4_shared",
                128);
    q4_dispatch(s, 16, Q4Args{{experts.ptr, wt.ptr, down.ptr, sg.ptr, inject.ptr, out.ptr}, Q4Op::Inject, 2},
                "q4_combine", 256);
    ck(g::stream_synchronize(s));
    std::vector<float> logits(512), scalar_ref(2), h(1024);
    for (int t = 0; t < 2; ++t) {
        auto* v = x.data() + 2048 * t;
        for (int j = 0; j <= 256; ++j) {
            float z = std::inner_product(v, v + 2048, router.begin() + j * 2048, 0.);
            if (j == 256)
                scalar_ref[t] = z;
            else
                logits[t * 256 + j] = z;
        }
        for (int j = 0; j < 512; ++j) {
            float z = std::min(.3f, w.dot(j, v));
            h[t * 512 + j] = z / (1 + std::exp(-z)) * std::clamp(w.dot(j + 512, v), -.3f, .3f);
        }
        for (int j = 0; j < 2048; ++j) {
            float y = fo[t * 2048 + j] / (1 + std::exp(-scalar_ref[t]));
            for (int k = 0; k < 8; ++k)
                y += weights[t * 8 + k] * d[(t * 8 + k) * 2048 + j];
            for (int c = 0; c < 4; ++c)
                residual[(t * 4 + c) * 2048 + j] += 2 * y / (1 + std::exp(-.25f * inj[t * 4 + c]));
        }
    }
    return compare(scores.read(512), logits, "router") + compare(sg.read(2), scalar_ref, "scalar") +
           compare(hidden.read(1024), h, "shared") + compare(out.read(16384), residual, "combine");
}

int recurrent(g::Stream s) {
    constexpr int size = 32 * 128 * 128;
    Buffer x(values(16384)), alpha(values(64)), beta(values(64, .5f)), dt(values(32, .2f)),
        decay(std::vector<float>(32, -.4f)), state(values(size, .1f)), refstate(values(size, .1f)), z(values(8192)),
        norm(values(128)), out(8192 * 4), ref(8192 * 4), snap(size * 4), refsnap(size * 4);
    q4_dispatch(
        s, 32,
        Q4GdnArgs{{x.ptr, alpha.ptr, beta.ptr, dt.ptr, decay.ptr, state.ptr, z.ptr, norm.ptr, out.ptr, snap.ptr}},
        "q4_gdn_pair", 512);
    gdn_step(x.as(), alpha.as(), beta.as(), dt.as(), decay.as(), refstate.as(), z.as(), norm.as(), ref.as(), 128, 32,
             16, 2, 1.e-6f, s, refsnap.as(), size, 1, true);
    ck(g::stream_synchronize(s));
    int bad = compare(out.read(8192), ref.read(8192), "GDN output") +
              compare(state.read(size), refstate.read(size), "GDN state") +
              compare(snap.read(size), refsnap.read(size), "GDN rejection snapshot");
    q4_dispatch(s, 32, Q4GdnArgs{{x.ptr, alpha.ptr, beta.ptr, dt.ptr, decay.ptr, snap.ptr, z.ptr, norm.ptr, out.ptr}},
                "q4_gdn", 512);
    gdn_step(x.as(), alpha.as(), beta.as(), dt.as(), decay.as(), refsnap.as(), z.as(), norm.as(), ref.as(), 128, 32, 16,
             1, 1.e-6f, s, nullptr, 0, 0, true);
    ck(g::stream_synchronize(s));
    return bad + compare(out.read(4096), ref.read(4096), "replacement row") +
           compare(snap.read(size), refsnap.read(size), "replacement state");
}

int experts(g::Stream s, int wide) {
    const ggml_type gates[] = {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S};
    const ggml_type downs[] = {GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS};
    Matrix gu(1024, 2048, gates[wide]), down(2048, 512, downs[wide]);
    auto packed = gu.data;
    packed.insert(packed.end(), down.data.begin(), down.data.end());
    Buffer slot(packed.size()), table(sizeof(void*)), ids(16 * sizeof(int));
    slot.put(packed.data(), packed.size());
    table.put(&slot.ptr, sizeof(void*));
    ck(g::metal::register_indirect(table.ptr, &slot.ptr, 1));
    ids.put(std::vector<int>(16).data(), 16 * sizeof(int));
    auto x = values(4096);
    Buffer input(x), h(16 * 512 * 4), y(16 * 2048 * 4);
    if (wide >= 2) {
        metal_detail::qwen_iq(s, table.ptr, ids.ptr, input.ptr, h.ptr, y.ptr, 16, unsigned(gu.data.size()), INFINITY,
                              wide == 2);
    } else {
        q4_run(s, 16 * 128, {{table.ptr, ids.ptr, input.ptr, h.ptr}, Q4Op::ExpertGate, 2, wide, 0, INFINITY});
        q4_run(s, 16 * 32, {{table.ptr, ids.ptr, h.ptr, y.ptr}, Q4Op::ExpertDown, 2, wide, int(gu.data.size())});
    }
    ck(g::stream_synchronize(s));
    std::vector<float> hr(16 * 512), yr(16 * 2048);
    for (int r = 0; r < 16; ++r) {
        auto* v = x.data() + r / 8 * 2048;
        for (int j = 0; j < 512; ++j) {
            float z = gu.dot(j, v);
            hr[r * 512 + j] = z / (1 + std::exp(-z)) * gu.dot(j + 512, v);
        }
        for (int j = 0; j < 2048; ++j)
            yr[r * 2048 + j] = down.dot(j, hr.data() + r * 512);
    }
    return compare(h.read(hr.size()), hr, "gate/up") + compare(y.read(yr.size()), yr, "down");
}

int iq3_gate(g::Stream s, ggml_type type) {
    using namespace strata::kernels;
    Matrix gu(1024, 2048, type);
    Buffer slot(gu.data.size()), table(sizeof(void*)), ids(16 * sizeof(int));
    gu.upload(slot);
    table.put(&slot.ptr, sizeof(void*));
    ck(g::metal::register_indirect(table.ptr, &slot.ptr, 1));
    ids.put(std::vector<int>(16).data(), 16 * sizeof(int));
    const size_t bytes = native_q8_1_bytes(512, 16);
    Buffer x(values(4096)), xq(native_q8_1_bytes(2048, 2)), g(16 * 1024 * 4), h(16 * 512 * 4),
           ref(bytes), out(bytes);
    native_quantize_q8_1(x.as(), xq.ptr, 2048, 2, s);
    const MmvqIds args{static_cast<const void* const*>(table.ptr), ids.as<int>(), 0, xq.ptr,
                       native_q8_1_bytes(2048), 8, g.as(), 1024};
    native_mmvq_ids(int(type), args, 16, 2048, 1024, s);
    swiglu_clamp_rows(g.as(), h.as(), 512, 16, .75f, s);
    native_quantize_q8_1(h.as(), ref.ptr, 512 * 16, 1, s);
    metal_detail::qwen_iq3_gate(s, table.ptr, ids.ptr, xq.ptr, out.ptr, 16, .75f, type == GGML_TYPE_IQ3_S);
    ck(g::stream_synchronize(s));
    if (out.read<unsigned char>(bytes) != ref.read<unsigned char>(bytes))
        throw std::runtime_error("fused IQ gate changed Q8_1 bytes");
    return 0;
}

int prompt_tiles(g::Stream s) {
    // Partial row and pool tiles. Compare only complete causal groups.
    constexpr int n = 11, pos = 2052, pools = (pos + n + 3) / 4;
    Buffer q(values(n * 512)), keys(values((pos + n) * 256)), a(n * pools * 4), b(n * pools * 4);
    Q4Args scores{{q.ptr, keys.ptr, a.ptr}, Q4Op::ScorePools, n, pos, pools};
    q4_dispatch(s, n * pools, scores, "q4_op", 256);
    scores.p[2] = b.ptr;
    q4_run(s, n * pools, scores);
    ck(g::stream_synchronize(s));
    auto x = a.read(n * pools), y = b.read(n * pools);
    for (int t = 0; t < n; ++t)
        for (int j = 0; j < (pos + t) / 4; ++j)
            if (x[t * pools + j] != y[t * pools + j])
                throw std::runtime_error("tiled index score mismatch");

    constexpr int h = 8192;
    Buffer past(values(9 * h)), old(values(9 * h)), norm(values(n * h)), gated(values(n * h, .2f)),
           w(values(4 * h)), ref(values(n * h)), out(values(n * h));
    q4_run(s, 32, {{ref.ptr, norm.ptr, gated.ptr, w.ptr, old.ptr}, Q4Op::PleConv, n});
    q4_dispatch(s, n * 32, Q4Args{{out.ptr, norm.ptr, gated.ptr, w.ptr, past.ptr}, Q4Op::PleConv, n},
                "q4_ple_rows", 256);
    ck(g::stream_synchronize(s));
    return compare(out.read(n * h), ref.read(n * h), "parallel PLE");
}

int attention(g::Stream s) {
    // Ties across the cutoff, a partial group and a newly completed group.
    constexpr int pos = 8194, stride = pos + 2, pools = (stride + 3) / 4;
    auto scores = values(2 * pools);
    for (size_t j = 0; j < scores.size(); ++j)
        scores[j] = float(j % 7);
    Buffer mask(scores), raw(scores), ids(1024 * 4), q(values(8192, .1f));
    std::vector<_Float16> kv(stride * 512);
    for (size_t j = 0; j < kv.size(); ++j)
        kv[j] = std::sin(float(j) * .017f);
    Buffer k(kv.size() * 2), v(kv.size() * 2);
    k.put(kv.data(), kv.size() * 2);
    std::reverse(kv.begin(), kv.end());
    v.put(kv.data(), kv.size() * 2);
    Buffer logits(32 * stride * 4), ref(8192 * 4), part(32 * 64 * 258 * 4), out(8192 * 4);
    q4_run(s, 2, {{mask.ptr}, Q4Op::SelectPools, 2, pos, pools});
    q4_run(s, 32 * ((stride + 7) / 8), {{q.ptr, k.ptr, mask.ptr, logits.ptr}, Q4Op::ScoreKeys, 2, pos, stride});
    q4_run(s, 32, {{logits.ptr, v.ptr, ref.ptr}, Q4Op::SumValues, 2, pos, stride});
    q4_run(s, 2, {{raw.ptr, ids.ptr}, Q4Op::CompactPools, 2, pos, pools});
    q4_run(s, 32 * 64, {{q.ptr, k.ptr, v.ptr, ids.ptr, part.ptr}, Q4Op::PartialValues, 2, pos, 64});
    q4_run(s, 32, {{part.ptr, out.ptr}, Q4Op::MergeValues, 2, 0, 64});
    ck(g::stream_synchronize(s));
    auto m = mask.read(2 * pools);
    std::vector<int> expected;
    for (int t = 0; t < 2; ++t)
        for (int j = 0; j < (pos + t) / 4; ++j)
            if (m[t * pools + j])
                expected.push_back(j);
    if (ids.read<int>(1024) != expected)
        throw std::runtime_error("pool order or tie mismatch");
    int bad = compare(out.read(8192), ref.read(8192), "sparse attention");
    auto gates = values(32 * 512);
    Buffer gate(gates);
    q4_run(s, 32, {{part.ptr, out.ptr, gate.ptr}, Q4Op::MergeValues, 2, 0, 64});
    ck(g::stream_synchronize(s));
    auto gated = ref.read(8192);
    for (int j = 0; j < 8192; ++j)
        gated[j] /= 1.f + std::exp(-gates[j / 256 * 512 + j % 256]);
    bad += compare(out.read(8192), gated, "gated sparse attention");
    // The first two positions have no complete pools and fewer scores than lanes.
    q4_run(s, 32, {{q.ptr, k.ptr, nullptr, logits.ptr}, Q4Op::ScoreKeys, 2, 0, 2});
    q4_run(s, 32, {{logits.ptr, v.ptr, ref.ptr}, Q4Op::SumValues, 2, 0, 2});
    q4_run(s, 32, {{q.ptr, k.ptr, v.ptr, nullptr, part.ptr}, Q4Op::PartialValues, 2, 0, 1});
    q4_run(s, 32, {{part.ptr, out.ptr}, Q4Op::MergeValues, 2, 0, 1});
    ck(g::stream_synchronize(s));
    bad += compare(out.read(8192), ref.read(8192), "causal attention");

    // Independent signed codes and power-of-two scales give exactly representable
    // FP16 references, including across the two KV heads and pool boundaries.
    Buffer kc(kv.size()), vc(kv.size()), ks(kv.size() / 16), vs(kv.size() / 16);
    auto pack = [&](Buffer& codes, Buffer& scales, Buffer& fp, int seed) {
        std::vector<int8_t> c(kv.size());
        std::vector<_Float16> d(kv.size() / 32);
        for (size_t j = 0; j < d.size(); ++j)
            d[j] = (1 + (j * seed) % 8) / 512.f;
        for (size_t j = 0; j < c.size(); ++j) {
            c[j] = int((j * seed) % 255) - 127;
            kv[j] = c[j] * d[j / 32];
        }
        codes.put(c.data(), c.size());
        scales.put(d.data(), d.size() * 2);
        fp.put(kv.data(), kv.size() * 2);
    };
    pack(kc, ks, k, 5);
    pack(vc, vs, v, 7);
    for (bool sparse : {false, true}) {
        const int at = sparse ? pos : 0, len = at + 2, tiles = sparse ? 64 : 1;
        auto* selected = sparse ? ids.ptr : nullptr;
        auto* pools_mask = sparse ? mask.ptr : nullptr;
        const int groups = 32 * ((len + 7) / 8);
        q4_run(s, groups, {{q.ptr, k.ptr, pools_mask, logits.ptr}, Q4Op::ScoreKeys, 2, at, len});
        q4_run(s, 32, {{logits.ptr, v.ptr, ref.ptr}, Q4Op::SumValues, 2, at, len});
        q4_run(s, groups, {{q.ptr, kc.ptr, pools_mask, logits.ptr, nullptr, ks.ptr}, Q4Op::ScoreKeys, 2, at, len});
        q4_run(s, 32, {{logits.ptr, vc.ptr, out.ptr, nullptr, nullptr, vs.ptr}, Q4Op::SumValues, 2, at, len});
        ck(g::stream_synchronize(s));
        bad += compare(out.read(8192), ref.read(8192), "Q8 KV prompt");
        q4_run(s, 32 * tiles, {{q.ptr, kc.ptr, vc.ptr, selected, part.ptr, ks.ptr, vs.ptr},
                               Q4Op::PartialValues, 2, at, tiles});
        q4_run(s, 32, {{part.ptr, out.ptr}, Q4Op::MergeValues, 2, 0, tiles});
        ck(g::stream_synchronize(s));
        bad += compare(out.read(8192), ref.read(8192), "Q8 KV verification");
    }
    return bad;
}

int hc_norm_vec4(g::Stream s) {
    int bad = 0;
    for (int rows : {1, 2}) for (bool add : {false, true}) {
        const int count = rows * 8192;
        auto initial = values(count);
        Buffer r(initial), ref(initial), weight(values(8192)), block(values(rows * 2048)),
            gates(values(rows * 4)), out(count * 4), expected(count * 4);
        Q4Args args{{ref.ptr, weight.ptr, expected.ptr, add ? block.ptr : nullptr, gates.ptr}, Q4Op::HcNorm, rows};
        q4_dispatch(s, 4 * rows, args, "q4_hc_norm", 256);
        args.p[0] = r.ptr;
        args.p[2] = out.ptr;
        q4_run(s, 4 * rows, args);
        ck(g::stream_synchronize(s));
        bad += compare(r.read(count), ref.read(count), "GR residual", 0);
        bad += compare(out.read(count), expected.read(count), "GR norm vec4");
    }
    return bad;
}

// The single-row kernel is the reference for each row in the widened grid.
// Include the output head, where no injection matrix is present.
int hc_rows(g::Stream s, bool five) {
    const auto type = five ? GGML_TYPE_Q5_K : GGML_TYPE_Q8_0;
    Matrix down(256, 8192, type), inj(4, 8192, type), up(8192, 256, type);
    Buffer d(down.data.size()), g(inj.data.size()), u(up.data.size()), in(values(8 * 8192));
    down.upload(d);
    inj.upload(g);
    up.upload(u);
    Buffer low(8 * 256 * sizeof(float)), inject(8 * 4 * sizeof(float)), out(8 * 2048 * sizeof(float));
    Buffer ref_inject(8 * 4 * sizeof(float)), ref_out(8 * 2048 * sizeof(float));
    int bad = 0;
    for (int rows : {3, 4, 8}) {
        for (bool has_inj : {true, false}) {
            const int width = has_inj ? 260 : 256;
            auto run = [&](int start, int count, Buffer& y, Buffer& gate) {
                auto* x = in.as() + start * 8192;
                q4_run(s, width * count, {{d.ptr, has_inj ? g.ptr : nullptr, x, low.ptr,
                                           has_inj ? gate.as() + start * 4 : nullptr},
                                          Q4Op::HcDown, count, width, int(five)});
                q4_run(s, 128 * count, {{u.ptr, low.ptr, x, y.as() + start * 2048}, Q4Op::HcUp, count, 0, int(five)});
            };
            run(0, rows, out, inject);
            for (int t = 0; t < rows; ++t) run(t, 1, ref_out, ref_inject);
            ck(g::stream_synchronize(s));
            bad += compare(out.read(rows * 2048), ref_out.read(rows * 2048), "GR rows", 0);
            if (has_inj) bad += compare(inject.read(rows * 4), ref_inject.read(rows * 4), "GR injection", 0);
        }
    }
    return bad;
}

int hc(g::Stream s, bool five = false) {
    const auto type = five ? GGML_TYPE_Q5_K : GGML_TYPE_Q8_0;
    Matrix down(256, 8192, type), inj(4, 8192, type), up(8192, 256, type);
    Buffer d(down.data.size()), g(inj.data.size()), u(up.data.size());
    down.upload(d);
    inj.upload(g);
    up.upload(u);
    auto x = values(16384);
    Buffer in(x), low(512 * 4), inject(8 * 4), out(4096 * 4), dense(16384 * 4);
    q4_run(s, 520, {{d.ptr, g.ptr, in.ptr, low.ptr, inject.ptr}, Q4Op::HcDown, 2, 260, int(five)});
    q4_run(s, 256, {{u.ptr, low.ptr, in.ptr, out.ptr}, Q4Op::HcUp, 2, 0, int(five)});
    if (!five) q4_run(s, 2048, {{u.ptr, low.ptr, dense.ptr}, Q4Op::DenseQ8, 2, 8192, 256});
    ck(g::stream_synchronize(s));
    std::vector<float> l(512), a(8), o(4096), y(16384);
    for (int t = 0; t < 2; ++t) {
        for (int j = 0; j < 256; ++j) {
            float z = down.dot(j, x.data() + 8192 * t) * .25f;
            l[256 * t + j] = z / (1 + std::exp(-z));
        }
        for (int j = 0; j < 4; ++j)
            a[4 * t + j] = inj.dot(j, x.data() + 8192 * t);
        for (int j = 0; j < 8192; ++j) {
            float z = y[8192 * t + j] = up.dot(j, l.data() + 256 * t);
            o[2048 * t + j % 2048] += .25f * x[8192 * t + j] / (1 + std::exp(-z));
        }
    }
    // A rejected proposal keeps the first row. An accepted one keeps both.
    // Check each against an independent single-token launch before reusing in.
    int pair_bad = 0;
    if (five) {
        Buffer single(4096 * sizeof(float)), single_inject(8 * sizeof(float));
        for (int t = 0; t < 2; ++t) {
            float* input = in.as() + t * 8192;
            q4_run(s, 260, {{d.ptr, g.ptr, input, low.ptr, single_inject.as() + t * 4}, Q4Op::HcDown, 1, 260, 1});
            q4_run(s, 128, {{u.ptr, low.ptr, input, single.as() + t * 2048}, Q4Op::HcUp, 1, 0, 1});
        }
        ck(g::stream_synchronize(s));
        pair_bad = compare(single.read(4096), out.read(4096), "Q5 verify rows", 0) +
                   compare(single_inject.read(8), inject.read(8), "Q5 verify injection", 0);
    }
    Buffer original(x), scale(values(8192)), normalized(16384 * 4), expected(16384 * 4);
    q4_run(s, 8, {{original.ptr, inject.ptr, out.ptr}, Q4Op::Inject, 2});
    q4_run(s, 8, {{original.ptr, scale.ptr, expected.ptr}, Q4Op::StreamNorm, 2});
    q4_run(s, 8, {{in.ptr, scale.ptr, normalized.ptr, out.ptr, inject.ptr}, Q4Op::HcNorm, 2});
    ck(g::stream_synchronize(s));
    return pair_bad + compare(in.read(16384), original.read(16384), "residual") +
           compare(normalized.read(16384), expected.read(16384), "injected RMS") +
           compare(inject.read(8), a, "injection") + compare(out.read(4096), o, "HC") +
           (five ? 0 : compare(dense.read(16384), y, "Q8"));
}
int route_iq(g::Stream s) {
    auto x = values(512, 8.f);
    std::fill(x.begin(), x.begin() + 256, 0.f);
    x[267] = x[300] = 12.f;
    Buffer logits(x), ids(64), ref_ids(64), w(64), ref(64);
    route_rows(logits.as(), 256, 8, 2, 0, 1, nullptr, nullptr, true, 0, ref_ids.as<int>(), ref.as(), s);
    q4_dispatch(s, 2, Q4Args{{logits.ptr, ids.ptr, w.ptr}, Q4Op::Inject, 2}, "q4_route", 32);
    ck(g::stream_synchronize(s));
    return (ids.read<int>(16) != ref_ids.read<int>(16)) + compare(w.read(16), ref.read(16), "router weights");
}

int dense_k(g::Stream s) {
    Matrix w(67, 2048, GGML_TYPE_Q6_K);
    auto x = values(4096);
    Buffer weights(w.data.size()), input(x), out(134 * sizeof(float));
    w.upload(weights);
    q4_run(s, 9, {{weights.ptr, input.ptr, out.ptr}, Q4Op::DenseK, 2, 67, 2048});
    ck(g::stream_synchronize(s));
    std::vector<float> ref(134);
    for (int i = 0; i < 134; ++i) ref[i] = w.dot(i % 67, x.data() + (i / 67) * 2048);
    auto pair = out.read(134);
    int bad = compare(pair, ref, "Q6 pair");
    for (int t = 0; t < 2; ++t)
        q4_run(s, 9, {{weights.ptr, input.as() + t * 2048, out.as() + t * 67}, Q4Op::DenseK, 1, 67, 2048});
    ck(g::stream_synchronize(s));
    return bad + compare(out.read(134), ref, "Q6 single") + compare(pair, out.read(134), "Q6 verify rows", 0);
}
} // namespace
int main(int argc, char** argv) {
    g::Stream s;
    ck(g::stream_create(&s));
    const std::string_view which = argc == 2 ? argv[1] : "all";
    if (which == "gr-rows") {
        int bad = hc_rows(s, false);
        bad += hc_rows(s, true);
        ck(g::stream_destroy(s));
        return bad != 0;
    }
    if (which == "gr-norm-vec4") {
        const int bad = hc_norm_vec4(s);
        ck(g::stream_destroy(s));
        return bad != 0;
    }
    if (which == "df-vocab") {
        check_df_vocab<Buffer>(s, [&] { ck(g::stream_synchronize(s)); });
        ck(g::stream_destroy(s));
        return 0;
    }
    int bad = 0;
    if (which == "all" || which == "shared-q8-pair")
        bad += shared(s, false, true);
    if (which == "all" || which == "shared")
        bad += shared(s, false) + shared(s, true) + shared(s, true, true);
    if (which == "all" || which == "gdn")
        bad += recurrent(s);
    if (which == "all" || which == "route")
        bad += route_iq(s);
    if (which == "all" || which == "iq2")
        bad += experts(s, 2) + experts(s, 3);
    if (which == "all" || which == "experts")
        bad += experts(s, 0) + experts(s, 1);
    if (which == "all" || which == "iq3-gate")
        bad += iq3_gate(s, GGML_TYPE_IQ3_S) + iq3_gate(s, GGML_TYPE_IQ4_XS);
    if (which == "all" || which == "attention")
        bad += attention(s) + prompt_tiles(s);
    if (which == "all" || which == "hc")
        bad += hc(s);
    if (which == "all" || which == "iq") bad += hc(s, true);
    if (which == "all" || which == "iq" || which == "q6") bad += dense_k(s);
    if (which != "iq3-gate" && which != "shared-q8-pair" && which != "route" && which != "iq2" && which != "q6" && which != "iq" && which != "all" && which != "shared" &&
        which != "gdn" && which != "experts" && which != "attention" && which != "hc")
        throw std::runtime_error("unknown Qwen4 case");
    ck(g::stream_destroy(s));
    return bad != 0;
}
