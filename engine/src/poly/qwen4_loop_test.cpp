// Host-only Looped Qwen4 adapter checks. Does not enable recurrent generation.
#include "qwen4_loop.hpp"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>

namespace fs = std::filesystem;
using namespace strata::poly;

static std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale) {
    std::vector<float> v(n);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (auto& f : v) f = dist(rng);
    return v;
}

static void check(const fs::path& tmp_root) {
    std::mt19937 rng(647);
    const int hc = 4, D = 64, S = hc * D, R = 16;
    fs::create_directories(tmp_root / "mlx");
    fs::create_directories(tmp_root / "sushi");
    fs::create_directories(tmp_root / "lora_bad");

    struct RawT {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    auto to_f32_bytes = [](const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    auto to_bf16_bytes = [](const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 2);
        for (size_t i = 0; i < v.size(); ++i) {
            uint16_t bf = qwen4_loop_detail::f32_to_bf16_rne(v[i]);
            std::memcpy(b.data() + i * 2, &bf, 2);
        }
        return b;
    };
    auto write_st = [](const fs::path& p, const std::vector<RawT>& ts) {
        std::ostringstream hdr;
        hdr << "{";
        uint64_t off = 0;
        for (size_t i = 0; i < ts.size(); ++i) {
            if (i) hdr << ",";
            const uint64_t end = off + ts[i].bytes.size();
            hdr << "\"" << ts[i].name << "\":{\"dtype\":\"" << ts[i].dtype << "\",\"shape\":[";
            for (size_t j = 0; j < ts[i].shape.size(); ++j) {
                if (j) hdr << ",";
                hdr << ts[i].shape[j];
            }
            hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
            off = end;
        }
        hdr << "}";
        const std::string hs = hdr.str();
        const uint64_t hl = hs.size();
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hl), 8);
        f.write(hs.data(), (std::streamsize) hl);
        for (const auto& t : ts) f.write(reinterpret_cast<const char*>(t.bytes.data()), (std::streamsize) t.bytes.size());
    };
    auto write_json = [&](const fs::path& p, bool sushi_compat) {
        std::ofstream f(p, std::ios::binary);
        f << "{\n"
          << "  \"format\": \"mlx_serve_looped_qwen4_exp_v1\",\n"
          << "  \"num_passes\": 3,\n"
          << "  \"core_start\": 12,\n"
          << "  \"core_end\": 28,\n"
          << "  \"hc_count\": " << hc << ",\n"
          << "  \"hidden_size\": " << D << ",\n"
          << "  \"mixer_layers\": [15, 27],\n"
          << "  \"mixer_source\": \"core_exit\",\n"
          << "  \"s_hat_mode\": \"rms_match\",\n"
          << "  \"delta_rms_match\": true,\n"
          << "  \"sushi_compat\": " << (sushi_compat ? "true" : "false") << ",\n"
          << "  \"coda_lora_layers\": 0,\n"
          << "  \"loop_cd_omega\": 0.0,\n"
          << "  \"loop_cd_ref\": \"first\",\n"
          << "  \"loop_cd_rms_mode\": \"per_stream\"\n"
          << "}\n";
    };

    const auto ns_w = rand_vec(S, rng, 0.1f);
    const auto na_w = rand_vec(S, rng, 0.1f);
    const auto ea_t = rand_vec((size_t) 2 * S * R, rng, 0.05f);
    const auto eb_t = rand_vec((size_t) R * S, rng, 0.05f);
    const auto m15_n = rand_vec(S, rng, 0.1f), m27_n = rand_vec(S, rng, 0.1f);
    const auto m15_a = rand_vec((size_t) S * R, rng, 0.05f), m15_b = rand_vec((size_t) R * S, rng, 0.05f);
    const auto m27_a = rand_vec((size_t) S * R, rng, 0.05f), m27_b = rand_vec((size_t) R * S, rng, 0.05f);

    std::vector<RawT> mlx_ts = {
        {"workspace_entry.norm_s.weight", "F32", {hc, D}, to_f32_bytes(ns_w)},
        {"workspace_entry.norm_a.weight", "F32", {hc, D}, to_f32_bytes(na_w)},
        {"workspace_entry.entry_a_t", "BF16", {2 * S, R}, to_bf16_bytes(ea_t)},
        {"workspace_entry.entry_b_t", "BF16", {R, S}, to_bf16_bytes(eb_t)},
        {"mixer.15.norm.weight", "F32", {hc, D}, to_f32_bytes(m15_n)},
        {"mixer.15.mix_a_t", "BF16", {S, R}, to_bf16_bytes(m15_a)},
        {"mixer.15.mix_b_t", "BF16", {R, S}, to_bf16_bytes(m15_b)},
        {"mixer.27.norm.weight", "F32", {hc, D}, to_f32_bytes(m27_n)},
        {"mixer.27.mix_a_t", "BF16", {S, R}, to_bf16_bytes(m27_a)},
        {"mixer.27.mix_b_t", "BF16", {R, S}, to_bf16_bytes(m27_b)},
    };
    std::vector<RawT> sushi_ts = mlx_ts;

    for (int p : {1, 2}) {
        const std::string pp = "pass." + std::to_string(p) + ".";
        const auto gs = rand_vec(S, rng, 0.05f);
        const auto gm_raw = rand_vec(S, rng, 0.05f);
        std::vector<float> gm_tanh(S);
        for (int i = 0; i < S; ++i) gm_tanh[i] = std::tanh(gm_raw[i]);
        mlx_ts.push_back({pp + "workspace_entry.gs_tanh", "F32", {hc, D}, to_f32_bytes(gs)});
        mlx_ts.push_back({pp + "workspace_entry.gm", "F32", {hc, D}, to_f32_bytes(gm_raw)});
        mlx_ts.push_back({pp + "workspace_entry.gm_tanh", "F32", {hc, D}, to_f32_bytes(gm_tanh)});
        sushi_ts.push_back({pp + "workspace_entry.gs_tanh", "F32", {hc, D}, to_f32_bytes(gs)});
        sushi_ts.push_back({pp + "workspace_entry.gm", "F32", {hc, D}, to_f32_bytes(gm_tanh)});

        for (int lid : {15, 27}) {
            const std::string mp = pp + "mixer." + std::to_string(lid) + ".";
            const auto g_raw = rand_vec(S, rng, 0.05f);
            const auto dk_raw = rand_vec(S, rng, 0.05f);
            std::vector<float> g_tanh(S), opdk_raw(S), opdk_tanh(S);
            for (int i = 0; i < S; ++i) {
                g_tanh[i] = std::tanh(g_raw[i]);
                opdk_raw[i] = 1.0f + dk_raw[i];
                opdk_tanh[i] = 1.0f + std::tanh(dk_raw[i]);
            }
            mlx_ts.push_back({mp + "gamma", "F32", {hc, D}, to_f32_bytes(g_raw)});
            mlx_ts.push_back({mp + "gamma_tanh", "F32", {hc, D}, to_f32_bytes(g_tanh)});
            mlx_ts.push_back({mp + "one_plus_dkappa", "F32", {hc, D}, to_f32_bytes(opdk_raw)});
            mlx_ts.push_back({mp + "one_plus_dkappa_tanh", "F32", {hc, D}, to_f32_bytes(opdk_tanh)});
            sushi_ts.push_back({mp + "gamma", "F32", {hc, D}, to_f32_bytes(g_tanh)});
            sushi_ts.push_back({mp + "one_plus_dkappa", "F32", {hc, D}, to_f32_bytes(opdk_tanh)});
        }
    }

    write_st(tmp_root / "mlx" / "loop_adapter_mlx.safetensors", mlx_ts);
    write_json(tmp_root / "mlx" / "loop_adapter_mlx.json", false);
    write_st(tmp_root / "sushi" / "loop_adapter_mlx.safetensors", sushi_ts);
    write_json(tmp_root / "sushi" / "loop_adapter_mlx.json", true);

    const auto wm = load_qwen4_loop_adapter((tmp_root / "mlx").string());
    const auto ws = load_qwen4_loop_adapter((tmp_root / "sushi").string());
    if (wm.entry_norm_s != ws.entry_norm_s || wm.entry_a_bf16 != ws.entry_a_bf16 ||
        wm.passes.size() != 2 || ws.passes.size() != 2 ||
        wm.passes[0].gm_eff != ws.passes[0].gm_eff ||
        wm.passes[1].mixer_gates[0].gamma_eff != ws.passes[1].mixer_gates[0].gamma_eff ||
        wm.passes[1].mixer_gates[1].one_plus_dkappa_eff != ws.passes[1].mixer_gates[1].one_plus_dkappa_eff) {
        std::fprintf(stderr, "FAIL loop_adapter_loader: mlx vs sushi_compat mismatch\n");
        throw std::runtime_error("loop loader check failed");
    }

    for (int r = 0; r < 2 * S; ++r)
        for (int c = 0; c < R; ++c)
            if (wm.entry_a_bf16[c * 2 * S + r] != qwen4_loop_detail::f32_to_bf16_rne(ea_t[r * R + c]))
                throw std::runtime_error("entry matrix transpose");
    if (wm.entry_norm_s.at(0) != ns_w.front() + 1.f ||
        !load_qwen4_loop_adapter((tmp_root / "mlx" / "loop_adapter_mlx.json").string(), 1).passes.empty() ||
        load_qwen4_loop_adapter((tmp_root / "sushi" / "loop_adapter_mlx.safetensors").string(), 2).passes.size() != 1)
        throw std::runtime_error("norm folding or pass override");

    // Verify LoRA-containing sidecar is cleanly rejected.
    auto bad_ts = sushi_ts;
    bad_ts.push_back({"coda.layers.28.self_attn.q_proj.a_t", "BF16", {D, 4}, to_bf16_bytes(rand_vec(D * 4, rng, 0.01f))});
    write_st(tmp_root / "lora_bad" / "loop_adapter_mlx.safetensors", bad_ts);
    write_json(tmp_root / "lora_bad" / "loop_adapter_mlx.json", true);
    bool threw = false;
    try {
        (void) load_qwen4_loop_adapter((tmp_root / "lora_bad").string());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    if (!threw) {
        std::fprintf(stderr, "FAIL loop_adapter_loader: expected rejection of LoRA-containing sidecar\n");
        throw std::runtime_error("loop loader check failed");
    }

    // Security regressions for untrusted safetensors / JSON sidecars (negative offset wraparound,
    // negative/overflow shape dims, and deeply nested JSON > 64).
    auto write_raw_st = [&](const fs::path& dir, const std::string& cfg_json,
                            const std::string& hdr_json, const std::string& payload) {
        fs::create_directories(dir);
        std::ofstream(dir / "loop_adapter_mlx.json") << cfg_json;
        std::ofstream sf(dir / "loop_adapter_mlx.safetensors", std::ios::binary);
        const uint64_t hl = hdr_json.size();
        sf.write(reinterpret_cast<const char*>(&hl), 8);
        sf.write(hdr_json.data(), (std::streamsize) hdr_json.size());
        sf.write(payload.data(), (std::streamsize) payload.size());
    };
    const std::string minimal_cfg =
        "{\"format\":\"looped_qwen_v4_mlx_prefolded\",\"num_passes\":2,\"core_start\":12,\"core_end\":28,"
        "\"hc_count\":4,\"hidden_size\":16,\"mixer_layers\":[15],\"mixer_source\":\"core_exit\","
        "\"s_hat_mode\":\"rms_match\",\"delta_rms_match\":true}";
    // (a) Negative data_offsets wraparound (poc_oob4)
    {
        const fs::path bad_dir = tmp_root / "bad_neg_off";
        std::string pad(128, 'A');
        std::string hdr = "{\"__metadata__\":{\"pad\":\"" + pad + "\"},"
                          "\"workspace_entry.norm_s.weight\":{\"dtype\":\"F32\",\"shape\":[64],"
                          "\"data_offsets\":[-257,-1]}}";
        write_raw_st(bad_dir, minimal_cfg, hdr, std::string(16, '\0'));
        bool rejected = false;
        try { (void) load_qwen4_loop_adapter(bad_dir.string()); } catch (const std::exception&) { rejected = true; }
        if (!rejected) {
            std::fprintf(stderr, "FAIL loop_adapter_loader: accepted negative safetensors data_offsets\n");
            throw std::runtime_error("loop loader check failed");
        }
    }
    // (b) Negative shape dims ([-1, -64])
    {
        const fs::path bad_dir = tmp_root / "bad_neg_shape";
        std::string hdr = "{\"workspace_entry.norm_s.weight\":{\"dtype\":\"F32\",\"shape\":[-1,-64],"
                          "\"data_offsets\":[0,256]}}";
        write_raw_st(bad_dir, minimal_cfg, hdr, std::string(256, '\0'));
        bool rejected = false;
        try { (void) load_qwen4_loop_adapter(bad_dir.string()); } catch (const std::exception&) { rejected = true; }
        if (!rejected) {
            std::fprintf(stderr, "FAIL loop_adapter_loader: accepted negative shape dimension\n");
            throw std::runtime_error("loop loader check failed");
        }
    }
    // (c) Deeply nested JSON (> 64 levels)
    {
        const fs::path bad_dir = tmp_root / "bad_deep_json";
        std::string deep = "{\"a\":" + std::string(80, '[') + "0" + std::string(80, ']') + "}";
        write_raw_st(bad_dir, minimal_cfg, deep, std::string(16, '\0'));
        bool rejected = false;
        try { (void) load_qwen4_loop_adapter(bad_dir.string()); } catch (const std::exception&) { rejected = true; }
        if (!rejected) {
            std::fprintf(stderr, "FAIL loop_adapter_loader: accepted deeply nested JSON\n");
            throw std::runtime_error("loop loader check failed");
        }
    }

    const auto invalid = tmp_root / "invalid";
    fs::create_directory(invalid);
    write_st(invalid / "loop_adapter_mlx.safetensors", mlx_ts);
    auto reject = [&](const std::string& json, int passes = 0) {
        std::ofstream(invalid / "loop_adapter_mlx.json") << json;
        try { (void) load_qwen4_loop_adapter(invalid.string(), passes); }
        catch (const std::runtime_error&) { return; }
        throw std::runtime_error("invalid loop config accepted");
    };
    const auto config = qwen4_loop_detail::read_text_file(tmp_root / "mlx" / "loop_adapter_mlx.json");
    reject(config, 4);
    for (const char* count : {"3.25", "4294967299", "2147483647", "3, \"num_passes\": 3"}) {
        auto changed = config;
        changed.replace(changed.find("3,"), 1, count);
        reject(changed);
    }
    for (auto& tensor : mlx_ts)
        if (tensor.name == "workspace_entry.entry_a_t") tensor.bytes.clear();
    write_st(invalid / "loop_adapter_mlx.safetensors", mlx_ts);
    reject(config, 1);
}

int main() try {
    const auto root = fs::temp_directory_path() / ("qwen4-loop-" + std::to_string(std::random_device{}()));
    if (!fs::create_directory(root)) throw std::runtime_error("cannot create temporary directory");
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{root};
    check(root);
    std::puts("Looped Qwen4 host loader: MLX, Sushi, transpose, overrides and malformed inputs OK");
    if (const char* dir = std::getenv("STRATA_TEST_LOOP_ADAPTER_DIR"); dir && *dir) {
        auto real = load_qwen4_loop_adapter(dir);
        std::printf("Local adapter: %d passes, %zu mixers, entry rank %d, mixer rank %d\n",
                    real.cfg.num_passes, real.mixers.size(), real.cfg.entry_rank, real.cfg.mixer_rank);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
