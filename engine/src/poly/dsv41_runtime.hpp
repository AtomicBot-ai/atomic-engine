// Dedicated single-process worker. The public contract consists of model
// paths and the existing text token stream. No research environment needed.
#pragma once

#include "dsv41_memory_plan.hpp"
#include "dsv41_turn_options.hpp"
#include "strata/poly/cpu_topology.hpp"
#include <windows.h>
#include <bcrypt.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {
class Runtime1214 {
    std::vector<std::string> options;
    std::vector<char*> args;

    static void set(const char* key, const char* value) {
        const std::string name = std::string("STRATA_POLY_DS41") + key;
        if (_putenv_s(name.c_str(), value) != 0)
            throw std::runtime_error("cannot set 1214 runtime options");
    }
    static void require_file(const std::filesystem::path& path, uint64_t bytes) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec) ||
            std::filesystem::file_size(path, ec) != bytes || ec)
            throw std::runtime_error("missing or wrong size: " + path.filename().string());
    }
    // Only the small sidecars are hashed at startup. The model manager
    // verifies GGUF digests on installation, outside the request path.
    static void sidecar(const char* path, size_t bytes, const char* digest) {
        require_file(path, bytes);
        std::vector<unsigned char> data(bytes);
        std::ifstream in(path, std::ios::binary);
        if (!in.read(reinterpret_cast<char*>(data.data()), data.size()))
            throw std::runtime_error("cannot read 1214 sidecar");
        BCRYPT_ALG_HANDLE alg = nullptr;
        if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0)
            throw std::runtime_error("cannot open SHA-256 provider");
        unsigned char result[32];
        const auto status = BCryptHash(alg, nullptr, 0, data.data(), ULONG(bytes), result, 32);
        BCryptCloseAlgorithmProvider(alg, 0);
        if (status < 0) throw std::runtime_error("cannot verify 1214 sidecar");
        const char* hex = "0123456789abcdef";
        for (auto v : result) {
            if (hex[v >> 4] != *digest++ || hex[v & 15] != *digest++)
                throw std::runtime_error("unexpected 1214 sidecar: " + std::filesystem::path(path).filename().string());
        }
    }
    static std::filesystem::path binary_dir() {
        std::wstring name(32768, L'\0');
        const DWORD size = GetModuleFileNameW(nullptr, name.data(), DWORD(name.size()));
        if (!size || size >= name.size()) return {};
        name.resize(size);
        return std::filesystem::path(name).parent_path();
    }
    // Never search PATH or the worker's session directory. Keep explicit
    // paths strict. A missing or mismatched optional asset disables only
    // the optimization that needs it.
    static std::string optional_asset(const std::filesystem::path& dir, const char* file,
                                      size_t bytes, const char* digest) {
        if (dir.empty()) return {};
        try {
            const auto path = (dir / file).string();
            sidecar(path.c_str(), bytes, digest);
            return path;
        } catch (const std::runtime_error&) {
            std::fprintf(stderr, "DS41_TURN_SKIP asset=%s reason=unavailable_or_invalid\n", file);
            return {};
        }
    }
    static void weights(const char* path) {
        const std::filesystem::path model(path);
        const std::string prefix = "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-0000";
        if (model.filename() != prefix + "1-of-00007.gguf")
            throw std::runtime_error("expected the first 1214 GSQ-RCO IQ2_XXS shard");
        constexpr uint64_t sizes[] = {5779232, 455086304, 110595290592, 37857465952,
                                      37282531776, 36755743168, 26039645760};
        for (int i = 0; i < 7; ++i)
            require_file(model.parent_path() / (prefix + std::to_string(i + 1) + "-of-00007.gguf"), sizes[i]);
    }

public:
    bool start(int& argc, char**& argv) {
        if (argc == 2 && !std::strcmp(argv[1], "--ds1214-info")) {
            std::puts(R"({"model":"1214-GSQ-RCO-IQ2_XXS","runtime":1,"backend":"cuda","profile":"R2","context":8192,"auto":true,"turn_auto":true,"snapshot_last":true,"turn_profile":true,"turn_net":"D41TN001","micro_cap":35,"impact_probe":false})");
            return false;
        }
        if (argc < 5 || std::strcmp(argv[1], "--ds1214-auto"))
            throw std::invalid_argument("usage: atomic-1214 --ds1214-auto MODEL DSPARK MICRO [EXPERT_PROFILE] "
                                        "[--baseline | --snapshot-last | --turn-profile | --turn-net FILE | --physical-workers]");
        const auto turn = Ds41TurnOptions::parse(argc-5, argv+5);
        // Experimental switches may change tokens, create dumps, or spend
        // reserved memory. Do not mix them with a fixed release profile.
        for (auto it = _environ; it && *it; ++it)
            if (!_strnicmp(*it, "STRATA_", 7))
                throw std::invalid_argument("clear inherited STRATA_* settings before starting Auto");
        weights(argv[2]);
        require_file(argv[3], 8506279680ULL);
        sidecar(argv[4], 583356, "59d18299467d1a79f02b4c857a66101bbc2be816a7cee8ab4191d318d0196934");
        constexpr auto profile_sha = "44fb8ea94ba449b1eb2218e867453ff432613ac7fa285ba7087bd683296c97e2";
        constexpr auto net_sha = "d89379e854f4bea2820d60803880d696baebc1c786420afdf1cfe55b1d280ebc";
        std::string profile, net;
        if (turn.profile) {
            sidecar(turn.profile, 40 * 384 * 4, profile_sha);
            profile = turn.profile;
        } else if (turn.automatic()) {
            profile = optional_asset(binary_dir(), "expert-profile-ds4.bin", 40 * 384 * 4, profile_sha);
        }
        if (turn.net) {
            sidecar(turn.net, 123588, net_sha);
            net = turn.net;
        } else if (turn.automatic() && !profile.empty()) {
            net = optional_asset(std::filesystem::absolute(profile).parent_path(), "turnnet.bin", 123588, net_sha);
        }
        const bool adapt = !profile.empty() && (turn.automatic() || turn.adapt);

        MEMORYSTATUSEX host{};
        host.dwLength = sizeof(host);
        if (!GlobalMemoryStatusEx(&host)) throw std::runtime_error("cannot read host RAM");
        const auto floor = ds41_budget::auto_floor(host.ullTotalPhys, host.ullAvailPhys);
        if (!floor) throw std::runtime_error("insufficient free RAM for the 1214 reserve");
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count != 1)
            throw std::runtime_error("expose one CUDA device to the worker");
        cudaDeviceProp dev{};
        if (cudaGetDeviceProperties(&dev, 0) != cudaSuccess || dev.major * 10 + dev.minor < 75)
            throw std::runtime_error("1214 requires CUDA compute capability 7.5 or later");

        // Publish the immutable R2 recipe before any engine option is read.
        // Leave final placement to cudaMemGetInfo after dense, KV and prompt allocation.
        set("", "1");
        for (const char* name : {
                 "_AUTO_MEMORY", "_DRAFT_CACHE", "_DRAFT_PROFILE", "_EXPERT_RAM_TRACE",
                 "_EXPERT_TRACE", "_GPU_BATCH", "_HYBRID", "_HYBRID_DOWN", "_HYBRID_GU",
                 "_HYBRID_GU_HOT", "_IQ1M", "_IQ2", "_KEEP_DECODE", "_LONG", "_MATCH_DECODE",
                 "_PERSIST", "_PREFILL_WIDE", "_RD09_ORDERED", "_RD10_LIGHT", "_RD11_INPUT_GUARD",
                 "_RD12_REPLAY", "_SCHEDULE", "_TRANSFER_TRACE", "_VRAM_TRACE"})
            set(name, "1");
        for (const char* name : {"_ATTN_STREAM", "_EXPERT_TILES", "_HYBRID_TRIPLES",
                                 "_MICRO_COST", "_PREFILL_RELEASE", "_RD11_TRIM"})
            set(name, "0");
        set("_IO_KEEP", "auto");
        set("_DENSE", "q4_0");
        set("_EXPERT_PAGES", "slices");
        const auto topo = detect_win32_cpu_topology();
        const int workers = turn.workers(topo.total_logical, topo.physical_cores,
                                         int(std::thread::hardware_concurrency()));
        set("_EXPERT_THREADS", std::to_string(workers).c_str());
        set("_HYBRID_AHEAD", "2");
        set("_MICRO_CAP", "35");
        set("_MICRO_PHASE", "both");
        set("_PREFILL_PAGES", "slices");
        set("_P_MIN", "0.5");
        set("_RD12_REUSE", "2");
        set("_TRUNK", "q5_k");
        set("_DSPARK", argv[3]);
        set("_MICRO_HEAD", argv[4]);
        if (!profile.empty()) set("_PRELOAD_PROFILE", profile.c_str());
        if (turn.last_checkpoint()) set("_RD12_LAST", "1");
        if (adapt) set("_ADAPT", "1");
        if (!net.empty()) {
            set("_TURN_NET", net.c_str());
            if (turn.automatic()) set("_TURN_AUTO", "1");
        }
        std::fprintf(stderr, "DS41_TURN snapshot=%d adapt=%d net=%d workers=%d auto=%d cores=%d\n",
                     int(turn.last_checkpoint()), int(adapt), int(!net.empty()), workers,
                     int(turn.automatic()), topo.physical_cores);

        options = {argv[0], "--model", argv[2], "--serve", "--max-context", "8192",
                   "--no-graphs", "--threads", "8", "--window", "6", "--no-gpu-experts",
                   "--no-pool-uncached", "--vram-reserve-mib", "1024", "--prompt-batch", "64",
                   "--stage-mib", "40", "--stage-read-mib", "0", "--conversation-cache-mib", "0",
                   "--prompt-cache", "0", "--no-radix-prefix", "--conversation-cache-min-free-mib",
                   std::to_string(floor / ds41_budget::MiB), "--lookup", "0"};
        for (auto& opt : options) args.push_back(opt.data());
        argc = int(args.size());
        args.push_back(nullptr);
        argv = args.data();
        return true;
    }
};
}  // namespace strata::poly
