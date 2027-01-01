// DeepSeek V4.1 Flash 1214. Resolve the profile before the normal parser and
// before any worker caches its process-local settings. No child executable.
#pragma once
#include "memory_snapshot.hpp"
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strata::poly {
struct Ds41Auto {
    std::vector<std::string> args;
    std::vector<char*> pointers;
    // The R2 process serves a single model. Set once before any worker starts.
    inline static bool rl40_candidate = false;
    int requested_context = 0;  // omitted, never a valid CLI value

    static void preset(const std::string& name, const std::string& value) {
        if (std::getenv(name.c_str())) return;
#ifdef _WIN32
        if (_putenv_s(name.c_str(), value.c_str()))
#else
        if (setenv(name.c_str(), value.c_str(), 0))
#endif
            throw std::runtime_error("cannot set " + name);
    }

    void configure(int& argc, char**& argv) {
        std::string model, draft, micro, mode = "auto";
        bool serve = false, dynamic = true;
        int workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
        std::vector<std::string> extra;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            const auto value = [&]() -> std::string {
                if (++i >= argc || !*argv[i]) throw std::invalid_argument("missing value for " + flag);
                return argv[i];
            };
            if (flag == "--auto") continue;
            if (flag == "--serve") serve = true;
            else if (flag == "--model") model = value();
            else if (flag == "--draft" || flag == "--ds41-draft") draft = value();
            else if (flag == "--micro" || flag == "--ds41-micro") micro = value();
            else if (flag == "--mode" || flag == "--ds41-mode") mode = value();
            else if (flag == "--no-dynamic-cache" || flag == "--ds41-no-dynamic-cache") dynamic = false;
            else if (flag == "--threads" || flag == "--expert-threads") {
                const auto n = value();
                const char* end = n.data() + n.size();
                const auto parsed = std::from_chars(n.data(), end, workers);
                if (parsed.ec != std::errc{} || parsed.ptr != end || workers < 1 || workers > 64)
                    throw std::invalid_argument("DS41 expert threads must be in 1..64");
            } else if (flag == "--max-context") {
                if (requested_context) throw std::invalid_argument("duplicate DS41 --max-context");
                const auto n = value();
                const char* end = n.data() + n.size();
                const auto parsed = std::from_chars(n.data(), end, requested_context);
                if (parsed.ec != std::errc{} || parsed.ptr != end || requested_context < 16 || requested_context > 1048576)
                    throw std::invalid_argument("DS41 --max-context must be an integer in 16..1048576, within the GGUF limit");
            } else if (flag == "--ram-experts-mib" || flag == "--vram-reserve-mib" ||
                       flag == "--pin-workers" || flag == "--host-budget-mib") {
                extra.push_back(flag);
                extra.push_back(value());
            } else throw std::invalid_argument("unsupported DS41 Auto option " + flag);
        }
        if (!serve || draft.empty())
            throw std::invalid_argument("DeepSeek 1214 requires --serve --auto --model FIRST.gguf --ds41-draft DSpark.gguf");
        // Core 0.26.11 passes the pinned B40 companion without a manual mode.
        const bool auto_micro = mode == "auto" && !micro.empty() &&
            !std::getenv("STRATA_POLY_DS41_MICRO_HEAD") &&
            !std::getenv("STRATA_POLY_DS41_MICRO_CAP") &&
            !std::getenv("STRATA_POLY_DS41_MICRO_PHASE");
        if (mode == "auto") mode = micro.empty() ? "full" : "b40";
        if (mode != "full" && ((mode != "b35" && mode != "b40") || micro.empty()))
            throw std::invalid_argument("DS41 expects full or b35/b40 with --ds41-micro");
        if (!std::filesystem::is_regular_file(std::filesystem::u8path(draft)))
            throw std::invalid_argument("missing DSpark GGUF");
        if (mode != "full" && !std::filesystem::is_regular_file(std::filesystem::u8path(micro)))
            throw std::invalid_argument("missing DS41 MICRO head");

        const auto set = [](const char* name, const std::string& v = "1") {
            preset(std::string("STRATA_POLY_DS41_") + name, v);
        };
        preset("STRATA_POLY_DS41", "1");
        preset("STRATA_B6_MMVQ_ROWS", "2");
        preset("STRATA_POLY_CPU_SPIN_US", "2500");
        preset("STRATA_ROUTE_TAIL_SKIP", "0");
        for (auto k : {"DRAFT_CACHE","DRAFT_PROFILE","EXPERT_RAM_TRACE","EXPERT_TRACE","GPU_BATCH",
                       "HYBRID","HYBRID_DOWN","HYBRID_GU","HYBRID_GU_HOT","IQ1M","IQ2","KEEP_DECODE",
                       "LONG","MATCH_DECODE","PERSIST","PREFILL_WIDE","RD09_ORDERED","RD10_LIGHT",
                       "RD11_INPUT_GUARD","RD12_REPLAY","TRANSFER_TRACE","VRAM_TRACE","AUTO_MEMORY",
                       "SCHEDULE","DRAFT_TWO","LEAN","DRAFT_FAST","MARKOV_PREFIX","NEW_GPU","NEW_PROMPT",
                       "PARALLEL_ENGRAM","PARALLEL_HEAD","GROUP_OUTPUT","PAIR_QKV","JOIN","ROUTE_SYNC",
                       "SHORT_ATTN","MIX_BLOCKS","PREFER_RESIDENT","BATCH_RESIDENT","SPARSE_ENGRAM",
                       "QUICK_GPU","R2_DEVICE_ACT","SKIP_VERIFY_SAMPLES"}) set(k);
        for (auto k : {"EXPERT_TILES","HYBRID_AHEAD","HYBRID_TRIPLES","PREFILL_RELEASE",
                       "RD11_TRIM","MICRO_COST"}) set(k, "0");
        set("DENSE","q4_0");
        set("TRUNK","q5_k");
        set("EXPERT_THREADS",std::to_string(workers));
        set("PREFILL_PAGES","slices");
        set("P_MIN","0.6");
        set("RD12_REUSE","2");
        set("DSPARK",draft);
        set("PRELOAD_PROFILE",":builtin:");
        // CPU dispatch selects by matrix format, even within a mixed pack.
        set("CPU_FAST","auto");
        if (mode == "full") set("FULL_SIX");
        else {
            set("MICRO_HEAD",micro);
            set("MICRO_CAP",mode.substr(1));
            set("MICRO_PHASE","both");
        }
        // The preloader checks the number of extra complete blocks that fit.
        // Keep explicit zeros, fixed placement and custom seed schedules.
        const auto* async = std::getenv("STRATA_POLY_DS41_ASYNC_SEED");
        if (dynamic && memory_auto() && (!async || std::strcmp(async,"1"))) {
            set("COMPACT");
            if (mode == "b40") {
                set("SEED_READAHEAD");
                set("EXPERT_READAHEAD");
                set("PARTIAL_PREFAULT");
                set("RECLAIM_SEED");
            }
        }
        if (mode == "b40" && dynamic) {
            set("VERIFY_SWAP");
            set("VERIFY_SWAP_EVERY","32");
            set("VERIFY_SWAP_MAX","16");
            set("VERIFY_SWAP_TOTAL","256");
        }
        rl40_candidate = auto_micro;
        args = {argv[0], "--model", model, "--serve", "--no-graphs",
                "--threads", std::to_string(workers), "--window", "6", "--no-gpu-experts", "--no-pool-uncached",
                "--prompt-batch", "64", "--stage-mib", "40", "--stage-read-mib", "0",
                "--conversation-cache-mib", "0", "--prompt-cache", "0", "--no-radix-prefix", "--lookup", "0"};
        if (requested_context) args.insert(args.end(), {"--max-context", std::to_string(requested_context)});
        if (std::find(extra.begin(), extra.end(), "--vram-reserve-mib") == extra.end())
            args.insert(args.end(), {"--vram-reserve-mib","1024"});
        args.insert(args.end(), extra.begin(), extra.end());
        for (auto& arg : args) pointers.push_back(arg.data());
        argc = int(pointers.size());
        pointers.push_back(nullptr);
        argv = pointers.data();
        std::fprintf(stderr, "strata-poly: DS41 Auto mode=%s threads=%d\n", mode.c_str(), workers);
    }
};
}  // namespace strata::poly
