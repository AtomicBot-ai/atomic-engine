#pragma once

#include "llama-android.h"
#include "llama-atomic.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <ctime>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" void ggml_android_profile_ops(int64_t * counters);

namespace qwen {
struct graph_profile {
    std::array<int64_t, GGML_OP_COUNT + 4> us{};
    explicit graph_profile(bool enabled) {
        if (enabled) { ggml_android_profile_ops(us.data()); }
    }
    ~graph_profile() { ggml_android_profile_ops(nullptr); }
    std::string take() {
        std::string result;
        for (int i = 0; i < 12; ++i) {
            auto best = std::max_element(us.begin(), us.end());
            if (*best == 0) { break; }
            int op = int(best - us.begin());
            static const char * labels[] = {"vocab", "shared", "router", "attention/SSM"};
            char item[96];
            std::snprintf(item, sizeof item, " %s %.3fs",
                          op >= GGML_OP_COUNT ? labels[op - GGML_OP_COUNT] : ggml_op_name(ggml_op(op)), *best * 1e-6);
            result += item;
            *best = 0;
        }
        us.fill(0);
        return result;
    }
};

using clock = std::chrono::steady_clock;
inline double seconds(clock::time_point start) {
    return std::chrono::duration<double>(clock::now() - start).count();
}

struct session {
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    ggml_backend_dev_t device = nullptr;
    std::string status;

    session(const char * path, int mib, const std::string & mode, int threads, int prompt_threads) {
        const auto start = clock::now();
        if (mib < 512 || mib > 32768) { throw std::runtime_error("Budget must be 512–32768 MiB"); }
        const bool full = mode == "Vulkan graph";
        const bool hybrid = mode == "Hybrid";
        if (!full && !hybrid && mode != "CPU" && mode != "Auto" && mode != "Vulkan") { throw std::runtime_error("Unknown backend"); }
        // Auto stays on the reference path until a phone has measured GPU results.
        if (full || hybrid || mode == "Vulkan") {
            auto reg = ggml_backend_reg_by_name("Vulkan");
            if (!reg || !ggml_backend_reg_dev_count(reg)) { throw std::runtime_error("Vulkan unavailable. Select CPU."); }
            device = ggml_backend_reg_dev_get(reg, 0);
        }
        ggml_backend_dev_t devices[] = {full ? device : nullptr, nullptr};
        auto params = llama_model_default_params();
        params.devices = devices;
        params.n_gpu_layers = full ? 999 : 0;
        params.no_host = true;
        params.memory_budget_size = size_t(mib) << 20;
        model.reset(llama_model_load_from_file(path, params));
        if (!model) { throw std::runtime_error("Model load failed. Check the file, memory budget and logcat."); }
        auto c = llama_context_default_params();
        c.n_ctx = c.n_batch = 1024;
        c.n_seq_max = 1;
        c.n_threads = std::clamp(threads, 1, 8);
        c.n_threads_batch = std::clamp(prompt_threads, 1, 8);
        c.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        c.type_k = c.type_v = GGML_TYPE_Q4_0;
        for (auto n : {32, 8}) {
            c.n_ubatch = n;
            ctx.reset(llama_android_init(model.get(), c, full ? nullptr : device, hybrid));
            if (ctx) { break; }
        }
        if (!ctx) { throw std::runtime_error("Context initialization failed. Check budget and backend support."); }
        char buf[256];
        std::snprintf(buf, sizeof buf, "%s experts | %d MiB | batch %u | load %.2f s",
                      device ? ggml_backend_dev_name(device) : "CPU", mib, llama_n_ubatch(ctx.get()), seconds(start));
        status = std::string(buf) + (full ? " | Vulkan graph" : " | CPU graph") + " | threads " + std::to_string(c.n_threads)
            + " | prompt threads " + std::to_string(c.n_threads_batch) + (hybrid ? " | Hybrid" : "");
#ifdef QWEN_DOTPROD
        status += " | ARM dot";
#endif
    }

    template<class Emit>
    std::string reply(const std::string & text, const std::atomic<bool> & stop, Emit emit, bool compare, int limit) {
        limit = std::clamp(limit, 1, 256);
        const auto start = clock::now();
        auto * vocab = llama_model_get_vocab(model.get());
        std::vector<llama_token> tokens(1024);
        int count = 0;
        auto append = [&](const std::string & part, bool special) {
            int n = llama_tokenize(vocab, part.data(), int(part.size()), tokens.data() + count,
                                   int(tokens.size()) - count, count == 0, special);
            if (n < 0) { throw std::runtime_error("Prompt exceeds the 1024-token context"); }
            count += n;
        };
        append("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", true);
        append(text, false);
        const int end = count;
        append("<|im_end|>\n<|im_start|>assistant\n<think></think>", true);
        if (count >= 1024) { throw std::runtime_error("Leave room for the reply"); }
        llama_memory_clear(llama_get_memory(ctx.get()), false);
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        if (!batch) { throw std::runtime_error("Batch allocation failed"); }
        auto add = [&](llama_token token, llama_pos pos, bool logits) {
            int i = llama_batch_ext_add_token(batch.get(), 0, token);
            if (i < 0) { throw std::runtime_error("Batch full"); }
            llama_batch_ext_set_pos(batch.get(), i, &pos);
            llama_batch_ext_set_output_logits(batch.get(), i, logits);
        };
        auto stats = [&] {
            llama_expert_streaming_data s{};
            if (!llama_get_expert_streaming_stats(ctx.get(), &s)) { throw std::runtime_error("Streaming counters unavailable"); }
            return s;
        };
        if (compare) { llama_expert_profile_set(ctx.get(), true); }
        auto cpu_seconds = [] {
            timespec t{};
            clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
            return double(t.tv_sec) + t.tv_nsec * 1e-9;
        };
        const double cpu_start = compare ? cpu_seconds() : 0;
        graph_profile graph(compare);
        const auto before = stats();
        auto decode = [&] {
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                throw std::runtime_error("Decode failed. Reload or select CPU.");
            }
            llama_batch_ext_clear(batch.get());
        };
        // Check cancellation between microbatches without interrupting active leases.
        for (int i = 0; i < count; ++i) {
            add(tokens[i], i, i + 1 == count);
            if ((i + 1) % llama_n_ubatch(ctx.get()) == 0 || i + 1 == count) {
                if (stop) { return "Stopped"; }
                decode();
            }
        }
        const double prefill = seconds(start);
        const auto prompt = stats();
        if (device && prompt.submissions == before.submissions) {
            throw std::runtime_error("No Vulkan expert submissions. Discard this run.");
        }
        llama_expert_profile_data pre{};
        double cpu_prompt = 0;
        std::string first_logits, prompt_ops;
        if (compare) {
            llama_expert_profile_get(ctx.get(), &pre);
            cpu_prompt = cpu_seconds();
            prompt_ops = graph.take();
            auto * logits = llama_get_logits_ith(ctx.get(), -1);
            if (!logits) { throw std::runtime_error("Missing logits"); }
            first_logits.assign(reinterpret_cast<const char *>(logits), llama_vocab_n_tokens(vocab) * sizeof(float));
        }
        std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(), llama_sampler_free);
        double first = 0, last = 0, window = 0;
        std::string intervals;
        int generated = 0;
        std::string answer;
        while (!stop && generated < std::min(limit, 1024 - count)) {
            auto t = llama_sampler_sample(sampler.get(), ctx.get(), -1);
            if (t == tokens[end] || llama_vocab_is_eog(vocab, t) || (llama_vocab_get_attr(vocab, t) & LLAMA_TOKEN_ATTR_CONTROL)) { break; }
            last = seconds(start);
            if (!generated) { first = last; }
            char piece[256];
            int n = llama_token_to_piece(vocab, t, piece, sizeof piece, 0, false);
            if (n < 0) {
                std::vector<char> large(-n);
                n = llama_token_to_piece(vocab, t, large.data(), large.size(), 0, false);
                if (n < 0) { throw std::runtime_error("Invalid token piece"); }
                answer.append(large.data(), n);
            } else { answer.append(piece, n); }
            ++generated;
            char live[384];
            std::snprintf(live, sizeof live, "%s\nTTFT %.2f s | %d tokens | %.2f tok/s",
                          status.c_str(), first, generated, last > first ? (generated - 1) / (last - first) : 0);
            emit(answer, false, live);
            if (generated == 1) { window = first; }
            if ((generated - 1) % 32 == 0 && last > window) {
                char rate[32];
                std::snprintf(rate, sizeof rate, " %.2f", 32 / (last - window));
                intervals += rate;
                window = last;
            }
            if (stop || generated == std::min(limit, 1024 - count)) { break; }
            add(t, count + generated - 1, true);
            decode();
            if (compare && generated == 1) {
                const auto * data = reinterpret_cast<const unsigned char *>(llama_get_logits_ith(ctx.get(), -1));
                if (!data) { throw std::runtime_error("Missing decode logits"); }
                uint64_t hash = 14695981039346656037ULL;
                for (size_t i = 0; i < first_logits.size(); ++i) { hash = (hash ^ data[i]) * 1099511628211ULL; }
                prompt_ops += "\nFirst decode logits FNV64 " + std::to_string(hash);
            }
        }
        if (!generated && !stop) { throw std::runtime_error("Empty reply"); }
        if (compare && !stop) { emit(first_logits, true, ""); }
        const auto after = stats();
        char result[768];
        std::snprintf(result, sizeof result,
            "%s%s | prompt %d (%.2f tok/s) | TTFT %.3f s | %d tokens | %.3f tok/s\n"
            "Engine %.0f MiB (peak %.0f) | expert reads %.1f MiB | hits %llu | misses %llu | submissions %llu",
            stop ? "Stopped | " : "", status.c_str(), count, count / prefill, first, generated,
            last > first ? (generated - 1) / (last - first) : 0,
            after.used / 1048576., after.high_water / 1048576., (after.logical_read_bytes - before.logical_read_bytes) / 1048576.,
            (unsigned long long)(after.hits - before.hits), (unsigned long long)(after.misses - before.misses),
            (unsigned long long)(after.submissions - before.submissions));
        std::string summary = result;
        if (compare) {
            llama_expert_profile_data profile{};
            if (llama_expert_profile_get(ctx.get(), &profile)) {
                auto phase = [&](const char * name, double wall, double cpu, uint64_t projection,
                                 uint64_t read, uint64_t compute, uint64_t bytes) {
                    char line[320];
                    std::snprintf(line, sizeof line,
                        "\n%s wall %.3f s, process CPU %.2f s, experts %.3f s (reads %.3f s, %s %.3f s), %.1f MiB",
                        name, wall, cpu, projection * 1e-9, read * 1e-9, device ? "GPU phase" : "CPU math",
                        compute * 1e-9, bytes / 1048576.);
                    summary += line;
                };
                phase("Prompt", prefill, cpu_prompt - cpu_start, pre.projection_ns, pre.read_ns, pre.compute_ns,
                      prompt.logical_read_bytes - before.logical_read_bytes);
                phase("Decode", last - first, cpu_seconds() - cpu_prompt, profile.projection_ns - pre.projection_ns,
                      profile.read_ns - pre.read_ns, profile.compute_ns - pre.compute_ns,
                      after.logical_read_bytes - prompt.logical_read_bytes);
                if (device) {
                    // Host wall times. Submit and wait are nested in the GPU phase.
                    auto detail = [&](const char * name, const llama_expert_profile_data & end,
                                      const llama_expert_profile_data & start, uint64_t submissions) {
                        char line[448];
                        std::snprintf(line, sizeof line,
                            "\n%s Vulkan host ms | graphs %llu | acquire %.1f (read %.1f, allocation %.1f, upload %.1f)"
                            " | setup %.1f | input %.1f | submit %.1f | wait %.1f | readback %.1f | scatter %.1f",
                            name, (unsigned long long) submissions,
                            (end.acquire_ns-start.acquire_ns)*1e-6, (end.read_ns-start.read_ns)*1e-6,
                            (end.allocation_ns-start.allocation_ns)*1e-6, (end.upload_ns-start.upload_ns)*1e-6,
                            (end.graph_setup_ns-start.graph_setup_ns)*1e-6, (end.input_ns-start.input_ns)*1e-6,
                            (end.submit_ns-start.submit_ns)*1e-6, (end.wait_ns-start.wait_ns)*1e-6,
                            (end.readback_ns-start.readback_ns)*1e-6, (end.scatter_ns-start.scatter_ns)*1e-6);
                        summary += line;
                    };
                    detail("Prompt", pre, {}, prompt.submissions - before.submissions);
                    detail("Decode", profile, pre, after.submissions - prompt.submissions);
                    summary += "\nDecode joins " + std::to_string(profile.android_joins - pre.android_joins)
                        + " | exposed wait ms " + std::to_string((profile.android_join_ns - pre.android_join_ns) / 1000000)
                        + " | expert dispatches " + std::to_string(profile.android_dispatches - pre.android_dispatches)
                        + " | GPU timestamp ms " + std::to_string((profile.gpu_command_ns - pre.gpu_command_ns) / 1000000)
                        + " over " + std::to_string(profile.gpu_timed_submissions - pre.gpu_timed_submissions) + " graphs"
                        + " | grouped SwiGLU " + std::to_string(profile.android_grouped - pre.android_grouped)
                        + " | advice ms " + std::to_string((profile.android_advice_ns - pre.android_advice_ns) / 1000000);
                }
            }
            summary += "\nPrompt ops" + prompt_ops + "\nDecode ops" + graph.take();
            llama_expert_profile_set(ctx.get(), false);
        }
        if (!intervals.empty()) { summary += "\n32-token intervals (tok/s)" + intervals; }
        return summary;
    }
};
}
