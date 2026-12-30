#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace strata::poly {

namespace nano_auto { struct Inputs; }
struct MemorySnapshot;

// Nano's three-stream recurrence and latent experts currently support one
// sequence. The caller supplies the complete prompt for each new request.
struct NemoChonk {
    static constexpr int context = 2048;
    static constexpr int max_batch = context;
    // Positions use signed 32-bit indices. Leave space for a final padded
    // batch, draft block and kernel grid rounding. GGUF sets the window.
    static constexpr int max_context = INT32_MAX - max_batch;
    static constexpr int vocab = 262144;
    static constexpr int eos = 2;

#ifdef STRATA_GPU_METAL
    // Stop updating draft features and KV until the next reset.
    virtual void suspend_draft() = 0;
    virtual bool has_draft_state() const = 0;
    // Only committed inputs may be reused. A pending output is not an input yet.
    virtual int resume(const int* ids, int count, bool need_draft) = 0;
    virtual void remember(const int* ids, int delivered, int committed) = 0;
    static nano_auto::Inputs inspect(const std::string& path, int depth = 0, bool dflash = false,
                                     bool chat_cache = false, int requested = 0);
#else
    static nano_auto::Inputs inspect(const std::string& path);
#endif
    virtual ~NemoChonk() = default;
    virtual void reset() = 0;
    virtual void report() = 0;
    virtual void memory_snapshot(MemorySnapshot& s) const = 0;
    // Owner thread only, between requests. Needs are byte deficits.
    virtual bool memory_balance(uint64_t host_need, uint64_t gpu_need, bool allow_growth) = 0;
    // A STOP belongs to requests read before it, even when another GEN is already queued.
    // Return the number of prompt tokens processed before cancellation.
    virtual int prefill(const int* ids, int count, int batch,
                        const std::atomic<uint64_t>* stops, uint64_t epoch) = 0;
    virtual void step(int id, int pos) = 0;
    virtual const float* logits() = 0;
    virtual int greedy_pick() = 0;
    static constexpr int max_depth = 4;
    // Row zero is the pending anchor. Each proposal names an earlier row.
    struct DraftTree {
        int parent[max_depth+1]{};
#ifdef STRATA_GPU_METAL
        int nodes = 0; // probability pruning can exhaust the frontier early
#endif
        int branches = 0;
        int side_hits = 0;
        bool matched_eos = false;
    };
    virtual void propose(int anchor, int pos, int count, int* ids, DraftTree* tree) = 0;
    // Evaluates anchor + proposals. Commit only the anchor and accepted prefix.
    virtual int advance(const int* tokens, int n, int pos, int* emitted, DraftTree* tree) = 0;
    struct PrefillOptions {
        int context_length = context;
#ifdef STRATA_GPU_METAL
        bool chat_cache = false;
#endif
        uint64_t working_set_limit = 0;
        bool iq2s_tc = false, async_load = false, gpu_pick = false, mx_prefill = false;
        bool deterministic = false, auto_iq = false;
    };
    struct CpuOptions {
        int threads = 0, limit = 0;
        bool profile = false, fused = false, vnni = false, skip_zero = false, adaptive = false;
    };
    static std::unique_ptr<NemoChonk> open(const std::string& path, int capacity, int depth,
                                           const std::string& draft_path, bool staged, bool cache, CpuOptions cpu,
                                           PrefillOptions prefill);
};

}  // namespace strata::poly
