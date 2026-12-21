#pragma once

#include <memory>
#include <string>

namespace strata::poly {

// Nano's three-stream recurrence and latent experts currently support one
// sequence. The caller supplies the complete prompt for each new request.
struct NemoChonk {
    static constexpr int context = 2048;
    static constexpr int vocab = 262144;
    static constexpr int eos = 2;

    virtual ~NemoChonk() = default;
    virtual void reset() = 0;
    virtual void report() = 0;
    static constexpr int max_batch = 256;
    virtual void prefill(const int* ids, int count, int batch) = 0;
    virtual void step(int id, int pos) = 0;
    virtual const float* logits() = 0;
    virtual int greedy_pick() = 0;
    static constexpr int max_depth = 4;
    // Row zero is the pending anchor. Each proposal names an earlier row.
    struct DraftTree {
        int parent[max_depth+1]{};
        int branches = 0;
        int side_hits = 0;
        bool matched_eos = false;
    };
    virtual void propose(int anchor, int pos, int count, int* ids, DraftTree* tree) = 0;
    // Evaluates anchor + proposals. Commit only the anchor and accepted prefix.
    virtual int advance(const int* tokens, int n, int pos, int* emitted, DraftTree* tree) = 0;
    struct PrefillOptions {
        bool iq2s_tc = false, async_load = false, gpu_pick = false;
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
