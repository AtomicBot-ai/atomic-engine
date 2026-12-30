// src/poly/deepseek4.hpp - DeepSeek V4 Flash (llama.cpp architecture "deepseek4").
//
// 43 layers with four residual streams joined by hyper-connections, as GLM 5.3 Flash's.  A layer's attention has
// one key head of 512 values that is its value too, and reads the last 128 positions' rows as they are.  Most
// layers also read rows that a compressor made of several positions each: 128 to one, all of them, or 4 to one,
// as many of those as an indexer picks.  Every layer's FFN is routed experts beside a shared one; the first layers
// route by the token alone.
#pragma once

#include "engine.hpp"
#include "strata/poly/kernels.hpp"

#include <vector>
#ifdef STRATA_DS41_R2_CUDA
#include <thread>
#endif

namespace strata::poly {

struct Dsv41Hybrid;
struct Dsv41Attention;

class DeepSeek4 final : public Engine {
public:
#ifdef STRATA_DS41_R2_CUDA
    void spark_workspace(bool direct,bool grow);
    void spark_draft_prefix(int32_t token, int offered, float min_prob);
    bool service_idle_seed(bool resume);
#endif
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    void begin_step(const int32_t* tokens, int n) override;
    bool reads_by_layer() const override { return !v41_; }
    size_t recurrent_floats() const override { return 0; }
    size_t extra_bytes() const override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override;
    void layer_head(Layer& L, int il, int n) override;
    void dense_head(Layer& L, int il, int n, int stride, int row);
    bool grouped_verify(int n) const {
        return v41_ && block_guess_ && windowed_ && n > 1;
    }
    void router_scores(const Layer& L, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void shift_rows(ptrdiff_t by) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    int head_key(int il, int n) const override;

private:
    /// A compressor: its weights, and the rows of the positions whose block is not done yet, in two rings.
    struct Squeeze {
        Dev wkv, wgate, ape, norm;
        float* kv = nullptr;      ///< ring_ rows of width values
        float* score = nullptr;
        int dim = 0, width = 0;   ///< a compressed row's values; a position's (2 * dim with the overlap)
    };
    /// A layer's weights beside the ones every architecture has (Layer), and its caches.
    struct Block {
        int ratio = 0;   ///< V4: 0 (none), 4 or 128. V4.1: 0, 1 or 2.
        int source = -1; ///< V4.1: layer whose compressed rows this layer reads
        int engram = -1;
        Dev eg_kv, eg_gate;
        Dev hc_attn_fn, hc_attn_scale, hc_attn_base, hc_ffn_fn, hc_ffn_scale, hc_ffn_base;
        Dev q_a, q_a_norm, q_b, wkv, kv_norm, wo_a, wo_b, sinks;
        Squeeze comp, idx;   ///< the attention's compressor; the indexer's (4 to one only)
        Dev idx_q_b, idx_proj;
        Dev idx_k, idx_k_norm;
        int index_layer = -1;  ///< 1214: this layer publishes a new selection, -1 reuses the last one
        uint16_t* raw = nullptr;    ///< raw_ring_ rows of the last positions, fp16
        uint16_t* rows = nullptr;   ///< a compressed row a block of ratio positions, fp16
        uint16_t* keys = nullptr;   ///< the indexer's key of each 4-to-1 row, fp16
        int ring = 0;               ///< the compressors' ring rows
        Rope rope;                  ///< the queries' and keys' turn
        std::vector<float> probs_b;      ///< what the routing adds to each expert's score before it picks
        Dev probs_b_dev;                 ///< the same on the card, when the file has it
        std::vector<int32_t> by_token;   ///< a hash layer's experts, n_used_ a token; empty in the others
    };

    bool batch_heads() const override { return !v41_; }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    std::shared_ptr<Dsv41Attention> attn_stage_;
#ifdef STRATA_DS41_R2_CUDA
    void warm_host();
    std::vector<std::jthread> host_readers_;
#endif
    void prefetch_layer(int il, int n) override;
    Dev attention_weight(int il, const char* name, int in, int out, int part);
    struct SparkLayer {
        Block block;
        Dev attn_norm, ffn_norm, router, shared_gate, shared_up, shared_down;
        const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
    };
    struct Spark {
        std::shared_ptr<Shards> file;
        bool mre = false;
        int expert_type = 39;  // MXFP4 in the original companion.
        bool plan_hybrid = false;
        std::shared_ptr<Dsv41Hybrid> hybrid;
        SparkLayer layers[3];
        Dev fc, encoder_norm, norm, w1, w2;
        // Packed CPU matrices own the bytes that their Dev views point into.
        std::vector<std::unique_ptr<uint8_t[]>> packed;
        void* fc_q8 = nullptr;
        size_t stage_bytes = 0, transferred = 0;
        // A Dev may have a persistent copy of its packed host bytes. The
        // source pointer stays valid for the lifetime of the owning packed buffer.
        struct Copy { const void* src; void* gpu; };
        std::vector<Copy> copies;
        bool plan_cache = false, profile = false, use_cache = false;
        // While decoding, leave room to allocate the next prompt layout
        // before retiring the live six-row buffers.
        size_t workspace_margin = size_t(128) << 20;
        size_t saved = 0;
        int staged = 0, hits = 0;
        double copy_ms = 0, sync_ms = 0, experts_ms = 0, embed_ms = 0;
        std::vector<float> confidence;
        float *features = nullptr, *hidden = nullptr, *router = nullptr, *cpu = nullptr;
        float *h_router = nullptr, *h_x = nullptr, *h_cpu = nullptr;
        void* stage = nullptr;
        int captured = 0, injected = 0;
#ifdef STRATA_DS41_R2_CUDA
        int markov_limit = 0;  // zero means the caller needs all five predictions
        float markov_min = 0.f;
#endif
        int stride = 0;
        float eps = 0;
    } spark_;
    void on_reset() override { spark_.captured = spark_.injected = 0; }
    void on_after_keep(int64_t pos) override {
        // Never expose rejected feature rows to a later RD12 checkpoint.
        if (long41_ && spark_.file && spark_.captured > pos) spark_.captured = int(pos);
    }
    void on_loaded() override;
    void load_block_drafter() override;
    bool own_blocks() const override { return !!spark_.file; }
    int draft_block_cap() const override { return own_blocks() ? 5 : Engine::draft_block_cap(); }
    void guess_block(int32_t token) override;
    void spark_cache();
    void spark_hybrid();
    void spark_sync(const char* label);
    Dev spark_stage(Dev w);
    void spark_ffn(SparkLayer& b);
#endif
    void geometry41();
    // Only one sequence. The selected rows and shortlist span several layers,
    // so they cannot alias the attention/MLP scratch reused between layers.
    bool long41_ = false;
    int32_t *shortlist_ = nullptr, *slots_ = nullptr;
    uint16_t *stage41_ = nullptr, *short_keys_ = nullptr;
    float *latent41_ = nullptr, *ik41_ = nullptr, *max41_ = nullptr;
    void index41(Block& B, int64_t pos, int n);
    void collapse(Block& B, int il, bool attention, int n);
    bool v41_ = false;
    std::vector<int> sources_, eg_index_;
    // PLE layout in 1214: 3 orders x 8 heads x 256 columns, one table shared by both layers.
    static constexpr int kOrders = 3, kHeads = 8, kCols = 256, kWidth = kOrders * kHeads * kCols;
    const uint8_t* eg_table_ = nullptr;
    size_t eg_stride_ = 0;
    uint32_t eg_type_ = 0;
    int32_t eg_pad_ = 0;
    std::vector<int32_t> eg_map_, eg_history_;
    std::vector<uint64_t> eg_mul_, eg_offset_, eg_mod_;
    float *eg_host_ = nullptr, *eg_input_ = nullptr, *eg_kv_ = nullptr;
    float *attn_pre_ = nullptr, *ffn_pre_ = nullptr;
    void attention(Block& B, int64_t pos, int n);
    void squeeze(Block& B, Squeeze& S, int64_t pos, int n);
    const float* project_groups(const Dev& wa, int n);
    void pair(const Dev& a, const Dev& b, float* ya, float* yb, int n);
    size_t layer_extra(const Block& B) const;
    int keep_rows(const Block& B) const;

    std::vector<Block> blocks_;   ///< one a layer of layers_
    std::vector<int> ratio_;      ///< each layer's compress ratio, from the metadata

    int n_head_ = 0, head_dim_ = 0, n_rot_ = 0, window_ = 0;
    int q_rank_ = 0, o_groups_ = 0, o_rank_ = 0;
    int idx_heads_ = 0, idx_dim_ = 0, idx_top_k_ = 0;
    int sinkhorn_ = 0, hash_layers_ = 0;
    int raw_ring_ = 0;   ///< rows of a layer's raw ring: the window and a call's tokens
    float hc_eps_ = 0, w_scale_ = 1;
    bool w_norm_ = false;
    Rope rope_raw_;      ///< the turn of the layers without compressed rows
    Rope rope_comp_;     ///< the compressed layers', the compressed rows' and the indexer's turn
    int score_stride_ = 0, score_rows_ = 0;   ///< one token's indexer scores, and the tokens score_ holds at once
    Dev hc_head_fn_, hc_head_scale_, hc_head_base_;

    // device scratch
    float *mix_ = nullptr, *hcw_ = nullptr;
    float *t1_ = nullptr, *qr_ = nullptr, *q_ = nullptr, *kv_ = nullptr, *att_ = nullptr, *ag_ = nullptr,
          *oa_ = nullptr, *ob_ = nullptr;
    float *ckv_ = nullptr, *cscore_ = nullptr;
    float *iq_ = nullptr, *iw_ = nullptr, *score_ = nullptr;
    int32_t* sel_ = nullptr;
};

}  // namespace strata::poly
