#pragma once

#include "gemma4.hpp"
#include "mmq.hpp"

namespace strata::poly {

// The GGUF uses adjacent rotary pairs on local layers and no turns on global layers.
void muse_head_norm(const float* x, const float* w, float* y, int dim, int heads, int rot, float theta,
                    int64_t pos, int rows, float eps, void* stream);

// Glimmer has the same two kinds of KV storage as Gemma, but a dense
// SwiGLU network, gated attention and no position rotation on full layers.
class MuseGlimmer final : public Gemma4 {
public:
    ~MuseGlimmer() override;
    bool neural_tree() const { return tree_weights_ != nullptr; }
    void stage_tree_prefix(const int32_t* history, int total, int n, int32_t token);
    void select_tree(const int32_t* prefix, int n, int32_t token, PolyTreeSpec& tree, int32_t* d);
    bool sees() const override { return false; }
    // Speculative writes have exactly max_block spare positions in the draft ring.
    bool can_burst_window() const override { return false; }
    bool batch_heads() const override { return false; }

private:
    struct Picks { int32_t tokens[8]; int8_t parents[8]; };
    float* tree_weights_ = nullptr;
    // Prefix upload precedes the draft. Consume the staged request exactly once.
    int staged_rows_ = 0;
    // Optional indexed projection of the draft only. Each stage supplies its own extra rows.
    int draft_base_ = 0, staged_vocab_ = 0;
    int32_t* draft_ids_ = nullptr;
    std::vector<uint8_t> draft_present_;
    std::vector<int32_t> draft_extra_;
    bool tree_ready_ = false, fuse_tree_ = false;
    int fused_tree_calls_ = 0;
    void queue_tree(int n);
    int32_t* tree_prefix_ = nullptr;
    Picks *tree_result_ = nullptr, *tree_host_ = nullptr;
    int tree_calls_ = 0, tree_forks_ = 0, tree_kept_ = 0, tree_moves_ = 0;
    bool shared_input_ = false, fragments8_ = false, draft_fragments_ = false;
    bool qkv8_ = false, pair8_ = false, pack8_ = false, post8_ = false;
    bool kv_split_ = false, draft_split_ = false;
    bool iq2_grid_ = false, direct_ = false, split_iq4_ = false;
    int64_t split_products_ = 0;
    int64_t direct_products_ = 0;
    int64_t packed_picks_ = 0;
    bool try_bitplane_picks(const float* h, int rows, Likeliest* out) override;
    bool tree_verify_active(int t) const override { return neural_tree() && t == 8; }
    void load_tree(const char* path);
    void commit_ro_verify_tree(int n, const PolyCommitPath& path) override;
    void* packed_x_ = nullptr;
    bool grid_enabled_ = false;
    std::unique_ptr<Mmq> prompt_mm_;
    void* prompt_x_ = nullptr;
    void project(const Dev& w, const float* x, float* y, int n, const void* xq = nullptr,
                 const Dev* second = nullptr, float* y2 = nullptr);
    void load_geometry() override;
    void load_layer(int il) override;
    void layer_head(Layer& layer, int il, int n) override;
    float embed_scale() const override { return 1.f; }
    void finish_logits(float* logits, int rows) override;

    // The Metal DS attention kernels handle 32 queries per KV head.
    // Four query heads share each KV head, leaving eight rows including the anchor.
    static constexpr int max_block = 8;
    bool own_blocks() const override { return !draft_layers_.empty(); }
    int draft_block_cap() const override { return max_block; }
    void load_block_drafter() override;
    void assign_scratch() override;
    int widest() const override;
    void capture(int il, int n);
    void encode(int n);
    void guess_block(int32_t token) override;

    struct DraftLayer {
        Dev q, k, v, out, up, gate, down, attn_proj, ffn_proj;
        const float *attn_norm, *ffn_norm, *q_norm, *k_norm, *attn_base, *ffn_base;
        uint16_t *keys, *values;
        long long* tags;
    };
    std::unique_ptr<Shards> assistant_;
    std::vector<DraftLayer> draft_layers_;
    std::vector<int> taps_;
    int mask_id_ = -1, draft_heads_ = 0, draft_kv_ = 0, draft_window_ = 0, draft_ring_ = 0;
    float draft_eps_ = 0, draft_theta_ = 0;
    Dev fusion_, selector_, prev_, next_code_;
    const float *enc_norm_ = nullptr, *final_norm_ = nullptr;
    float *features_ = nullptr, *dk_ = nullptr, *dv_ = nullptr, *dq_ = nullptr, *da_ = nullptr;
    float *mask_ = nullptr, *host_row_ = nullptr, *dynamic_ = nullptr, *part_ = nullptr;
    float *draft_logits_ = nullptr, *scores_ = nullptr, *partial_scores_ = nullptr, *projected_ = nullptr;
    int32_t *indices_ = nullptr, *partial_indices_ = nullptr;
    Likeliest* draft_picks_ = nullptr;

    std::vector<Dev> gates_;
    float logit_scale_ = 1.f;
};

}  // namespace strata::poly
