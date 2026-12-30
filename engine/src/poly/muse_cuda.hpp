#pragma once

#include "gemma4.hpp"
#include "mmq.hpp"
#if defined(STRATA_MUSE_CUDA)
#include "muse_cpu.hpp"
#include "muse_tree.hpp"
#include "muse_overlap.hpp"
#include <array>
#include <map>
#include <tuple>
#endif

namespace strata::poly {

struct MemorySnapshot;

// The GGUF uses adjacent rotary pairs on local layers and no turns on global layers.
void muse_head_norm(const float* x, const float* w, float* y, int dim, int heads, int rot, float theta,
                    int64_t pos, int rows, float eps, void* stream);

// Glimmer has the same two kinds of KV storage as Gemma, but a dense
// SwiGLU network, gated attention and no position rotation on full layers.
class MuseGlimmer final : public Gemma4 {
    static constexpr int max_block = 8;
public:
#if defined(STRATA_MUSE_CUDA)
    ~MuseGlimmer() override;
    void muse_memory_snapshot(MemorySnapshot& s) const;
    bool memory_balance_host(uint64_t target);
    // Owner only. Drop one matrix under pressure, or restore one on a recovery tick (target == 0).
    bool memory_balance_tiles(uint64_t target, const MemorySnapshot& s);
    bool launch_verify_graph();
    void stage_tree_prefix(const int32_t* history, int total, int n, int32_t token);
    void select_tree(const int32_t* history,int total,int n,int32_t token,PolyTreeSpec& tree,int32_t* d);
    bool repeat_tree() const { return repeat_tree_; }
    bool neural_tree() const { return tree_weights_!=nullptr; }
#endif
    bool sees() const override { return false; }
    // Speculative writes have exactly max_block spare positions in the draft ring.
    bool can_burst_window() const override { return false; }
    bool batch_heads() const override { return false; }

private:
#if defined(STRATA_MUSE_CUDA)
    float* tree_weights_=nullptr;
    bool tree_transformer_ = false, tree_prompt_ = false, tree_repeat_ = false;
    int tree_value_width_ = 0;
    int prompt_matches_ = 0, prompt_extras_ = 0, prompt_selected_ = 0;
    // Prefix upload precedes the draft. Consume the staged request exactly once.
    int staged_rows_ = 0, staged_prompt_ = 0;
    bool tree_ready_ = false, fuse_tree_ = false;
    int fused_tree_calls_ = 0;
    void queue_tree(int n, int prompt, int32_t token);
    int32_t* tree_prefix_=nullptr;
    MuseTreePicks *tree_result_=nullptr,*tree_host_=nullptr;
    int tree_calls_=0,tree_forks_=0,tree_kept_=0,tree_moves_=0;
    void load_tree(const char* path);
    bool tree_verify_active(int n) const override { return (tree_weights_ && n==8) || (repeat_tree_ && (n==3 || n==4)); }
    void commit_ro_verify_tree(int n,const PolyCommitPath& path) override;
    void on_reset() override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    bool host_ffn_ = false, cpu_ffn_ = false;
    int resident_ = 0;
    bool spread_ = false;
    int pending_layer_ = -1;
    bool streamed(int il) const {
        return host_ffn_ && (spread_ ? (il == 25 || il == 51) : il >= resident_);
    }
    bool prepare_spread(uint64_t bytes);
    void queue_spread(int il);
    bool gpu_mmvq_ = false;
    bool repeat_tree_ = false;
    bool iq2_decode_ = false;
    unsigned char df_iq2_warps_ = 0;
    bool pair_ffn_ = false, pair_attention_ = false;
    bool fast_swa_ = false, fast_xxs_ = false;
    int fast_swa_min_ = 0;
    bool used_swa_ = false, used_gate_up_ = false, used_down_ = false;
    bool share_short_prefix_ = false, share_long_prefix_ = false;
    bool iq2_packed_[52]{}, iq2_attn_packed_[52]{};
    void* gpu_codes_ = nullptr;
    // A single executable, never a graph per position, tree or layer.
    MuseGraphStep* graph_step_ = nullptr;
    void* verify_exec_ = nullptr;
    int graph_last_pos_ = 0;
    bool graph_recording_ = false, graph_failed_ = false;
    std::array<const void*, 23 + 2*52> graph_addresses_{};
    int graph_captures_ = 0, graph_replays_ = 0, graph_fallbacks_ = 0;
    int graph_linear_ = 0, graph_forks_ = 0, graph_cold_ = 0;
    size_t graph_nodes_ = 0;
    double graph_ms_ = 0;
    void report_graph() const;
    int gpu_calls_[24]{};
    bool profile_ffn_ = false;
    struct FfnTimes {
        int layers = 0;
        double wait = 0, prep = 0, gate_up = 0, down = 0;
    } times_[max_block + 1]{};
    uint8_t* cpu_q_ = nullptr;
    float* cpu_out_ = nullptr;
    void* cpu_input_ = nullptr;
    void* native_input_ = nullptr;
    void* group_sums_ = nullptr;
    size_t pinned_bytes_ = 0;
    size_t host_ffn_bytes_ = 0, cpu_tile_bytes_ = 0;
    struct FfnSource { const uint8_t* data; size_t bytes; };
    std::vector<FfnSource> ffn_sources_;
    bool cache_iq_ = false, cache_iq3s_ = false;
    int overlap_pct_ = 0; // Fixed split, or first cached row percentage in auto mode.
    bool auto_overlap_ = false;
    bool prefetch8_ = false, iq2_8_ = false, xxs8_ = false, compact_ = false;
    bool compact_iq2_ = false, balance_iq2_ = false;
    unsigned long long balanced_pairs_ = 0, compact_matrices_[3]{};
    unsigned long long xxs8_matrices_ = 0;
    unsigned long long prefetch_layers_ = 0, iq2_matrices_ = 0;
    bool prefetch_layer(int il) const;
    void queue_prefix(const Dev& a, const Dev* b);
    std::map<std::tuple<int, int, int>, muse::Overlap> splits_;
    void* split_start_ = nullptr;
    void* split_end_ = nullptr;
    muse::Overlap* pending_split_ = nullptr;
    double pending_cpu_ms_ = 0;
    int device_rows(int rows) const { return muse::Overlap::rows(rows, n_ff_, overlap_pct_); }
    std::unique_ptr<muse::IqInput[]> iq_input_;
#if defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    // Source starts at the first CPU row in the immutable pinned FFN.
    // Layout survives eviction so that input preparation and dot kernels stay fixed.
    struct IqCache {
        const uint8_t* source = nullptr;
        size_t blocks = 0, stride = 0;
        int type = 0;
        bool compact = false;
        std::unique_ptr<muse::IqTile[]> full;
        std::unique_ptr<muse::CompactIq2Tile[]> packed;
        size_t bytes() const {
            return blocks * (compact ? sizeof(muse::CompactIq2Tile) : sizeof(muse::IqTile));
        }
    };
    std::vector<IqCache> iq_cache_;
    size_t retired_matrices_ = 0;
    bool can_trim_tiles() const;
    void fill_tiles(IqCache& cache);
    void on_loaded() override;
#endif
    void host_project(const Block& B, int il, int n, bool masked);
    static constexpr int hot_rows = 1152;
    struct HotLayer {
        void *gate, *up, *down;
        uint32_t* ids;
        uint8_t* resident;
        std::vector<uint8_t> cpu_bits;
        std::vector<int> order;
    };
    std::vector<HotLayer> hot_;
    float *hot_g_=nullptr, *hot_u_=nullptr, *hot_y_=nullptr;
    void load_hot(int il, uint8_t* head);
    void split_project(const Block&, int il, int n, bool masked);
    bool check_split_ = false, checked_split_ = false;
    unsigned long long parallel_calls_ = 0, cpu_before_gpu_done_ = 0;
    int pi_fixed_pct_[52]{};
    static constexpr int replay_windows=12;
    std::string replay_order_;
    std::vector<uint32_t> replay_bank_;
    size_t replay_step_=0;
    unsigned long long replay_skips_[5]{}, replay_calls_[5]{};
    void plan_replay(const char* order);
    void capture_ranks(int il,int window);
    uint32_t* replay_mask(int k,int window,int il) {
        return replay_bank_.data()+((k*replay_windows+window)*52+il)*624;
    }
    void load_pi(const std::string& directory);
    static constexpr size_t head_bytes = (6656+19968)*128*2 + (128+19968)*4;
    uint8_t* pi_heads_ = nullptr;
    void* pi_work_ = nullptr;
    uint32_t *pi_mask_ = nullptr, *pi_host_ = nullptr;
    unsigned long long* pi_counts_ = nullptr;
    float pi_caps_[2][52]{};
    size_t packed_bytes_ = 0;
    uint8_t* packed_stage_ = nullptr;
    void* upload_stream_ = nullptr;
    void* uploaded_[2]{};
    void* consumed_[2]{};
    void* copy_start_[2]{};
    bool pending_margin_ = false;
    int pending_copy_ = -1;
    void queue_matrix(Dev w, int slot);
    Dev await_matrix(Dev w, int slot);
    void release_matrix(int slot);
    size_t matrix_bytes_ = 0;
    uint8_t* ffn_stage_ = nullptr;
#else
    void* packed_x_ = nullptr;
    bool grid_enabled_ = false;
#endif
    std::unique_ptr<Mmq> prompt_mm_;
    void* prompt_x_ = nullptr;
    void project(const Dev& w, const float* x, float* y, int n, const void* xq = nullptr,
                 const Dev* second = nullptr, float* y2 = nullptr);
    void load_geometry() override;
    void load_layer(int il) override;
    void layer_head(Layer& layer, int il, int n) override;
    float embed_scale() const override { return 1.f; }
    void finish_logits(float* logits, int rows) override;

    // The DS attention kernels handle 32 queries per KV head.
    // Four query heads share each KV head, leaving eight rows including the anchor.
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
