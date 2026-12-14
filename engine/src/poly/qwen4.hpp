#pragma once
#include "qwen35.hpp"
#include "qwen4_taps.hpp"
#ifdef STRATA_ARV_CUDA
#include "basinkv.hpp"
#include "qwen4_lm_head_sm120.hpp"
#endif
#if defined(STRATA_ARV_CUDA) || defined(STRATA_GPU_METAL)
#include "strata/ngram/ple_reader.hpp"
#endif

namespace strata::poly {
class Qwen4 final : public Qwen35 {
  public:
    ~Qwen4() override;
#ifdef STRATA_ARV_CUDA
    void start_ple_warmer();
    void prepare_lm_head();
    bool prepare_graph_input();
    bool can_stage_dflash(int rows) const;
    void stage_dflash(int rows, const std::function<void()>& logits);
    void staged_dflash(int rows);
    void upload_graph_input();
    bool try_bitplane_picks(const float* h, int rows, Likeliest* out);
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    static bool cuda_defaults(const Shards&, Options&);
    static void seed_profile(std::vector<int64_t>& counts, size_t layers);
#endif
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t, int64_t, uint8_t*) override;
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override;
    bool sees() const override { return false; }

  private:
    bool hyper_connections() const override { return true; }
    bool uses_output_norm() const override { return false; }
    int streams() const override { return 4; }
    int widest() const override { return 8192; }
    int guess_vocab() const override { return n_vocab_; }
    std::unique_ptr<Qwen4Taps> taps_;
    Qwen4Taps* probe_taps() override { return opt_.qwen4_probe ? taps_.get() : nullptr; }
    struct DFlash;
    std::shared_ptr<DFlash> df_;
    bool native_dflash() const override { return bool(df_); }
    const float* dflash_confidence() const override;
    void dflash_propose(int,int,int32_t*) override;
    void dflash_commit(int) override;
    void restore_dflash_index(int keep);
#ifdef STRATA_ARV_CUDA
    bool dflash_tree(DFlashTree&, int, DFlashBudget&, const int32_t*, int) override;
    void keep_tree(int leaf) override;
    void tree_attention(int il, int n);
    void check_tree_paths();
    int* tree_owner_ = nullptr;
#endif
    DFlashTree tree_{};
    bool reads_by_layer() const override {
        return !opt_.qwen4_probe && (opt_.qwen4_dflash.empty() || basin_device_);
    }
    void load_geometry() override;
    void begin_pass() override;
    void load_layer(int) override;
    void alloc_caches() override;
    bool batch_heads() const override { return !opt_.batch; }
#if defined(STRATA_GPU_METAL)
    bool route_card(int, int, int32_t*, float*) override;
    bool trace_draft_ = false, traced_join_[2] = {};
    void clear_arch_graphs() override;
    bool metal_submit_after_layer(int) const override;
    bool resident_step(const Layer&, int) const;
    bool sum_in_tail(const Layer& l, int n) const override { return resident_step(l, n); }
    void moe_shared(const Layer&, int, int) override;
    void reset_call() override { prepared_ = false; } // Discard an unused lookup after an interrupted call.
    float* metal_tail_ = nullptr;
    void setup_metal_token_table();
    bool metal_embed_tokens(const int32_t*, int) override;
    void* metal_ple_base_ = nullptr;
    bool metal_gpu_embed_ = false;
    size_t metal_token_capacity_ = 0;
    void* metal_token_base_ = nullptr;
    void* metal_token_table_ = nullptr;
    int32_t* metal_token_ids_ = nullptr;
    void* metal_ple_table_ = nullptr;
    int32_t* metal_ple_ctx_ = nullptr;
    uint64_t metal_ple_rows_ = 0;
    int metal_ple_type_ = 0;
    void metal_prepare_tokens(const int32_t*, int) override;
    bool metal_decode_experts(const Layer&, int, int, const void* const*) override;
    bool metal_decode_product(const Dev&, const float*, float*, int) override;
#else
    // Only a whole pass runs the shared, routed and residual work together.
    // CPU misses must be added to fo_ before the residual update.
    bool sum_in_tail(const Layer&, int n) const override { return whole_rec_ && !bell_ && verify_rows(n); }
    void moe_shared(const Layer& l, int il, int n) override {
        shared_with_router(l, il, n, whole_rec_, sum_in_tail(l, n), fuse_quant_ && verify_rows(n));
    }
#endif
    bool verify_rows(int n) const {
        return n <= 2 || (basin_device_ && windowed_ && n <= opt_.window && n <= 8);
    }
    void sparse_attention(int, int, int, bool store_only = false);
#ifdef STRATA_ARV_CUDA
    bool batch_step_head(int il, int n) const override;
    bool batch_gdn_ = false, batch_gdn_trace_ = false;
    void q4_run(void*, unsigned, struct Q4Args);
    void stage_exact_prompt(int layer, int pos, int n);
    void begin_request() override;
    void begin_decode() override { basin_decode_ = basin_device_; }
    void reset_archive() override;
    void copy_sequence_cache(int from, int to, int64_t pos) override;
    BasinKvPool* packed_session_pool() override { return basin_; }
    bool serial_step_verifier() const override { return opt_.batch_mtp; }
    bool allow_step_proposal() const override;
    void discard_step_suffix(int64_t pos) override;
    void draft_rows_of(const Row*, const int32_t*, int, Likeliest*) override;
    void finish_placement() override;
    size_t extra_bytes() const override;
    void load_extra(const uint8_t*, int64_t) override;
    void archive_rows(int64_t from, int64_t count, int64_t first, int64_t n, uint8_t* out, const uint8_t* in);
    struct BasinSequence {
        std::unique_ptr<BasinKvPool> pool;
        std::vector<float*> index_rows;
        uint16_t *draft_k = nullptr, *draft_v = nullptr;
    };
    void init_basin(BasinSequence&, const BasinKvConfig&);
    void alloc_sequence_draft(BasinSequence&);
    void bind_basin(BasinSequence&);
    BasinSequence primary_basin_;
    std::vector<BasinSequence> batch_basins_;
    BasinSequence& basin_sequence(int seq) { return seq ? batch_basins_[seq - 1] : primary_basin_; }
    BasinKvPool* basin_ = nullptr;
    std::vector<int> basin_layers_;
    uint16_t *basin_stage_k_ = nullptr, *basin_stage_v_ = nullptr;
    int basin_stage_rows_ = 0;
    int selective_capacity_ = 0;
    int *prefill_ids_ = nullptr, *prefill_steps_ = nullptr, *prefill_rows_ = nullptr;
    bool selective_logged_ = false;
    size_t basin_calls_ = 0;
    void basin_attention(int il, int pos, int n);
    void basin_prefill(int layer, int64_t pos, int n, const float* q, float* out);
#endif
    struct Index {
        Dev q, k, qn, kn;
        float* rows = nullptr;
        float* branches = nullptr;
        float* rollback = nullptr; // Four previous raw keys followed by the proposed rows.
    };
    std::vector<Index> index_;
    float* selection_;
    void shift_rows(ptrdiff_t) override;
    bool share_prompt_scratch() const;
    void assign_scratch() override;
    void layer_head(Layer&, int, int) override;
    void layer_tail(Layer&, int, int) override;
    void output_rows(int, int, float*) override;
    size_t recurrent_floats() const override;
    void save_layer(int, int64_t, uint8_t*) override;
    struct Mix {
        Dev norm, down, up, inject;
    };
    struct Pair {
        Mix attention, ffn;
    };
    std::vector<Pair> mixes_;
    Mix head_, draft_head_;
#ifdef STRATA_GPU_METAL
    int32_t* mtp_row_ids_ = nullptr;
#endif
    void* mtp_q4_ = nullptr;
    void* mtp_q4_act_ = nullptr;
#if defined(STRATA_ARV_CUDA) && !defined(STRATA_USE_HIP)
    Q4BitplaneHead* lm_head_sm120_ = nullptr;
    void* head2_ = nullptr;
    void* head2_scratch_ = nullptr;
    void pick_guess() override;
#endif
    int draft_width() const override { return 8192; }
    float* draft_output() override { return xn_; }
    void load_drafter() override;
    bool mtp_pooled_hnorm_ = false;
    void draft_rows(const int32_t*, int, int) override;
    void draft_step(int32_t, int) override;
    void project_draft(const float* hidden, int n, bool store_only, int offset);
    bool resident_draft();
    void refresh_draft_slots();
#if defined(STRATA_GPU_METAL)
    uint64_t draft_bell_steps_ = 0, draft_bell_misses_ = 0;
#endif
    bool joined_draft(const int32_t*, int) override;
    void run_draft(bool resident, int rows, bool chained = false, const float* hidden = nullptr);
    void** draft_slots_ = nullptr;
    std::vector<uint8_t*> last_draft_slots_;
    float* joined_ = nullptr;
    Dev key_, value_, kn_, qn_, cn_, conv_;
    const uint8_t* table_ = nullptr;
    void ple_hashes(int32_t token, const float* prev, uint64_t* hashes) const;
#if defined(STRATA_ARV_CUDA) || defined(STRATA_GPU_METAL)
    static constexpr int kPleChunk = 128;
    std::vector<uint32_t> ple_indices_;
    std::vector<uint8_t> ple_raw_;
    static constexpr int kPleAheadTokens = 1024;
    std::vector<uint8_t> ple_ahead_raw_;
    static constexpr int kPleDraftTickets = 8;
    ngram::PleReader::Ticket ple_pending_[kPleDraftTickets]{};
    int ple_pending_count_ = 0;
    uint64_t ple_draft_rows_ = 0;
    void prefetch_draft_ple(const std::vector<int32_t>& history, const int32_t* guesses, int i) override;
    uint64_t ple_prefetched_ = 0;
    // Destroy the reader before either of its destination buffers.
    std::unique_ptr<ngram::PleReader> ple_reader_;
    void read_begins(const int32_t* tokens, int n) override;
    void read_ends() noexcept override;
    void collect_ple();
    void gather_direct(int n, float* prev, float* rows, float* tail);
#endif
    std::vector<std::pair<void*, uint64_t>> locked_;
    size_t row_bytes_ = 0;
#ifdef STRATA_ARV_CUDA
    size_t ple_bytes_ = 0, ple_warm_charge_ = 0;
    std::thread ple_warmer_;
#endif
    void (*decode_)(const uint8_t*, float*) = nullptr;
    uint64_t mult_[3], vocab_[16], offset_[16];
    std::vector<float> host_;
    float *norm_, *gate_, *low_, *inject_, *emb_, *value_buf_, *gated_;
    bool parallel_ple_ = false;
    bool batch_ple_ = false;
    bool df_fast_ = false;
    bool basin_device_ = false, basin_decode_ = false;
    bool can_replay_pass(int n, bool cold_route = false);
    bool prepare_dynamic_pass(int n) override;
    bool bells() const override { return pass_replay_; }
    bool draft_card_picks() const override {
#if defined(STRATA_GPU_METAL)
        return draft_ && metal_piecewise_ && opt_.metal_optimize && !opt_.dump;
#else
        return pass_replay_ && draft_;
#endif
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    bool paired_products(const Layer&, int, int, const void* const*) override;
    unsigned traced_groups_ = 0;
    void* pair_plan_ = nullptr;
    void* pair_scratch_ = nullptr;
    bool pair_plan_enabled() const { return pair_plan_ != nullptr; }
#else
    bool pair_plan_enabled() const { return false; }
#endif
    // DFlash uses the same QSA verifier and checkpoint layout as MTP.
    // Keep host attention off this path since it can synchronize inside a layer.
    bool df_replay() const { return pass_replay_ && basin_device_ && !opt_.qwen4_dflash.empty(); }
    bool paired_bells() const override {
        return pass_replay_ && (draft_ || df_replay()) && (opt_.defer_rank < 0 || pool_bells_);
    }
    float* staged_ids_ = nullptr;
    bool pass_replay_ = false, fuse_quant_ = false;
    unsigned* mix_counts_ = nullptr;
    float* prepare_ple(int n, float* ids, float* staging = nullptr);
    bool mix(const Mix&, float*, int, float*, const float* add = nullptr);
    void gather_row(int32_t, const float*, float*, bool parallel_heads = true);
    bool replay_head(int il, int n) const override;
    int head_key(int il, int n) const override;
    bool group_pairs_ = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    float* history_ = nullptr;
    bool staged_ = false;
    void reset_call() override { staged_ = false; } // Layer-major reads bypass begin_eval.
    void begin_eval() override;
    bool whole_pdl() const override;
#endif
    int sparse_batch_ = 0;
    bool prompt_mma_ = false, prompt_mma_logged_ = false;
    int *pages_ = nullptr, *cells_ = nullptr, *steps_ = nullptr;
    bool cuda_attention_ = false, cuda_mix_ = false, expand_mix_ = false;
    bool prepared_ = false;
    void ple(int);
};
} // namespace strata::poly
