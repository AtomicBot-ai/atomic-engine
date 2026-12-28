// The answer prefix ends at the anchor. Only MUSEPR01 also reads the
// preceding input tokens from this request, up to muse_prompt_limit.
void MuseGlimmer::load_tree(const char* path) {
    if (!path || !*path) return;
    const char* fuse = std::getenv("STRATA_MUSE_FUSE_TREE");
    fuse_tree_ = fuse && std::strcmp(fuse, "1") == 0;
    if (opt_.window!=8 || n_head_!=32 || n_layer_!=52 || kv_.front()!=2 || dim_swa_!=128 ||
        n_embd_!=6656 || pi_heads_ || opt_.max_context>65536)
        throw std::runtime_error("Muse tree requires dense Muse 1.5, window 8, context <= 65536");
    std::ifstream in(path,std::ios::binary);
    char magic[8];
    if (!in.read(magic, sizeof(magic))) throw std::runtime_error("Missing Muse tree header");
    tree_transformer_ = std::memcmp(magic, "MUSETR02", 8) == 0;
    tree_prompt_ = std::memcmp(magic, "MUSEPR01", 8) == 0;
    const bool value = std::memcmp(magic, "MUSEVL01", 8) == 0;
    if (!value && !tree_transformer_ && !tree_prompt_ && std::memcmp(magic, "MUSETR01", 8) != 0)
        throw std::runtime_error("Invalid Muse tree header");
    if (const char* v = std::getenv("STRATA_MUSE_TREE_REPEAT"))
        tree_repeat_ = !value && !tree_transformer_ && !tree_prompt_ && !std::strcmp(v, "1");
    int params = tree_transformer_ ? muse_transformer_params : tree_prompt_ ? muse_prompt_params : muse_tree_params;
    if (value) {
        // Two widths, then the continuation and progress bonuses, all little-endian FP32.
        float h[4];
        if (!in.read(reinterpret_cast<char*>(h), sizeof(h)) ||
            !((h[0]==128 && h[1]==88) || (h[0]==224 && h[1]==248) || (h[0]==480 && h[1]==496)) ||
            !(h[2]>=0 && h[2]<=2 && h[3]>=0 && h[3]<=2))
            throw std::runtime_error("Invalid Muse value policy");
        tree_value_width_ = int(h[0]);
        params = 33*tree_value_width_ + (tree_value_width_+6)*int(h[1]) + 4;
        in.seekg(sizeof(magic));
    }
    std::vector<float> weights(params+(value ? 4 : 0));
    const size_t bytes = weights.size() * sizeof(float);
    if (!in.read(reinterpret_cast<char*>(weights.data()), bytes) || in.peek() != EOF)
        throw std::runtime_error("Invalid Muse tree weights");
    for (float v : weights) if (!std::isfinite(v)) throw std::runtime_error("Nonfinite Muse tree weights");
    tree_weights_ = static_cast<float*>(dmalloc(bytes, "Muse tree weights"));
    ck(cudaMemcpy(tree_weights_, weights.data(), bytes, cudaMemcpyHostToDevice), "Muse tree weights");
    if (!tree_transformer_)
        tree_prefix_=static_cast<int32_t*>(dmalloc(opt_.max_context*sizeof(int32_t),"Muse tree prefix"));
    tree_result_=static_cast<MuseTreePicks*>(dmalloc(sizeof(MuseTreePicks),"Muse tree result"));
    tree_host_=static_cast<MuseTreePicks*>(hmalloc(sizeof(MuseTreePicks),"Muse tree readback"));
    std::fprintf(stderr,"Muse neural tree %d params, 7 nodes\n", params);
}
void MuseGlimmer::stage_tree_prefix(const int32_t* history, int total, int n, int32_t token) {
    staged_rows_ = 0;
    if (!fuse_tree_ || n < 1 || n > opt_.max_context || total < n || history[total-1] != token) return;
    staged_prompt_ = tree_prompt_ ? std::min({muse_prompt_limit,total-n,opt_.max_context-n}) : 0;
    staged_rows_ = n;
    const int count = staged_prompt_ + n;
    if (tree_prefix_)
        ck(cudaMemcpyAsync(tree_prefix_, history + total - count, count * sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs(st_)), "Muse stage prefix");
}

void MuseGlimmer::queue_tree(int n, int pn, int32_t token) {
    if (tree_transformer_) {
        // The last draft projection consumed xn_ but left its seven rows intact.
        muse_transformer_select(indices_, scores_, projected_, prev_.p, next_code_.p, xn_, token,
                                draft_logits_, tree_weights_, tree_result_, st_);
    } else {
        if (tree_value_width_)
            muse_value_select(indices_,scores_,projected_,prev_.p,next_code_.p,draft_logits_,tree_weights_,
                              tree_prefix_,n,tree_value_width_,tree_result_,st_);
        else muse_tree_select(indices_,scores_,projected_,prev_.p,next_code_.p,draft_logits_,tree_weights_,
                         tree_prefix_+pn,n,pn,tree_repeat_,tree_result_,st_);
    }
    ck(cudaMemcpyAsync(tree_host_,tree_result_,sizeof(MuseTreePicks),cudaMemcpyDeviceToHost,cs(st_)),"Muse tree");
}

void MuseGlimmer::select_tree(const int32_t* history,int total,int n,int32_t token,PolyTreeSpec& tree,int32_t* d) {
    if (!tree_weights_ || block_n_!=7 || n<1 || n>opt_.max_context || total<n || history[total-1]!=token)
        throw std::runtime_error("Invalid Muse tree prefix or draft");
    if (!tree_ready_) {
        const int pn = tree_prompt_ ? std::min({muse_prompt_limit,total-n,opt_.max_context-n}) : 0;
        if (tree_prefix_)
            ck(cudaMemcpyAsync(tree_prefix_, history + total - n - pn, (n + pn)*sizeof(int32_t),
                               cudaMemcpyHostToDevice, cs(st_)), "Muse prefix");
        queue_tree(n, pn, token);
        sync_st("Muse select tree");
    } else {
        ++fused_tree_calls_;
        tree_ready_ = false;
    }
    if (tree_repeat_) prompt_matches_ += tree_host_->matches;
    if (tree_prompt_) {
        prompt_matches_ += tree_host_->matches;
        prompt_extras_ += tree_host_->extras;
        prompt_selected_ += tree_host_->selected;
    }
    for(int j=1;j<8;++j)
        if(tree_host_->parents[j]<0 || tree_host_->parents[j]>=j || tree_host_->tokens[j]<0 ||
           tree_host_->tokens[j]>=n_vocab_) throw std::runtime_error("Invalid Muse tree candidate");
    rebuild_poly_tree_dfs(8,tree_host_->parents,tree_host_->tokens,nullptr,tree,d);
    ++tree_calls_;
    tree_forks_+=!tree.is_linear;
}
void MuseGlimmer::commit_ro_verify_tree(int n,const PolyCommitPath& path) {
    bool move=false;
    for(int i=0;i<n;++i) {
        const int node=path.idx[i];
        if (node<i || node>=cur_tree_.n || cur_tree_.depth[node]!=i ||
            (i && cur_tree_.parent[node]!=path.idx[i-1])) throw std::runtime_error("Invalid Muse path");
        move|=node!=i;
    }
    ++tree_kept_;
    if(move) {
        ++tree_moves_;
        for(int il=0;il<n_layer_;++il) {
            auto& b=blocks_[il];
            muse_tree_commit(b.keys,b.vals,pos_,b.swa?ring_:0,features_,!repeat_tree_ && il==0?5*n_embd_:0,n,path,st_);
        }
    }
    // Preserve the eight-row projection numerics. The unused tail is speculative:
    // the next draft overwrites it before it can enter the verified prefix.
    if (!repeat_tree_) encode(8);
}
