// Muse Glimmer text GGUF. Tensor names and operator order follow the pinned
// graph in third_party/strata-llama/src/models/muse-glimmer.cpp.
#include "muse_glimmer.hpp"
#include "runtime.hpp"
#include "draft_head_q4.hpp"
#include "../../metal/src/poly/quantized.hpp"
#include "gguf_types.hpp"
#include "inkling2_kernels.hpp"
#include "dflash2_poly.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <cstring>
#include <stdexcept>

namespace strata::poly {

void muse_tree_select(const int*, const float*, const float*, const void*, const void*, float*,
                      const float*, const int*, int, int, void*, void*);
void muse_tree_norm(const float*, const float*, float*, int, int, float, int64_t, float, const PolyTreeSpec&, void*);
void muse_tree_attend(const float*, const uint16_t*, const uint16_t*, int64_t, float*, int, int,
                      const PolyTreeSpec&, bool, bool, void*);
void muse_tree_commit(uint16_t*, uint16_t*, int64_t, int, float*, int, int, const PolyCommitPath&, void*);

MuseGlimmer::~MuseGlimmer() {
    if (split_iq4_) std::fprintf(stderr,"Muse IQ4 split products %lld\n",(long long)split_products_);
    if (fuse_tree_) std::fprintf(stderr, "Muse fused tree calls %d\n", fused_tree_calls_);
    if (direct_) std::fprintf(stderr, "Muse direct MMA products %lld\n", (long long)direct_products_);
    if (iq2_grid_)
        std::fprintf(stderr, "Muse packed IQ output windows %lld\n", static_cast<long long>(packed_picks_));
    if (neural_tree())
        std::fprintf(stderr, "Muse tree calls %d forks %d commits %d moves %d\n",
                     tree_calls_, tree_forks_, tree_kept_, tree_moves_);
}

void MuseGlimmer::load_geometry() {
    check_tu_abi("muse-glimmer");
    auto need = [](bool ok, const char* why) {
        if (!ok) throw std::runtime_error(std::string("Muse Glimmer: ") + why);
    };
    need(!opt_.batch && !split_, "only a single Metal sequence is supported");
    // Position is passed by value to the Muse rotary and attention kernels.
    opt_.graphs = false;
    if (!opt_.draft_model.empty()) {
        need(opt_.draft && dg_ && opt_.window != 1 && !opt_.dump && opt_.prompt_batch >= 2 &&
             opt_.max_context >= 2 && !opt_.tree_window, "DFlash2 needs a GGUF and a linear window of 2 to 8 rows");
        need(opt_.window <= max_block, "maximum DFlash2 window is 8");
        assistant_ = std::move(dg_);
    }
    need(opt_.kv_format == KvFmt::kFp16, "use fp16 KV");
    n_layer_ = shape_i("block_count");
    n_embd_ = shape_i("embedding_length");
    n_ff_ = shape_i("feed_forward_length");
    n_head_ = shape_i("attention.head_count");
    const int kv = shape_i("attention.head_count_kv");
    const TensorInfo* emb = gg_->find("token_embd.weight");
    need(emb && emb->shape.size() >= 2 && emb->shape[1] > 0 && emb->shape[1] <= INT32_MAX, "bad token table");
    n_vocab_ = (int) emb->shape[1];
    need(n_layer_ > 0 && n_layer_ <= 256 && n_embd_ > 0 && n_embd_ % 32 == 0 &&
         n_ff_ > 0 && n_ff_ % 32 == 0 && n_head_ > 0 && n_head_ <= 256 &&
         kv > 0 && n_head_ % kv == 0, "invalid dimensions");
    const auto* key = meta_in(*gg_, "attention.key_length");
    dim_full_ = dim_swa_ = key ? (int) key->u : n_embd_ / n_head_;
    const auto* value = meta_in(*gg_, "attention.value_length");
    need(!value || value->u == uint64_t(dim_swa_), "different key and value widths");
    const auto* rot = meta_in(*gg_, "rope.dimension_count");
    rot_swa_ = rot ? (int) rot->u : dim_swa_;
    need(dim_swa_ > 0 && dim_swa_ <= 1024 && dim_swa_ % 32 == 0 &&
         rot_swa_ > 0 && rot_swa_ <= dim_swa_ && rot_swa_ % 2 == 0, "bad head or rotary width");
    window_ = shape_i("attention.sliding_window");
    const auto* pattern = meta_in(*gg_, "attention.sliding_window_pattern");
    need(window_ > 0 && window_ <= INT32_MAX - opt_.max_context &&
         pattern && pattern->items.size() == (size_t) n_layer_, "invalid sliding window pattern");
    kv_.assign(n_layer_, kv);
    swa_.resize(n_layer_);
    for (int il = 0; il < n_layer_; ++il) swa_[il] = pattern->items[il].u != 0;
    const auto* base = meta_in(*gg_, "rope.freq_base_swa");
    base_swa_ = base ? (float) base->f : shape_f("rope.freq_base");
    rms_eps_ = shape_f("attention.layer_norm_rms_epsilon");
    logit_scale_ = shape_f("logit_scale");
    const auto* cap = meta_in(*gg_, "final_logit_softcapping");
    softcap_ = cap ? (float) cap->f : 0.f;
    need(base_swa_ > 0 && rms_eps_ > 0 && logit_scale_ > 0 && softcap_ >= 0, "invalid normalization or logit scale");
    gates_.resize(n_layer_);
    // The shared MMQ workspace is tied to routed experts. Muse needs only the dense input rows.
    const char* iq2 = std::getenv("STRATA_MUSE_IQ2_8");
    iq2_grid_ = iq2 && std::strcmp(iq2,"1")==0 && n_layer_==52 && n_embd_==6656 &&
                n_ff_==19968 && dim_swa_==128 && n_head_==32 && kv==2;
    grid_enabled_ = gpu::metal::optimize() && n_embd_ == 6656 && n_ff_ == 19968;
    const char* mma = std::getenv("STRATA_MUSE_MMA");
    direct_ = grid_enabled_ && n_layer_==52 && n_head_==32 && kv==2 && dim_swa_==128 &&
              mma && std::strcmp(mma,"1")==0;
    const char* split = std::getenv("STRATA_MUSE_IQ4_SPLIT");
    split_iq4_ = grid_enabled_ && !direct_ && n_layer_==52 && n_head_==32 && kv==2 &&
                 dim_swa_==128 && dim_full_==128 && split && std::strcmp(split,"1")==0;
    const char* post8 = std::getenv("STRATA_MUSE_POST8");
    post8_ = split_iq4_ && post8 && std::strcmp(post8,"1")==0;
    const char* pack8 = std::getenv("STRATA_MUSE_PACK8");
    pack8_ = split_iq4_ && pack8 && std::strcmp(pack8,"1")==0;
    const char* qkv8 = std::getenv("STRATA_MUSE_QKV8");
    qkv8_ = split_iq4_ && qkv8 && std::strcmp(qkv8,"1")==0;
    const char* pair8 = std::getenv("STRATA_MUSE_PAIR8");
    pair8_ = pack8_ && pair8 && std::strcmp(pair8,"1")==0;
    const char* fragments=std::getenv("STRATA_MUSE_IQ4_FRAGMENTS");
    fragments8_ = pair8_ && fragments && std::strcmp(fragments,"1")==0;
    const char* shared_input=std::getenv("STRATA_MUSE_SHARED_INPUT");
    shared_input_ = fragments8_ && post8_ && shared_input && std::strcmp(shared_input,"1")==0;
    const char* kv_split = std::getenv("STRATA_MUSE_KV_SPLIT");
    kv_split_ = split_iq4_ && kv_split && std::strcmp(kv_split,"1")==0;
    const char* draft_split = std::getenv("STRATA_MUSE_DRAFT_SPLIT");
    draft_split_ = split_iq4_ && draft_split && std::strcmp(draft_split,"1")==0;
    const char* draft_fragments=std::getenv("STRATA_MUSE_DRAFT_FRAGMENTS");
    draft_fragments_ = fragments8_ && draft_split_ && draft_fragments && std::strcmp(draft_fragments,"1")==0;
    if (grid_enabled_ && opt_.prompt_batch >= kStageRows) prompt_mm_ = std::make_unique<Mmq>();
}

void MuseGlimmer::load_layer(int il) {
    Layer& L = layers_[il];
    Block& B = blocks_[il];
    B.swa = swa_[il];
    B.dim = dim_swa_;
    B.n_kv = kv_[il];
    B.n_rot = B.swa ? rot_swa_ : 0;
    B.theta_scale = std::pow(base_swa_, -2.f / rot_swa_);
    auto norm = [&](const char* name, int width) {
        return upload(tensor(il, name), blk(il, name), width, 1, kF32);
    };
    auto mat = [&](const char* name, int in, int out) {
        return upload(tensor(il, name), blk(il, name), in, out, kAnyMat);
    };
    const int q = n_head_ * B.dim, kv = B.n_kv * B.dim;
    L.attn_norm = norm("attn_norm.weight", n_embd_);
    B.wq = mat("attn_q.weight", n_embd_, q);
    B.wk = mat("attn_k.weight", n_embd_, kv);
    B.wv = mat("attn_v.weight", n_embd_, kv);
    B.wo = mat("attn_output.weight", q, n_embd_);
    gates_[il] = mat("attn_gate.weight", n_embd_, q);
    B.q_norm = norm("attn_q_norm.weight", B.dim);
    B.k_norm = norm("attn_k_norm.weight", B.dim);
    B.post_attn = norm("post_attention_norm.weight", n_embd_);
    L.ffn_norm = norm("ffn_norm.weight", n_embd_);
    B.ffn_gate = mat("ffn_gate.weight", n_embd_, n_ff_);
    B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
    B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
    B.post_ffn = norm("post_ffw_norm.weight", n_embd_);
}

void MuseGlimmer::project(const Dev& w, const float* x, float* y, int n, const void* xq,
                          const Dev* second, float* y2) {
    const auto tiled = [&](const Dev& a) {
        return a.scale == 1.f && a.n_in == w.n_in && Mmq::fits(a.type, a.n_out, a.n_in);
    };
    if ((n >= kStageRows || (split_iq4_ && n > max_block)) && prompt_mm_ && tiled(w) && (!second || tiled(*second))) {
        // Metal packs a row identically for both projections of the same input.
        Mmq::quantize(x, nullptr, prompt_x_, w.type, w.n_in, w.n_in, n, st_);
        const auto mul = [&](const Dev& a, float* out) {
            if (a.type==uint32_t(quant::Type::IQ4_XS) &&
                muse_prompt_iq4(a.p,prompt_x_,out,a.n_in,a.n_out,n,st_)) return;
            prompt_mm_->mul(a.p, a.type, a.n_out, a.n_in, 0, 1, prompt_x_, nullptr, nullptr, n, n, out, a.n_out, st_);
        };
        mul(w, y);
        if (second) mul(*second, y2);
        return;
    }
    if (direct_ && n>=2 && n<=max_block && w.n_in%256==0) {
        const auto fits = [&](const Dev& v) {
            return v.n_in==w.n_in && v.n_out%16==0 && v.scale==1.f && muse_direct_type(v.type);
        };
        if (fits(w) && (!second || fits(*second))) {
            muse_direct(w.type,w.p,x,y,w.n_in,w.n_out,n,st_);
            ++direct_products_;
            if (second) {
                muse_direct(second->type,second->p,x,y2,w.n_in,second->n_out,n,st_);
                ++direct_products_;
            }
            return;
        }
    }
    // RCO uses different types even within one FFN gate/up pair. Pack the activation
    // once when both projections can consume the same eight rows.
    const auto packed = [&](const Dev& a) {
        using T = quant::Type;
        const auto t = T(a.type);
        const bool mixed = iq2_grid_ && (t == T::IQ2_XXS || t == T::IQ2_XS || t == T::IQ2_S || t == T::IQ3_S);
        return a.n_in == w.n_in && a.scale == 1.f && a.n_out % 64 == 0 &&
               (mixed || t == T::IQ4_XS || a.type == kTypeQ4_0);
    };
    if (grid_enabled_ && n >= 2 && n <= max_block && w.n_in % 256 == 0 && packed(w) &&
        (!second || ((second->type == w.type || iq2_grid_) && packed(*second)))) {
        constexpr auto xxs = uint32_t(quant::Type::IQ2_XXS);
        const bool iq4=fragments8_ && w.type==uint32_t(quant::Type::IQ4_XS) && w.n_out>=4096;
        const bool draft=draft_fragments_ && w.type==kTypeQ4_0 && w.n_out>=1024;
        if ((iq4 || draft) && n==8 && w.n_in>=2048 && (!second || (second->type==w.type && second->n_out==w.n_out))) {
            muse_fragments8(xq?xq:x,nullptr,xq?MuseInput8::Q8_1:MuseInput8::Float,packed_x_,
                                w.p,y,w.n_in,w.n_out,st_,second?second->p:nullptr,second?y2:nullptr,draft);
            if (iq4) split_products_+=second?2:1;
            return;
        }
        if (pack8_ && n==8 && !xq && w.type!=xxs && (!second || second->type!=xxs)) {
            muse_pack8(x,nullptr,packed_x_,w.n_in,st_);
        } else {
            if (!xq) {
                kernels::native_quantize_q8_1(x, q8_, w.n_in * n, 1, st_);
                xq = q8_;
            }
            muse_pack(xq, packed_x_, w.n_in, n, st_, w.type == xxs);
        }
        if (pair8_ && n==8 && second && second->n_out==w.n_out && w.n_out>=4096 &&
            w.n_in>=2048 && w.type==uint32_t(quant::Type::IQ4_XS) && second->type==w.type) {
            muse_pair8(w.p,second->p,packed_x_,y,y2,w.n_in,w.n_out,st_);
            split_products_+=2;
            return;
        }
        auto run = [&](const Dev& v, float* dst) {
            const bool split = split_iq4_ && v.type==uint32_t(quant::Type::IQ4_XS) &&
                               v.n_in>=2048 && v.n_out>=4096;
            if (split) ++split_products_;
            muse_product(v.type, v.p, packed_x_, dst, v.n_in, v.n_out, n, st_,
                         split || (draft_split_ && v.type==kTypeQ4_0));
        };
        run(w,y);
        if (second) {
            if ((second->type == xxs) != (w.type == xxs))
                muse_pack(xq, packed_x_, w.n_in, n, st_, second->type == xxs);
            run(*second,y2);
        }
        return;
    }
    if (second) lin_pair(w, *second, x, y, y2, n, xq);
    else lin(w, x, y, n, xq);
}

void MuseGlimmer::layer_head(Layer& L, int il, int n) {
    const Block& B = blocks_[il];
    const int all = n * n_embd_;
    if (own_blocks()) capture(il, n);
    if (il == 0) rms_norm(r_, nullptr, r_, n_embd_, n, rms_eps_, st_);
    // A dense window runs all layers in order. The preceding FFN can
    // normalize the next input. Tap capture only reads the residual.
    const bool chain_input=shared_input_ && n==8 && windowed_ && !halves_ && !recording_;
    if (!chain_input || il==0) rms_norm(r_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    // Prompt products pack their own rows. Only the short-window path consumes Q8_1 here.
    void* qx = ((n >= kStageRows && prompt_mm_) || (direct_ && n>=2 && n<=max_block)) ? nullptr : xq_;
    // cur_ is free until the post-attention normalization. Use it to
    // retain the attention gate across the query and KV operations.
    const Dev& gate=gates_[il];
    const bool paired=pair8_ && n==8 && qx && B.wq.type==uint32_t(quant::Type::IQ4_XS) &&
                      gate.type==B.wq.type && gate.scale==1.f && B.wq.scale==1.f &&
                      B.wo.type==B.wq.type && B.wo.scale==1.f;
    if (paired && chain_input) {
        muse_fragments8(xn_,nullptr,MuseInput8::Float,packed_x_,B.wq.p,qraw_,n_embd_,B.wq.n_out,
                        st_,gate.p,cur_,false,qx);
        split_products_+=2;
    } else {
        if (qx) kernels::native_quantize_q8_1(xn_, qx, all, 1, st_);
        if (paired) project(B.wq,xn_,qraw_,n,qx,&gate,cur_);
        else project(B.wq, xn_, qraw_, n, qx);
    }
    if (kv_split_ && n==8 && qx && B.wk.type==uint32_t(quant::Type::IQ4_XS) &&
        B.wv.type==uint32_t(quant::Type::Q5_K) && B.wk.scale==1.f && B.wv.scale==1.f &&
        B.wk.n_in==6656 && B.wv.n_in==6656 && B.wk.n_out==256 && B.wv.n_out==256)
        muse_kv8(B.wk.p,B.wv.p,qx,kraw_,v_,st_);
    else
        project(B.wk, xn_, kraw_, n, qx, &B.wv, v_);
    // The converter folds Q scaling into the norm weights. V is unnormalized.
    auto normalize = [&](float* src, const Dev& norm, float* dst, int heads) {
        if (tree_verify_) {
            muse_tree_norm(src, fp(norm), dst, heads, B.n_rot, B.theta_scale, pos_, rms_eps_, cur_tree_, st_);
            return;
        }
        muse_head_norm(src, fp(norm), dst, B.dim, heads, B.n_rot, B.theta_scale, pos_, n, rms_eps_, st_);
    };
    const int window = B.swa ? window_ : 0, ring = B.swa ? ring_ : 0;
    if (qkv8_ && n==8 && !recording_ && (!ring || pos_+8<=ring)) {
        muse_qkv8(qraw_,fp(B.q_norm),q_,kraw_,fp(B.k_norm),v_,B.keys,B.vals,
                  B.n_rot,B.theta_scale,pos_,rms_eps_,tree_verify_?cur_tree_.depth:nullptr,st_);
    } else {
        normalize(qraw_, B.q_norm, q_, n_head_);
        normalize(kraw_, B.k_norm, k_, B.n_kv);
        store(k_, B, pos_, n, false);
        store(v_, B, pos_, n, true);
    }
    const float scale = 1.f / std::sqrt(float(B.dim));
    if (tree_verify_ || ((iq2_grid_ || direct_ || split_iq4_) && n == max_block)) {
        // A position must reduce the same KV ranges even when a fork moved the block boundary.
        PolyTreeSpec chain;
        if (!tree_verify_) fill_linear_poly_tree(chain, max_block);
        muse_tree_attend(q_, B.keys, B.vals, pos_, att_, window, ring,
                         tree_verify_ ? cur_tree_ : chain, iq2_grid_ || direct_ || split_iq4_, split_iq4_, st_);
    } else if (n >= kStageRows)
        attend_batch(blas_, q_, B.keys, B.vals, pos_, n, score_, (size_t) chunk_ * n_head_ * opt_.max_context,
                     awork_, att_, B.dim, n_head_, B.n_kv, scale, st_, window, ring, false);
    else
        attend(q_, B.keys, B.vals, pos_, n, score_, chunk_, att_, B.dim, n_head_, B.n_kv, scale, st_, window, ring);
    // Reuse the raw query buffer once normalization has consumed it.
    if (paired && fragments8_) {
        muse_fragments8(att_,cur_,MuseInput8::Sigmoid,packed_x_,B.wo.p,ao_,B.wo.n_in,B.wo.n_out,st_);
        ++split_products_;
    } else if (paired) {
        muse_pack8(att_,cur_,packed_x_,B.wo.n_in,st_,true);
        muse_product(B.wo.type,B.wo.p,packed_x_,ao_,B.wo.n_in,B.wo.n_out,n,st_,
                     true);
        ++split_products_;
    } else {
        project(gate, xn_, qraw_, n, qx);
        mul_sigmoid(att_, qraw_, B.dim, n * n_head_, B.dim, false, st_);
        project(B.wo, att_, ao_, n);
    }
    constexpr float post_eps = 1e-8f;
    if (post8_ && n==8) {
        muse_post8(ao_,fp(B.post_attn),r_,fp(L.ffn_norm),cur_,rms_eps_,st_);
    } else {
        rms_norm(ao_, fp(B.post_attn), cur_, n_embd_, n, post_eps, st_);
        axpy(cur_, 1.f, r_, all, true, st_);
        rms_norm(r_, fp(L.ffn_norm), cur_, n_embd_, n, rms_eps_, st_);
    }
    project(B.ffn_gate, cur_, g_, n, nullptr, &B.ffn_up, u_);
    const bool fuse_down=pack8_ && n==8 && B.ffn_down.type==uint32_t(quant::Type::IQ4_XS) &&
                         B.ffn_down.scale==1.f;
    if (!fuse_down) swiglu_clamp(g_, u_, h_, n * B.ffn_gate.n_out, INFINITY, st_);
    if (fuse_down && fragments8_) {
        muse_fragments8(g_,u_,MuseInput8::SwiGLU,packed_x_,B.ffn_down.p,fo_,n_ff_,n_embd_,st_);
        ++split_products_;
    } else if (fuse_down) {
        muse_pack8(g_,u_,packed_x_,n_ff_,st_);
        muse_product(B.ffn_down.type,B.ffn_down.p,packed_x_,fo_,n_ff_,n_embd_,n,st_,
                     true);
        ++split_products_;
    } else {
        project(B.ffn_down, h_, fo_, n);
    }
    if (post8_ && n==8) {
        const bool more=chain_input && il+1<n_layer_;
        muse_post8(fo_,fp(B.post_ffn),r_,more?fp(layers_[il+1].attn_norm):nullptr,
                   more?xn_:nullptr,rms_eps_,st_);
    } else {
        rms_norm(fo_, fp(B.post_ffn), cur_, n_embd_, n, post_eps, st_);
        axpy(cur_, 1.f, r_, all, true, st_);
    }
    if (own_blocks() && il == n_layer_ - 1 && !tree_verify_) encode(n);
}

// Reuse the verifier tile for the target output projection as well as the draft.
// Only intercept greedy windows with workspace for the complete logit matrix.
bool MuseGlimmer::try_bitplane_picks(const float* h, int rows, Likeliest* out) {
    const bool head = (iq2_grid_ && output_.type == uint32_t(quant::Type::IQ2_XXS)) ||
                      (direct_ && muse_direct_type(output_.type));
    if (!head || !grid_enabled_ || rows < 2 || rows > max_block || rows > wlogits_rows_ || !wlogits_) return false;
    ++packed_picks_;
    project(output_, h, wlogits_, rows);
    finish_logits(wlogits_, rows);
    likeliest_rows(wlogits_, n_vocab_, rows, out, st_);
    return true;
}

void MuseGlimmer::finish_logits(float* logits, int rows) {
    axpy(logits, logit_scale_, logits, (size_t) rows * n_vocab_, false, st_);
    Gemma4::finish_logits(logits, rows);
}

void muse_select_q4(const int32_t* ids, const float* values, const float* gate, const void* prev, const void* next,
                    int anchor, int steps, int vocab, Likeliest* picks, void* stream);

void MuseGlimmer::load_block_drafter() {
    if (!assistant_) return;
    const auto& file = *assistant_;
    const auto need = [](bool ok, const std::string& field) {
        if (!ok) throw std::runtime_error("Muse Glimmer DFlash2: incompatible " + field);
    };
    const auto get = [&](const std::string& name) -> const MetaValue& {
        const auto* v = file.get(name);
        need(v != nullptr, name);
        return *v;
    };
    need(get("general.architecture").s == "dflash", "architecture");
    const auto field = [&](const char* key) -> const MetaValue& { return get(std::string("dflash.") + key); };
    const auto expect = [&](const char* key, uint64_t value) { need(field(key).u == value, key); };
    const int e = n_embd_, ff = n_ff_;
    expect("embedding_length", e);
    expect("feed_forward_length", ff);
    expect("attention.key_length", 128);
    expect("attention.value_length", 128);
    expect("attention.causal", 0);
    expect("conv_kernel_size", 2);
    expect("conv_group_size", 16);
    expect("selector_rank", 256);
    expect("selector_top_k", 16);
    expect("block_size", 16);
    expect("block_count", 5);
    expect("attention.head_count", n_head_);
    expect("attention.head_count_kv", n_head_ / 4);
    need(n_head_ % 4 == 0 && n_head_ <= 32 && dim_swa_ == 128 && n_vocab_ >= 16, "target dimensions");
    draft_heads_ = n_head_;
    draft_kv_ = n_head_ / 4;
    draft_theta_ = field("rope.freq_base").f;
    draft_eps_ = field("attention.layer_norm_rms_epsilon").f;
    need(draft_theta_ > 0 && draft_eps_ > 0 && std::isfinite(draft_theta_) && std::isfinite(draft_eps_), "norm or RoPE");
    expect("attention.sliding_window", window_);
    draft_window_ = window_;
    need(draft_window_ > 1 && draft_window_ <= 2048, "window");
    draft_ring_ = draft_window_ + max_block;
    const auto& pattern = field("attention.sliding_window_pattern").items;
    need(pattern.size() == 5 && std::all_of(pattern.begin(), pattern.end(), [](const auto& v) { return v.u == 1; }),
         "sliding layers");
    const auto mask = get("tokenizer.ggml.mask_token_id").u;
    need(mask < uint64_t(n_vocab_), "mask token");
    mask_id_ = int(mask);
    // GGUF records layer inputs. The original Transformers configuration numbers layer outputs.
    for (const auto& layer : field("target_layers").items) {
        need(layer.u > 0 && layer.u < uint64_t(n_layer_) &&
             (taps_.empty() || layer.u > uint64_t(taps_.back())), "target layers");
        taps_.push_back(int(layer.u));
    }
    need(taps_.size() == 5, "feature count");
    const auto copy = [&](const std::string& key, uint32_t type, int in, int out) {
        const auto* t = file.find(key);
        need(t && !t->shape.empty() && t->shape[0] == uint64_t(in) &&
             t->elements() == uint64_t(in) * out && t->type == type, key);
        const size_t bytes = file.payload(*t);
        void* p = dmalloc(bytes, "Muse DFlash2");
        ck(cudaMemcpy(p, file.data(*t), bytes, cudaMemcpyHostToDevice), "Muse DFlash2 weights");
        return Dev{p, type, in, out};
    };
    const auto mat = [&](const std::string& key, int in, int out) {
        return copy(key + ".weight", kTypeQ4_0, in, out);
    };
    const auto norm = [&](const std::string& key, int width) {
        return fp(copy(key + ".weight", kTypeF32, width, 1));
    };
    fusion_ = mat("fc", 5 * e, e);
    enc_norm_ = norm("enc.output_norm", e);
    final_norm_ = norm("output_norm", e);
    selector_ = mat("selector_hidden", e, 256);
    prev_ = mat("selector_predecessor", 256, n_vocab_);
    next_code_ = mat("selector_successor", 256, n_vocab_);
    const int q = 128 * draft_heads_, kv = 128 * draft_kv_;
    draft_layers_.resize(5);
    for (int i = 0; i < 5; ++i) {
        DraftLayer& l = draft_layers_[i];
        const std::string b = "blk." + std::to_string(i) + ".";
        l.q = mat(b + "attn_q", e, q);
        l.k = mat(b + "attn_k", e, kv);
        l.v = mat(b + "attn_v", e, kv);
        l.out = mat(b + "attn_output", q, e);
        l.gate = mat(b + "ffn_gate", e, ff);
        l.up = mat(b + "ffn_up", e, ff);
        l.down = mat(b + "ffn_down", ff, e);
        l.attn_norm = norm(b + "attn_norm", e);
        l.ffn_norm = norm(b + "ffn_norm", e);
        l.q_norm = norm(b + "attn_q_norm", 128);
        l.k_norm = norm(b + "attn_k_norm", 128);
        l.attn_proj = mat(b + "attn_conv_proj", e, e / 4);
        l.ffn_proj = mat(b + "ffn_conv_proj", e, e / 4);
        l.attn_base = fp(copy(b + "attn_conv_base", kTypeF32, e, 4));
        l.ffn_base = fp(copy(b + "ffn_conv_base", kTypeF32, e, 4));
        const size_t bytes = size_t(draft_ring_) * kv * sizeof(uint16_t);
        l.keys = static_cast<uint16_t*>(dmalloc(bytes, "Muse draft keys"));
        l.values = static_cast<uint16_t*>(dmalloc(bytes, "Muse draft values"));
        l.tags = static_cast<long long*>(dmalloc(draft_ring_ * sizeof(long long), "Muse draft positions"));
        ck(cudaMemset(l.tags, 0xff, draft_ring_ * sizeof(long long)), "Muse draft tags");
    }
    host_row_ = static_cast<float*>(hmalloc(e * sizeof(float), "Muse draft input"));
    mask_ = static_cast<float*>(dmalloc(e * sizeof(float), "Muse mask"));
    input(mask_id_, -1, host_row_);
    ck(cudaMemcpy(mask_, host_row_, e * sizeof(float), cudaMemcpyHostToDevice), "Muse mask");
    load_tree(std::getenv("STRATA_MUSE_TREE_WEIGHTS"));
    assistant_.reset();
    std::fprintf(stderr, "strata-poly: Muse DFlash2 Q4_0, 5 taps, window %d, up to %d guesses\n",
                 draft_window_, opt_.window - 1);
}

int MuseGlimmer::widest() const {
    // Includes the fusion projection's concatenated input for Engine's quantization workspace.
    return std::max(Gemma4::widest(), own_blocks() ? 5 * n_embd_ : 0);
}

void MuseGlimmer::assign_scratch() {
    Gemma4::assign_scratch();
    if (grid_enabled_) {
        const int width=std::max({widest(),n_ff_,n_embd_});
        packed_x_=fbuf((fragments8_?muse_fragment_bytes(width):muse_tile_bytes(width))/sizeof(float));
    }
    if (prompt_mm_) {
        const int width = std::max({widest(), n_embd_, n_ff_});
        prompt_x_ = fbuf((Mmq::q8_bytes(rows_, width) + sizeof(float) - 1) / sizeof(float));
    }
    if (!own_blocks()) return;
    const size_t n = rows_, b = opt_.window;
    features_ = fbuf(n * n_embd_ * 5);
    dk_ = fbuf(n * draft_kv_ * 128);
    dv_ = fbuf(n * draft_kv_ * 128);
    dq_ = fbuf(b * draft_heads_ * 128);
    da_ = fbuf(b * draft_heads_ * 128);
    dynamic_ = fbuf(b * n_embd_ / 4);
    part_ = fbuf(ds_attend_floats(draft_kv_));
    draft_logits_ = fbuf(b * n_vocab_);
    projected_ = fbuf(b * 256);
    scores_ = fbuf(b * 16);
    partial_scores_ = fbuf(b * 16 * kDs2TopKSplits);
    indices_ = reinterpret_cast<int32_t*>(fbuf(b * 16));
    partial_indices_ = reinterpret_cast<int32_t*>(fbuf(b * 16 * kDs2TopKSplits));
    draft_picks_ = reinterpret_cast<Likeliest*>(fbuf(b * 2));
}

void MuseGlimmer::capture(int il, int n) {
    for (size_t t = 0; t < taps_.size(); ++t) {
        if (taps_[t] != il) continue;
        // The Metal 2D copy shim issues one blit per token. Copy all rows in one dispatch.
        DFlash2Drafter::tap_copy_rows(r_, n_embd_, features_ + t * n_embd_, int64_t(taps_.size()) * n_embd_,
                                     n_embd_, n, st_);
        return;
    }
}

// The verified prefix overwrites speculative rows. Extra cells in the ring keep
// the previous window intact even if all guesses are rejected.
void MuseGlimmer::encode(int n) {
    project(fusion_, features_, xn_, n);
    rms_norm(xn_, enc_norm_, cur_, n_embd_, n, draft_eps_, st_);
    const int skip = std::max(0, n - draft_window_);
    const DsPos pos{nullptr, pos_ + skip};
    const size_t offset = size_t(skip) * draft_kv_ * 128;
    for (auto& l : draft_layers_) {
        project(l.k, cur_, dk_, n, nullptr, &l.v, dv_);
        ds_rope(dk_ + offset, draft_kv_, n - skip, l.k_norm, draft_eps_, draft_theta_, pos,
                l.keys, draft_ring_, dv_ + offset, l.values, st_, l.tags);
    }
}

void MuseGlimmer::guess_block(int32_t token) {
    const int staged = staged_rows_;
    const int shortlist = staged_vocab_;
    staged_vocab_ = 0;
    staged_rows_ = 0;
    tree_ready_ = false;
    block_n_ = 0;
    const int b = int(std::min<int64_t>(opt_.window, opt_.max_context - pos_));
    if (b < 2 || !own_blocks() || pos_ < 1) return;
    const int e = n_embd_, nd = b - 1;
    const DsPos pos{nullptr, pos_};
    // Unlike the target, the draft starts with the unnormalized embedding.
    input(token, pos_, host_row_);
    ck(cudaMemcpyAsync(mlp_, host_row_, e * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "Muse anchor");
    ds2_block_in(mlp_, mask_, e, b, st_);
    const auto conv = [&](const float* base, int side) {
        ds2_conv(xn_, dynamic_, e / 4, base, side, 2, 16, e, b, side ? mlp_ : nullptr, side ? mlp_ : cur_, st_);
    };
    for (auto& l : draft_layers_) {
        rms_norm(mlp_, l.attn_norm, xn_, e, b, draft_eps_, st_);
        project(l.attn_proj, xn_, dynamic_, b);
        conv(l.attn_base, 0);
        void* qx = direct_ ? nullptr : xq_;
        if (qx) kernels::native_quantize_q8_1(cur_, qx, b * e, 1, st_);
        project(l.q, cur_, dq_, b, qx);
        project(l.k, cur_, dk_, b, qx, &l.v, dv_);
        ds_rope(dq_, draft_heads_, b, l.q_norm, draft_eps_, draft_theta_, pos, nullptr, 0, nullptr, nullptr, st_);
        ds_rope(dk_, draft_kv_, b, l.k_norm, draft_eps_, draft_theta_, pos, l.keys, draft_ring_, dv_, l.values, st_, l.tags);
        ds_attend(dq_, l.keys, l.values, l.tags, draft_ring_, pos, draft_window_ - 1, b, draft_heads_,
                  draft_kv_, 1.f / std::sqrt(128.f), part_, da_, st_);
        project(l.out, da_, xn_, b);
        conv(l.attn_base, 1);
        rms_norm(mlp_, l.ffn_norm, xn_, e, b, draft_eps_, st_);
        project(l.ffn_proj, xn_, dynamic_, b);
        conv(l.ffn_base, 0);
        project(l.gate, cur_, g_, b, nullptr, &l.up, u_);
        if (draft_fragments_ && b==8 && l.down.type==kTypeQ4_0 && l.down.scale==1.f) {
            muse_fragments8(g_,u_,MuseInput8::SwiGLU,packed_x_,l.down.p,xn_,n_ff_,e,st_,nullptr,nullptr,true);
        } else {
            swiglu_clamp(g_, u_, h_, b * n_ff_, INFINITY, st_);
            project(l.down, h_, xn_, b);
        }
        conv(l.ffn_base, 1);
    }
    rms_norm(mlp_ + e, final_norm_, xn_, e, nd, draft_eps_, st_);
    const bool indexed = staged && shortlist && nd == 7;
    const int vocab = indexed ? shortlist : n_vocab_;
    if (indexed) {
        kernels::native_quantize_q8_1(xn_, q8_, n_embd_ * nd, 1, st_);
        mmvq_rows_indexed(output_.type, output_.p, draft_ids_, q8_, draft_logits_,
                          n_embd_, vocab, nd, st_);
    } else if (iq2_grid_ || direct_) project(output_, xn_, draft_logits_, nd);
    else lin(output_, xn_, draft_logits_, nd);
    lin(selector_, xn_, projected_, nd);
    ds2_topk(draft_logits_, vocab, vocab, nd, indices_, scores_, partial_indices_, partial_scores_, st_);
    if (indexed) muse_remap_top16(indices_, draft_ids_, vocab, nd, st_);
    muse_select_q4(indices_, scores_, projected_, prev_.p, next_code_.p, token, nd, n_vocab_, draft_picks_, st_);
    if (staged && nd == 7) {
        // The selector reuses draft_logits_ after top-k and the linear picks.
        // Both device-to-host copies complete at the existing draft fence.
        queue_tree(staged);
        tree_ready_ = true;
    }
    ck(cudaMemcpyAsync(h_block_, draft_picks_, nd * sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(st_)), "Muse guesses");
    sync_st("Muse DFlash2");
    block_n_ = nd;
}

// Greedy Muse-only selector. The prefix contains exactly the tokens
// emitted by this generation, ending with its anchor. No reference tokens are read.
void MuseGlimmer::load_tree(const char* path) {
    if (!path || !*path) return;
    const char* fuse = std::getenv("STRATA_MUSE_FUSE_TREE");
    fuse_tree_ = fuse && std::strcmp(fuse, "1") == 0;
    if (opt_.window!=8 || n_vocab_!=202048 || n_ff_!=19968 || n_head_!=32 || n_layer_!=52 || kv_.front()!=2 || dim_swa_!=128 ||
        n_embd_!=6656 || dim_full_!=128 || opt_.max_context>65536)
        throw std::runtime_error("Muse tree requires dense Muse 1.5, window 8, context <= 65536");
    std::ifstream in(path,std::ios::binary);
    char magic[8];
    if (!in.read(magic, sizeof(magic))) throw std::runtime_error("Missing Muse tree header");
    if (std::memcmp(magic, "MUSETR01", 8))
        throw std::runtime_error("Metal Muse tree requires MUSETR01");
    constexpr int params = 1634;
    std::vector<float> weights(params);
    const size_t bytes = weights.size() * sizeof(float);
    if (!in.read(reinterpret_cast<char*>(weights.data()), bytes) || in.peek() != EOF)
        throw std::runtime_error("Invalid Muse tree weights");
    for (float v : weights) if (!std::isfinite(v)) throw std::runtime_error("Nonfinite Muse tree weights");
    tree_weights_ = static_cast<float*>(dmalloc(bytes, "Muse tree weights"));
    ck(cudaMemcpy(tree_weights_, weights.data(), bytes, cudaMemcpyHostToDevice), "Muse tree weights");
    tree_prefix_=static_cast<int32_t*>(dmalloc(opt_.max_context*sizeof(int32_t),"Muse tree prefix"));
    tree_result_=static_cast<Picks*>(dmalloc(sizeof(Picks),"Muse tree result"));
    tree_host_=static_cast<Picks*>(hmalloc(sizeof(Picks),"Muse tree readback"));
    const char* shortlist = std::getenv("STRATA_MUSE_DRAFT_IDS");
    if (shortlist && *shortlist && fuse_tree_ && split_iq4_ &&
        n_vocab_ == 202048 && output_.type == uint32_t(quant::Type::Q6_K) &&
        output_.scale == 1.f && output_.n_in == n_embd_ && output_.n_out == n_vocab_) {
        std::vector<int32_t> base;
        std::string error;
        if (!load_draft_vocab_file(shortlist, n_vocab_, base, error)) throw std::invalid_argument(error);
        if (base.size() < 1024) throw std::invalid_argument("Muse draft vocabulary is too small");
        draft_base_ = int(base.size());
        draft_present_.resize(n_vocab_);
        for (int id : base) draft_present_[id] = 1;
        draft_ids_ = static_cast<int32_t*>(dmalloc(n_vocab_ * sizeof(int32_t), "Muse draft IDs"));
        ck(cudaMemcpy(draft_ids_, base.data(), base.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
           "Muse draft base vocabulary");
        std::fprintf(stderr, "Muse indexed draft vocabulary, base %d plus context\n", draft_base_);
    }
    std::fprintf(stderr,"Muse neural tree %d params, 7 nodes\n", params);
}
void MuseGlimmer::stage_tree_prefix(const int32_t* history, int total, int n, int32_t token) {
    staged_rows_ = 0;
    staged_vocab_ = 0;
    if (!fuse_tree_ || n < 1 || n > opt_.max_context || total < n || history[total-1] != token) return;
    ck(cudaMemcpyAsync(tree_prefix_, history + total - n, n * sizeof(int32_t),
                       cudaMemcpyHostToDevice, cs(st_)), "Muse stage prefix");
    staged_rows_ = n;
    if (!draft_ids_) return;

    // Only already-committed tokens can extend the base vocabulary. Rebuild
    // the tail from scratch so no entry leaks across requests or KV rewinds.
    draft_extra_.clear();
    for (int i = std::max(0, total - 4096); i < total; ++i) {
        const int id = history[i];
        if (id >= 0 && id < n_vocab_ && !draft_present_[id]) draft_extra_.push_back(id);
    }
    std::sort(draft_extra_.begin(), draft_extra_.end());
    draft_extra_.erase(std::unique(draft_extra_.begin(), draft_extra_.end()), draft_extra_.end());
    staged_vocab_ = draft_base_ + int(draft_extra_.size());
    if (draft_extra_.empty()) return;
    ck(cudaMemcpyAsync(draft_ids_ + draft_base_, draft_extra_.data(), draft_extra_.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice, cs(st_)), "Muse stage draft vocabulary");
}

void MuseGlimmer::queue_tree(int n) {
    muse_tree_select(indices_,scores_,projected_,prev_.p,next_code_.p,draft_logits_,tree_weights_,
                     tree_prefix_,n,n_vocab_,tree_result_,st_);
    ck(cudaMemcpyAsync(tree_host_,tree_result_,sizeof(Picks),cudaMemcpyDeviceToHost,cs(st_)),"Muse tree");
}

void MuseGlimmer::select_tree(const int32_t* prefix,int n,int32_t token,PolyTreeSpec& tree,int32_t* d) {
    if (!tree_weights_ || block_n_!=7 || n<1 || n>opt_.max_context || prefix[n-1]!=token)
        throw std::runtime_error("Invalid Muse tree prefix or draft");
    if (!tree_ready_) {
        ck(cudaMemcpyAsync(tree_prefix_,prefix,n*sizeof(int32_t),cudaMemcpyHostToDevice,cs(st_)), "Muse prefix");
        queue_tree(n);
        sync_st("Muse select tree");
    } else {
        ++fused_tree_calls_;
        tree_ready_ = false;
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
        if (node<i || node>=8 || cur_tree_.depth[node]!=i ||
            (i && cur_tree_.parent[node]!=path.idx[i-1])) throw std::runtime_error("Invalid Muse path");
        move|=node!=i;
    }
    ++tree_kept_;
    if(move) {
        ++tree_moves_;
        for(int il=0;il<n_layer_;++il) {
            auto& b=blocks_[il];
            muse_tree_commit(b.keys,b.vals,pos_,b.swa?ring_:0,features_,il==0?5*n_embd_:0,n,path,st_);
        }
    }
    // Preserve the eight-row projection numerics. The unused tail is speculative:
    // the next draft overwrites it before it can enter the verified prefix.
    encode(8);
}

}  // namespace strata::poly
