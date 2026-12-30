// Single-sequence NemoChonk for Apple Silicon. Keep the token protocol and
// tensor layout in sync with src/poly/nemochonk.cu.
#include "nemochonk.hpp"
#include "memory_snapshot.hpp"
#include "nemochonk_auto.hpp"
#include "nemochonk_launch.hpp"
#include "nemochonk_selector.hpp"
#include "quantized.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <Metal/Metal.hpp>
#include <mach/mach.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <array>
#include <charconv>
#include <cstdlib>
#include <dispatch/dispatch.h>
#include <set>
#include <numeric>
#include "../image/vae/safetensors_lite.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace strata::poly {
namespace {
using namespace strata::kernels;
using Byte = unsigned char;
using nano_auto::MiB;
constexpr int D = 3072, Vocab = NemoChonk::vocab, Layers = 40;
constexpr int Context = NemoChonk::context, IndexDim = 128, IndexHeads = 4;
constexpr float IndexEps = 1e-6f, Eps = 1e-5f;
constexpr int Groups = 24, Key = 128, Inner = 1536, Steps = 3, Channels = D + Steps*(D+Inner);
constexpr int Experts = 512, Top = 10, Latent = 768, Wide = 4096;
constexpr size_t EmbeddingRow = D/32*34; // Q8_0
constexpr int DraftGlobalWindow = 16384; // TensorFold Metal, final draft layer only.
namespace draft {
constexpr int Block = 16, KV = 1024;
constexpr int window(bool local) { return local ? 4096 : DraftGlobalWindow; }
} // namespace draft
constexpr int Tile = 8; // native_mmvq reads up to eight input columns in one pass.

void check(gpu::Error status) {
    if (status != gpu::kSuccess) throw std::runtime_error(gpu::error_string(status));
}
void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

// Eight MQA layers, FP32 keys and values plus the index keys for sparse
// attention. Leave room for recurrent state, the tile, Metal and compilation.
using Staged = std::set<std::string>;
constexpr size_t SnapshotFloats = (Layers-8)*(Inner*Key+3*Channels)+3*D;
size_t snapshot_size(int ctx, bool dflash) {
    // At most one extra copy of each physical draft ring.
    const size_t slots = 4*std::min(ctx,draft::window(true)+draft::Block) +
                         std::min(ctx,draft::window(false)+draft::Block);
    return SnapshotFloats + (dflash ? 2*draft::KV*slots : 0);
}
nano_auto::Inputs budget(const GgufModel& model, int depth, bool dflash,
                         bool chat_cache, int requested = 0, Staged* staged = nullptr, uint64_t limit = 0) {
    nano_auto::Inputs hw;
    auto* ctx = model.meta().get("nemochonk.context_length");
    require(ctx && ctx->num() >= 2 && ctx->num() <= NemoChonk::max_context, "invalid Nano context");
    const auto* embedding = model.find("token_embd.weight");
    require(embedding && embedding->type == 8 && embedding->shape.size() >= 2 &&
            embedding->shape[0] == D && embedding->shape[1] == Vocab &&
            tensor_payload_bytes(*embedding) == EmbeddingRow*Vocab, "expected Nano Q8_0 embeddings");
    size_t total;
    check(gpu::mem_get_info(&hw.available, &total));
    for (size_t i = 0; i < model.size(); ++i) {
        size_t bytes = model.shard(i).file_size();
        if (model.shard(i).find("token_embd.weight")) {
            require(bytes >= EmbeddingRow*Vocab,"truncated Nano embedding");
            bytes -= EmbeddingRow*Vocab;
        }
        require(bytes <= SIZE_MAX-hw.fixed,"invalid Nano shard size");
        hw.fixed += bytes;
    }
    // Each speculative position snapshots the recurrent state. DFlash
    // also holds Q4_0 weights, BF16 selector tables and four local rings.
    const size_t reserve = (1536 + depth*32 + (dflash ? 896 : 0))*MiB +
        (chat_cache ? sizeof(float)*snapshot_size(requested ? requested : DraftGlobalWindow+draft::Block,dflash) : 0);
    // Keep room for active applications in addition to the Metal limit.
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    uint64_t physical = 0;
    size_t len = sizeof(physical);
    if (sysctlbyname("hw.memsize",&physical,&len,nullptr,0) == 0 &&
        host_statistics64(mach_host_self(),HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm),&count) == KERN_SUCCESS) {
        const size_t busy = (size_t(vm.wire_count)+vm.compressor_page_count)*vm_page_size;
        require(busy < physical-physical/6,"insufficient unified memory for Nano Metal");
        hw.available = std::min<size_t>(hw.available,physical-physical/6-busy);
        // Inspection is Auto-only. Metal's recommended set does not include
        // pageable GGUF rows or temporary buffers during draft packing.
        // Leave two fifths of unified memory for those pages and macOS.
        if (!staged) hw.available = std::min<size_t>(hw.available,physical*3/5);
    }
    // Never expand the plan between inspection and mapping the weights.
    if (limit) hw.available = std::min<size_t>(hw.available,limit);
    // Optionally leave more room for other applications and pageable
    // expert rows. Never raise Metal's or the system's working-set limit.
    if (const char* raw = std::getenv("STRATA_NANO_METAL_WORKING_SET_MIB"); raw && *raw) {
        size_t mib = 0;
        const auto end = raw+std::strlen(raw);
        auto parsed = std::from_chars(raw,end,mib);
        require(parsed.ec == std::errc{} && parsed.ptr == end && mib && mib <= SIZE_MAX/MiB,
                "invalid STRATA_NANO_METAL_WORKING_SET_MIB");
        hw.available = std::min(hw.available,mib*MiB);
    }
    const size_t draft_kv = dflash ? 8192 : 0;
    const size_t bytes_per_token = 8*4*(512+IndexDim);
    // Auto prefers resident experts and stages only enough layers to make
    // a 32K window practical. Explicit windows can stage additional layers.
    size_t goal = requested ? requested : std::min<size_t>(32768,ctx->num());
    size_t required = reserve + goal*bytes_per_token + std::min<size_t>(goal,DraftGlobalWindow)*draft_kv;
    if (hw.fixed+required > hw.available) {
        hw.fixed += 224*MiB; // one 8 x 10 up/down pair, shared across staged layers
        for (int i = 0; i < Layers && hw.fixed+required > hw.available; ++i) {
            const auto prefix = "blk."+std::to_string(i)+".ffn_";
            for (const char* suffix : {"up_exps.weight","down_exps.weight"}) {
                auto name = prefix+suffix;
                if (auto t = model.find(name)) {
                    const size_t bytes = tensor_payload_bytes(*t);
                    require(bytes <= hw.fixed,"invalid Nano expert size");
                    hw.fixed -= bytes;
                    if (name == prefix+"up_exps.weight") ++hw.staged_layers;
                    if (staged) staged->insert(name);
                }
            }
        }
    }
    // A speculative plan can fail while a smaller plan still fits.
    if (hw.available < hw.fixed+reserve+2*16384) return hw;
    const size_t room = hw.available-hw.fixed-reserve;
    size_t window = room/(bytes_per_token+draft_kv);
    if (window >= DraftGlobalWindow) window = (room-DraftGlobalWindow*draft_kv)/bytes_per_token;
    if (window < Context) window = std::min<size_t>(Context,room/(8*4*512+draft_kv));
    hw.max_context = int(std::min<size_t>(window,ctx->num()));
    hw.mx = false;
    return hw;
}

struct Memory {
    gpu::Stream stream = nullptr;
    std::vector<void*> allocations, mappings;
    size_t allocated = 0;
    Memory() { check(gpu::stream_create(&stream)); }
    ~Memory() {
        gpu::stream_synchronize(stream);
        gpu::stream_destroy(stream);
        for (auto p : allocations) gpu::free_device(p);
        for (auto p : mappings) gpu::host_unregister(p);
    }
    template<class T> T* alloc(size_t count) {
        void* p = nullptr;
        check(gpu::malloc_device_raw(&p,count*sizeof(T)));
        allocations.push_back(p);
        allocated += count*sizeof(T);
        return static_cast<T*>(p);
    }

    // Register the file mapping as Metal buffers, splitting at tensor
    // boundaries so even a large expert bank always has one GPU address.
    void map(const GgufModel& model, const Staged& staged) {
        for (size_t i = 0; i < model.size(); ++i) {
            const auto& file = model.shard(i);
            std::vector<std::pair<size_t,size_t>> spans;
            for (const auto& t : file.tensors()) {
                require(model.in_bounds(t,i), "invalid Nano tensor: " + t.name);
                if (t.name == "token_embd.weight" || staged.count(t.name)) continue;
                size_t start = file.data_start() + t.offset;
                spans.emplace_back(start,start + tensor_payload_bytes(t));
            }
            std::sort(spans.begin(),spans.end());
            size_t base = 0, end = 0;
            auto add = [&] {
                auto p = const_cast<Byte*>(file.mapped_base()) + base;
                check(gpu::host_register(p,end-base,0));
                mappings.push_back(p);
            };
            for (auto [lo,hi] : spans) {
                require(lo >= end && hi > lo, "overlapping or empty Nano tensor");
                if (!end || hi-base > 2048*MiB || lo-end >= MiB) {
                    if (end) add();
                    base = lo & ~size_t(16383);
                }
                end = hi;
            }
            if (end) add();
        }
    }
};

using nano_metal::Args;
struct Matrix { int in = 0, out = 0; const Byte* data = nullptr; int type = 0; };
struct ExpertBank {
    int type = 0;
    const void* const* table = nullptr;
    const Byte* mapped = nullptr;
    size_t stride = 0;
};
struct Connection {
    const float *read = nullptr, *write = nullptr, *norm = nullptr;
    const uint16_t* mix = nullptr;
};

#include "nemochonk_dflash.hpp"

struct Layer {
    float *states = nullptr, *histories = nullptr;
    Connection attn, ffn;
    Matrix q, k, v, out, gate, alpha, beta;
    const float *conv = nullptr, *decay = nullptr, *dt = nullptr, *scale = nullptr;
    float *state = nullptr, *history = nullptr, *keys = nullptr, *values = nullptr;
    Matrix idx_k, idx_q, idx_proj;
    const float *idx_kn = nullptr, *idx_kb = nullptr, *idx_qn = nullptr, *idx_qb = nullptr;
    float* idx_keys = nullptr;
    Matrix up, down, compress, expand;
    ExpertBank up_experts, down_experts;
    const float *router = nullptr, *shortcut = nullptr;
    const float* bias = nullptr;
    const float *pre_norm = nullptr, *routed_norm = nullptr;
};

class NanoMetal final : public NemoChonk {
    GgufModel model;
    const GgufFile& file;
    int context_limit, capacity;
    const bool deterministic;
    bool step_pending = false;
    Memory mem;
    Staged staged;
    Byte* staging[2]{};
    size_t stage_bytes = 0;
    bool pages_advised = false;
    int* slots = nullptr;
    int depth;
    std::unique_ptr<draft::TensorFold> drafter;
    Layer layers[Layers];
    float expert_scale = 0;
    Matrix head;
    const Byte* embedding;
    Byte* input_rows;
    const float *norm_head, *read_head;
    int *picks, *selected = nullptr, *invalid;
    float *streams, *x, *skip, *qkv, *gated, *alpha, *beta, *update, *shared;
    float *hidden, *latent, *scores, *weights, *expert_out, *output;
    float *index_weights = nullptr, *index_query = nullptr, *index_scores = nullptr;
    Byte* quant;
    float* last = nullptr;
    bool verifying = false;
    bool auto_verify = false;
    int block_start = 0;
    int accepted[max_depth+1]{};

    bool draft_active = false;
    float* snapshot = nullptr;
    std::vector<int> live, prompt;
    int reused = 0;
    bool prompt_draft = false;

    void select_row(int current, bool restore_state) {
        if (restore_state) {
            for (const auto& l : layers) if (l.state) {
                auto restore = [&](float* dst, const float* saved, int width) {
                    check(gpu::memcpy_async(dst,saved+current*width,width*sizeof(float),
                                            gpu::kDeviceToDevice,mem.stream));
                };
                restore(l.state,l.states,Inner*Key);
                restore(l.history,l.histories,3*Channels);
            }
        }
        last = streams+current*3*D;
    }

    void checkpoint(bool save) {
        // Attention keys, values and sparse index rows are append-only.
        // Recurrence, the final readout and draft rings change in place.
        float* cursor = snapshot;
        auto transfer = [&](float* buffer, size_t elements) {
            check(gpu::memcpy_async(save ? cursor : buffer,save ? buffer : cursor,
                                    elements*sizeof(float),gpu::kDeviceToDevice,mem.stream));
            cursor += elements;
        };
        for (const auto& l : layers) if (l.state) {
            transfer(l.state,Inner*Key);
            transfer(l.history,3*Channels);
        }
        if (!save) last = streams;
        transfer(last,3*D);
        if (prompt_draft) drafter->checkpoint(int(prompt.size()),transfer);
    }

    const strata::MetaValue& meta(const std::string& key) const {
        auto p = file.get("nemochonk." + key);
        require(p != nullptr, "missing nemochonk." + key);
        return *p;
    }

    void validate() {
        auto arch = file.get("general.architecture");
        require(arch && arch->s == "nemochonk", "expected a NemoChonk GGUF");
        const auto* eos_id = file.get("tokenizer.ggml.eos_token_id");
        const auto* pre = file.get("tokenizer.ggml.pre");
        require(eos_id && eos_id->u == eos && pre && pre->s == "tekken-num3", "unsupported Nano tokenizer");
        auto expect = [&](const char* key, int value) {
            require(meta(key).num() == value, std::string("unsupported nemochonk.") + key);
        };
        expect("block_count", Layers);
        expect("embedding_length", D);
        expect("vocab_size", Vocab);
        expect("hyper_connection.count", 3);
        expect("attention.head_count", 16);
        expect("attention.key_length", 256);
        expect("attention.value_length", 256);
        expect("ssm.group_count", Groups);
        expect("ssm.time_step_rank", Groups);
        expect("ssm.state_size", Key);
        expect("ssm.inner_size", Inner);
        expect("ssm.conv_kernel", 4);
        expect("expert_count", Experts);
        expect("expert_used_count", Top);
        expect("expert_shared_count", 1);
        expect("expert_weights_norm", 1);
        expect("expert_gating_func", 2);
        expect("moe_latent_size", Latent);
        expert_scale = float(meta("expert_weights_scale").num());
        require(std::isfinite(expert_scale) && expert_scale > 0 && meta("router_bias_space").s == "score",
                "unsupported routing");
        require(meta("attention.indexer.top_k").num() >= Context && meta("context_length").num() >= context_limit &&
                float(meta("attention.layer_norm_rms_epsilon").num()) == Eps &&
                !file.get("nemochonk.ssm.decay_min") && !file.get("nemochonk.nextn_predict_layers"),
                "unsupported attention, decay or draft configuration");
        if (context_limit > Context) {
            expect("attention.indexer.top_k", Context);
            expect("attention.indexer.head_count", IndexHeads);
            expect("attention.indexer.key_length", IndexDim);
            require(float(meta("attention.layer_norm_epsilon").num()) == IndexEps, "unsupported indexer epsilon");
        }
        for (auto key : {"attention.head_count_kv", "feed_forward_length", "expert_feed_forward_length"}) {
            auto& field = meta(key);
            require((field.elem == strata::MetaType::I32 || field.elem == strata::MetaType::U32) && field.items.size() == Layers,
                    std::string("invalid layer array: ") + key);
        }
        const auto& kv = meta("attention.head_count_kv").items;
        require(std::count_if(kv.begin(),kv.end(),[](const auto& h) { return h.u == 1; }) == 8,
                "unexpected number of Nano MQA layers");
    }

    struct TensorView { int type; size_t bytes; const Byte* data; };
    TensorView tensor(const std::string& name, int a, int b, int c, int type) const {
        size_t shard = 0;
        auto t = model.find(name, &shard);
        require(t != nullptr, "missing " + name);
        auto dim = [&](size_t i) { return i < t->shape.size() ? t->shape[i] : uint64_t(1); };
        require(dim(0) == a && dim(1) == b && dim(2) == c && dim(3) == 1 &&
                (type < 0 || t->type == type) && model.in_bounds(*t, shard),
                "bad shape, type or payload for " + name);
        if (staged.count(name))
            return {int(t->type),tensor_payload_bytes(*t),model.shard(shard).tensor_data(*t)};
        void* ptr;
        check(gpu::host_device_pointer_raw(&ptr,const_cast<Byte*>(model.shard(shard).tensor_data(*t))));
        return {int(t->type),tensor_payload_bytes(*t),static_cast<const Byte*>(ptr)};
    }
    const float* vector_f32(const std::string& name, int a, int b = 1) {
        return reinterpret_cast<const float*>(tensor(name,a,b,1,0).data);
    }
    Matrix matrix(const std::string& name, int in, int out) {
        auto t = tensor(name,in,out,1,8);
        return {in,out,t.data,t.type};
    }
    ExpertBank bank(const std::string& name, int in, int out) {
        auto t = tensor(name,in,out,Experts,-1);
        require(t.type == 21 || t.type == 22, "expected IQ2_S or IQ3_S experts: " + name);
        const size_t stride = t.bytes/Experts;
        const bool page = staged.count(name) != 0;
        const int rows = page ? capacity*Top : Experts;
        const Byte* base = t.data;
        if (page) {
            auto& stage = staging[in == Latent ? 0 : 1];
            constexpr size_t max_row = size_t(Wide)*Latent/256*110; // IQ3_S
            require(stride <= max_row,"unexpected Nano expert row size");
            if (!stage) {
                stage = mem.alloc<Byte>(rows*max_row);
                stage_bytes += rows*max_row;
            }
            base = stage;
        }
        auto table = mem.alloc<const void*>(rows);
        auto host = static_cast<const void**>(gpu::host_view(table));
        for (int i = 0; i < rows; ++i) host[i] = base + i*stride;
        check(gpu::metal::register_indirect(table,host,rows));
        return {t.type,table,page ? t.data : nullptr,stride};
    }

    void load(int i) {
        Layer& l = layers[i];
        std::string prefix = "blk." + std::to_string(i) + ".";
        auto connection = [&](std::string kind) {
            std::string hc = prefix + "hc_" + kind;
            auto mix = tensor(hc + "_mix.weight", 3, 3, 1, 1);
            return Connection{vector_f32(hc + "_read.weight", 3), vector_f32(hc + "_write.weight", 3),
                              vector_f32(prefix + kind + "_norm.weight", D), reinterpret_cast<const uint16_t*>(mix.data)};
        };
        l.attn = connection("attn");
        auto kv = meta("attention.head_count_kv").items[i].u;
        require(kv <= 1, "invalid KV head count");
        l.q = matrix(prefix + "attn_q.weight", D, kv ? 4096 : D);
        l.k = matrix(prefix + "attn_k.weight", D, kv ? 256 : Steps*D);
        l.v = matrix(prefix + "attn_v.weight", D, kv ? 256 : Steps*Inner);
        l.out = matrix(prefix + "attn_output.weight", kv ? 4096 : Inner, D);
        if (kv) {
            l.keys = mem.alloc<float>(size_t(context_limit)*256);
            l.values = mem.alloc<float>(size_t(context_limit)*256);
            if (context_limit > Context) {
                const auto idx = prefix + "indexer.";
                l.idx_k = matrix(idx + "attn_k.weight", D, IndexDim);
                l.idx_q = matrix(idx + "attn_q_b.weight", D, IndexHeads*IndexDim);
                l.idx_proj = matrix(idx + "proj.weight", D, IndexHeads);
                l.idx_kn = vector_f32(idx + "k_norm.weight", IndexDim);
                l.idx_kb = vector_f32(idx + "k_norm.bias", IndexDim);
                l.idx_qn = vector_f32(idx + "q_norm.weight", D);
                l.idx_qb = vector_f32(idx + "q_norm.bias", D);
                l.idx_keys = mem.alloc<float>(size_t(context_limit)*IndexDim);
            }
        } else {
            l.gate = matrix(prefix + "attn_gate.weight", D, Inner);
            l.alpha = matrix(prefix + "ssm_alpha.weight", D, Groups);
            l.beta = matrix(prefix + "ssm_beta.weight", D, Groups*Steps);
            l.conv = vector_f32(prefix + "ssm_conv1d.weight", 4, Channels);
            l.decay = vector_f32(prefix + "ssm_a.weight", Groups);
            l.dt = vector_f32(prefix + "ssm_dt.bias", Groups);
            l.scale = vector_f32(prefix + "ssm_norm.weight", Inner);
            l.history = mem.alloc<float>(3*Channels);
            l.state = mem.alloc<float>(Inner*Key);
            if (depth) {
                l.states = mem.alloc<float>(depth*Inner*Key);
                l.histories = mem.alloc<float>(depth*3*Channels);
            }
        }
        auto dense = meta("feed_forward_length").items[i].u;
        auto expert = meta("expert_feed_forward_length").items[i].u;
        if (!dense && !expert) return;
        require((dense == 12288 && !expert) || (!dense && expert == Wide), "invalid feed-forward widths");
        l.ffn = connection("ffn");
        if (dense) {
            l.up = matrix(prefix + "ffn_up.weight", D, 12288);
            l.down = matrix(prefix + "ffn_down.weight", 12288, D);
            return;
        }
        l.shortcut = vector_f32(prefix + "hc_moe_read.weight", 3);
        l.pre_norm = vector_f32(prefix + "ffn_pre_exp_norm.weight", D);
        l.router = vector_f32(prefix + "ffn_gate_inp.weight", D, Experts);
        l.bias = vector_f32(prefix + "exp_probs_b.bias", Experts);
        l.compress = matrix(prefix + "ffn_latent_down.weight", D, Latent);
        l.expand = matrix(prefix + "ffn_latent_up.weight", Latent, D);
        l.routed_norm = vector_f32(prefix + "ffn_routed_norm.weight", Latent);
        l.up_experts = bank(prefix + "ffn_up_exps.weight", Latent, Wide);
        l.down_experts = bank(prefix + "ffn_down_exps.weight", Wide, Latent);
        l.up = matrix(prefix + "ffn_up_shexp.weight", D, Wide);
        l.down = matrix(prefix + "ffn_down_shexp.weight", Wide, D);
    }

    void run(const char* name, Args args, int gx, int gy = 1, int threads = 32) {
        nano_metal::launch(mem.stream,name,args,gx,gy,threads);
    }
    void multiply(const Matrix& w, float* dst, int n) {
        // Multi-row Metal kernels can change reduction order. A small
        // change to an index score may replace one of the selected keys.
        // Match single-token decode during verification on sparse prefixes.
        if (verifying) {
            if (native_mmvq_decode_rows(w.type,w.data,quant,dst,w.in,w.out,n,mem.stream)) return;
            for (int j = 0; j < n; ++j)
                native_mmvq(w.type,w.data,quant+j*native_q8_1_bytes(w.in),dst+j*w.out,w.in,w.out,1,mem.stream);
        } else {
            native_mmvq(w.type,w.data,quant,dst,w.in,w.out,n,mem.stream);
        }
    }
    void project(const Matrix& w, const float* src, float* dst, int n) {
        native_quantize_q8_1(src,quant,w.in,n,mem.stream);
        multiply(w,dst,n);
    }

    void attend(const Layer& l, int pos, int n, bool save, uint32_t paths) {
        native_quantize_q8_1(x,quant,D,n,mem.stream);
        if (l.keys) {
            multiply(l.q,qkv,n);
            multiply(l.k,l.keys+size_t(pos)*256,n);
            multiply(l.v,l.values+size_t(pos)*256,n);
            bool sparse = pos+n > Context;
            if (l.idx_keys) {
                auto k = l.idx_keys+size_t(pos)*IndexDim;
                multiply(l.idx_k,k,n);
                run("nano_index_norm",{{k,l.idx_kn,l.idx_kb,k},IndexDim},n);
                if (sparse) {
                    multiply(l.idx_proj,index_weights,n);
                    run("nano_index_norm",{{x,l.idx_qn,l.idx_qb,shared},D},n);
                    project(l.idx_q,shared,index_query,n);
                    if (save) {
                        run("nano_index",{{index_query,index_weights,l.idx_keys,index_scores},pos+n,pos,
                            1.f/std::sqrt(float(IndexDim*IndexHeads)),paths},(pos+n+7)/8,n);
                    } else {
                        idx_score(index_query,index_weights,l.idx_keys,index_scores,pos+n,IndexDim,IndexHeads,
                                  1,pos,n,mem.stream);
                    }
                    run("nano_select",{{index_scores,selected},pos+n,pos,0,paths},n,1,256);
                }
            }
            run("nano_mqa",{{qkv,l.keys,l.values,gated,sparse ? selected : nullptr},n,pos,0,paths},16,n,256);
        } else {
            multiply(l.q,hidden,n);
            multiply(l.k,hidden+n*D,n);
            multiply(l.v,hidden+n*4*D,n);
            multiply(l.gate,gated,n);
            multiply(l.alpha,alpha,n);
            multiply(l.beta,beta,n);
            run("nano_conv",{{hidden,l.history,l.conv,qkv,save ? l.histories : nullptr},n,0,0,paths},Channels/256,1,256);
            run("nano_keys",{{qkv}},4*Groups,n);
            run("nano_delta",{{l.state,qkv,alpha,beta,l.decay,l.dt,gated,save ? l.states : nullptr},n,0,0,paths},Inner);
            run("nano_groups",{{gated,l.scale}},Groups,n);
        }
        project(l.out,gated,update,n);
    }

    void experts(const Layer& l, int n) {
        run("nano_route",{{skip,l.router,scores}},Experts,n);
        run("nano_top",{{scores,l.bias,picks,weights,invalid},n,0,expert_scale},n);
        project(l.compress,skip,latent,n);
        const int* route_ids = picks;
        if (l.up_experts.mapped) {
            // The route must be ready and both staging buffers idle. The
            // next staged layer reuses these buffers on the same stream.
            finish();
            auto route = static_cast<const int*>(gpu::host_view(picks));
            // Several rows can route to the same expert. Preserve pick order
            // and weights, but give each distinct pair of matrices one slot.
            auto host = static_cast<int*>(gpu::host_view(slots));
            std::array<int,Experts> slot;
            slot.fill(-1);
            struct Copies {
                const ExpertBank& up;
                const ExpertBank& down;
                Byte* dst[2];
                int ids[Tile*Top];
            } copies{l.up_experts, l.down_experts,
                     {static_cast<Byte*>(gpu::host_view(staging[0])),
                      static_cast<Byte*>(gpu::host_view(staging[1]))}, {}};
            int used = 0;
            for (int j = 0; j < n*Top; ++j) {
                const int id = route[j];
                require(unsigned(id) < Experts,"invalid Nano expert index");
                if (slot[id] < 0) {
                    copies.ids[used] = id;
                    slot[id] = used++;
                }
                host[j] = slot[id];
            }
            // Each pair writes disjoint rows. dispatch_apply_f joins the
            // copies before either of the two GPU products can read them.
            dispatch_apply_f(used, DISPATCH_APPLY_AUTO, &copies, [](void* ctx, size_t i) {
                const auto& c = *static_cast<const Copies*>(ctx);
                for (int side = 0; side < 2; ++side) {
                    const auto& bank = side ? c.down : c.up;
                    std::memcpy(c.dst[side]+i*bank.stride,bank.mapped+c.ids[i]*bank.stride,bank.stride);
                }
            });
            route_ids = slots;
        }
        auto product = [&](const ExpertBank& bank, const float* src, float* dst, int in, int out, int every) {
            native_quantize_q8_1(src,quant,in,n*Top/every,mem.stream);
            MmvqIds ids{bank.table,route_ids,0,quant,native_q8_1_bytes(in),every,dst,size_t(out)};
            require(native_mmvq_ids(bank.type,ids,n*Top,in,out,mem.stream,verifying ? Top : n*Top),"unsupported Nano expert");
        };
        product(l.up_experts,latent,hidden,Latent,Wide,Top);
        run("nano_act",{{hidden}},n*Top*Wide/256,1,256);
        product(l.down_experts,hidden,expert_out,Wide,Latent,1);
        run("nano_combine",{{expert_out,weights,l.routed_norm,latent}},n);
        project(l.expand,latent,update,n);
    }

    void forward(const int* ids, int pos, int n, bool save = false, uint32_t paths = 0) {
        for (int j = 0; j < n; ++j) require(ids[j] >= 0 && ids[j] < Vocab,"token out of range");
        // A forced reasoning close can skip logits() after step(), even at
        // STOP. Retire that read before overwriting the shared input rows.
        if (step_pending) finish();
        // The embedding table is accessed once per token. Keep it pageable
        // and stage just the selected Q8_0 rows in the shared input buffer.
        auto rows = static_cast<Byte*>(gpu::host_view(input_rows));
        for (int j = 0; j < n; ++j)
            std::memcpy(rows+j*EmbeddingRow,embedding+ids[j]*EmbeddingRow,EmbeddingRow);
        run("nano_start",{{input_rows,streams}},D/256,n,256);
        auto capture = [&](int slot) {
            run("nano_capture",{{x,drafter->features},slot,draft::Taps},D/256,n,256);
        };
        for (const auto& l : layers) {
            const auto& a = l.attn;
            run("nano_read",{{streams,a.read,a.norm,x}},n);
            // TensorFold block_readout is the next mixer's normalized input.
            // Capture before the feed-forward path reuses x.
            if (draft_active) {
                for (int k = 0; k < draft::Taps-1; ++k)
                    if (&l-layers == draft::LayersTapped[k]+1) capture(k);
            }
            if (l.shortcut) run("nano_read",{{streams,l.shortcut,l.pre_norm,skip}},n);
            attend(l,pos,n,save,paths);
            run("nano_write",{{streams,a.mix,a.write,update}},D/256,n,256);
            const auto& f = l.ffn;
            if (f.read) {
                run("nano_read",{{streams,f.read,f.norm,x}},n);
                project(l.up,x,hidden,n);
                run("nano_act",{{hidden}},n*l.up.out/256,1,256);
                project(l.down,hidden,shared,n);
                if (l.shortcut) experts(l,n);
                run("nano_write",{{streams,f.mix,f.write,shared,l.shortcut ? update : nullptr}},D/256,n,256);
            }
        }
        if (draft_active) {
            // The final block feeds the normalized language model head.
            run("nano_read",{{streams,read_head,norm_head,x}},n);
            capture(draft::Taps-1);
            if (!save) drafter->commit(pos,n);
        }
        last = streams+(n-1)*3*D;
    }
    void finish() {
        check(gpu::stream_synchronize(mem.stream));
        step_pending = false;
        require(!*static_cast<int*>(gpu::host_view(invalid)),"non-finite Nano router score");
    }

public:
    NanoMetal(const std::string& path, int batch, int depth, const std::string& path_df, PrefillOptions opts)
        : model(gguf_split_paths(path)), file(model.meta()), context_limit(opts.context_length),
          capacity(std::min(batch,Tile)), deterministic(opts.deterministic), depth(depth) {
        require(depth >= 0 && depth <= max_depth && batch > depth && batch <= max_batch,"invalid Nano batch");
        validate();
        const int ctx = context_limit;
        auto_verify = opts.working_set_limit != 0;
        auto hw = budget(model,depth,!path_df.empty(),opts.chat_cache,ctx,&staged,opts.working_set_limit);
        require(ctx >= 2 && ctx <= hw.max_context,"context exceeds Nano Metal working set");
        gpu::metal::set_optimize(true);
        gpu::metal::set_scoped_residency(true);
        mem.map(model,staged);
        if (!staged.empty()) {
            slots = mem.alloc<int>(capacity*Top);
            std::fprintf(stderr,"Nano Metal: staging %zu expert layers\n",staged.size()/2);
        }
        size_t shard;
        const auto* emb = model.find("token_embd.weight",&shard);
        embedding = model.shard(shard).tensor_data(*emb);
        head = matrix("output.weight",D,Vocab);
        norm_head = vector_f32("output_norm.weight",D);
        read_head = vector_f32("hc_head_read.weight",3);
        for (int i = 0; i < Layers; ++i) load(i);
        input_rows = mem.alloc<Byte>(capacity*EmbeddingRow);
        invalid = mem.alloc<int>(1);
        streams = mem.alloc<float>(capacity*3*D);
        x = mem.alloc<float>(capacity*D);
        skip = mem.alloc<float>(capacity*D);
        qkv = mem.alloc<float>(capacity*Channels);
        gated = mem.alloc<float>(capacity*4096);
        alpha = mem.alloc<float>(capacity*Groups);
        beta = mem.alloc<float>(capacity*Groups*Steps);
        update = mem.alloc<float>(capacity*D);
        shared = mem.alloc<float>(capacity*D);
        hidden = mem.alloc<float>(capacity*Top*Wide);
        latent = mem.alloc<float>(capacity*Latent);
        scores = mem.alloc<float>(capacity*Experts);
        weights = mem.alloc<float>(capacity*Top);
        picks = mem.alloc<int>(capacity*Top);
        expert_out = mem.alloc<float>(capacity*Top*Latent);
        output = mem.alloc<float>((depth+1)*Vocab);
        quant = mem.alloc<Byte>(native_q8_1_bytes(Wide,capacity*Top));
        if (ctx > Context) {
            index_weights = mem.alloc<float>(capacity*IndexHeads);
            index_query = mem.alloc<float>(capacity*IndexHeads*IndexDim);
            index_scores = mem.alloc<float>(size_t(capacity)*ctx);
            selected = mem.alloc<int>(capacity*Context);
        }
        if (opts.chat_cache) snapshot = mem.alloc<float>(snapshot_size(ctx,!path_df.empty()));
        if (!path_df.empty()) drafter = std::make_unique<draft::TensorFold>(mem,path_df,capacity,depth,ctx);
        std::fprintf(stderr,"Nano Metal: context=%d tile=%d mapped GGUF draft=%s depth=%d\n",
                     ctx,capacity,drafter ? "dflash2-q4" : depth ? "lookup" : "off",depth);
    }

    void suspend_draft() override { draft_active = false; }
    bool has_draft_state() const override { return draft_active; }
    int resume(const int* ids, int count, bool need_draft) override {
        auto matches = [&](const std::vector<int>& prefix) {
            return !prefix.empty() && int(prefix.size()) <= count &&
                   std::equal(prefix.begin(),prefix.end(),ids);
        };
        if (matches(live) && (!need_draft || draft_active)) {
            reused = int(live.size());
        } else if (matches(prompt) && (!need_draft || prompt_draft)) {
            draft_active = prompt_draft;
            checkpoint(false);
            reused = int(prompt.size());
        } else {
            reset();
        }
        return reused;
    }
    void remember(const int* ids, int delivered, int committed) override {
        // Even a tile-aligned live position may include single-row decode
        // steps. Only prefill() can produce a cold-equivalent checkpoint.
        if (deterministic) return;
        if (committed > delivered) {
            // STOP interrupted a verified block. Its anchor was already
            // delivered. KV and draft rows are compacted in accepted order,
            // but recurrence snapshots still use the original tree indices.
            int index = delivered-block_start-1;
            require(index >= 0 && index < depth && accepted[index] < depth,
                    "invalid Nano cancellation position");
            select_row(accepted[index],true);
            committed = delivered;
        }
        live.assign(ids,ids+committed);
    }
    void reset() override {
        live.clear();
        prompt.clear();
        reused = 0;
        draft_active = bool(drafter);
        last = nullptr;
        check(gpu::memset_async(invalid,0,sizeof(int),mem.stream));
        for (const auto& l : layers) if (l.state) {
            check(gpu::memset_async(l.state,0,Inner*Key*sizeof(float),mem.stream));
            check(gpu::memset_async(l.history,0,3*Channels*sizeof(float),mem.stream));
        }
    }
    int prefill(const int* ids, int count, int batch, const std::atomic<uint64_t>* stops, uint64_t epoch) override {
        require(ids && count > 0 && count <= context_limit && batch > 0,"invalid Nano prefill");
        // The last partial tile can use a different reduction order when
        // extended. Replay it in the same batch as a cold prefill, especially
        // for sparse attention where small differences can change top-k.
        const int tile = std::min(batch,capacity);
        if (deterministic && snapshot)
            require(tile == capacity,"deterministic Nano cache requires a fixed prefill tile");
        const int boundary = count-count%tile;
        // When resuming live decode, preserve the prefill checkpoint across
        // short continuations. Deterministic requests only resume prefill.
        const bool save = snapshot && (deterministic || prompt.empty() || count-reused > 2);
        for (int pos = reused; pos < count;) {
            if (stops && stops->load() != epoch) return pos;
            int n = std::min(tile,count-pos);
            forward(ids+pos,pos,n);
            pos += n;
            if (save && pos == boundary) {
                prompt.assign(ids,ids+pos);
                prompt_draft = draft_active;
                checkpoint(true);
            }
            // A STOP may skip logits(), so the token buffer must be safe to
            // overwrite even after the last tile of a cancelled request.
            finish();
        }
        return count;
    }
    void step(int id, int pos) override {
        require(pos >= 0 && pos < context_limit,"position out of range");
        forward(&id,pos,1);
        step_pending = deterministic;
    }
    const float* logits() override {
        require(last != nullptr,"Nano requires a prompt");
        run("nano_read",{{last,read_head,norm_head,x}},1);
        project(head,x,output,1);
        finish();
        return static_cast<const float*>(gpu::host_view(output));
    }
    int greedy_pick() override {
        const float* p = logits();
        return int(std::max_element(p,p+Vocab)-p);
    }
    bool memory_balance(uint64_t host_need, uint64_t gpu_need, bool allow_growth) override {
        if (!memory_auto()) return false;
        // File pages can ease physical RAM pressure but cannot lower currentAllocatedSize.
        if (!host_need) {
            if (!gpu_need && allow_growth) pages_advised = false;
            return false;
        }
        if (pages_advised) return false;
        check(gpu::stream_synchronize(mem.stream));

        // Only whole pages of read-only GGUF spans excluded from Memory::map.
        // The OS may keep them cached. Never count the hint as freed Metal bytes.
        const size_t page = vm_page_size;
        auto advise = [&](const Byte* data, size_t bytes) {
            if (!data || !host_need) return;
            const uintptr_t p = reinterpret_cast<uintptr_t>(data);
            const uintptr_t start = (p + page - 1) / page * page;
            const uintptr_t end = (p + bytes) / page * page;
            if (end <= start) return;
            const size_t n = std::min<uint64_t>(host_need, end - start);
            if (::madvise(reinterpret_cast<void*>(start), n, MADV_DONTNEED) == 0) {
                host_need -= n;
                pages_advised = true;
            }
        };
        for (const auto& l : layers) {
            for (const auto* bank : {&l.up_experts, &l.down_experts})
                advise(bank->mapped, bank->stride * Experts);
        }
        advise(embedding, EmbeddingRow * Vocab);
        return pages_advised;
    }

    void memory_snapshot(MemorySnapshot& s) const override {
        if (!memory_enabled()) return;
        if (gpu::get_device(&s.device) != gpu::kSuccess) s.incomplete = true;
        if (auto* device = gpu::metal::device()) {
            // Match mem_get_info's working set, retaining actual usage even above the budget.
            const uint64_t budget = device->recommendedMaxWorkingSetSize();
            const uint64_t used = device->currentAllocatedSize();
            s.unified = device->hasUnifiedMemory();
            s.gpu_total = budget;
            s.gpu_free = used < budget ? budget - used : 0;
            s.gpu_allocated = used;
            // budget() sized the live buffers at load. No extra runtime GPU floor.
            s.gpu_reserve = 0;
        } else s.incomplete = true;
        s.elastic = false;
        // The GGUF and its no-copy Metal views share storage. Only count owned buffers here.
        s.gpu_tracked = mem.allocated;
        s.gpu_stage = stage_bytes;
        uint64_t mapped = 0, kv = 0;
        for (size_t i = 0; i < model.size(); ++i) mapped += model.shard(i).file_size();
        s.mapped_model = mapped;
        for (const auto& l : layers) {
            if (l.keys) kv += uint64_t(context_limit) * (512 + (l.idx_keys ? IndexDim : 0)) * sizeof(float);
        }
        if (drafter) {
            // All five TensorFold rings are bounded on Metal. The chat checkpoint is separate.
            const int span = context_limit + draft::Block;
            const uint64_t draft_slots = 4 * std::min(span, draft::window(true) + draft::Block) +
                                         std::min(span, draft::window(false) + draft::Block);
            kv += draft_slots * 2 * draft::KV * sizeof(float);
        }
        s.gpu_kv = kv;
    }

    void report() override {}
    void propose(int anchor, int pos, int count, int* ids, DraftTree* tree) override {
        require(draft_active && anchor >= 0 && anchor < Vocab && pos >= 0 && pos < context_limit &&
                ids && count > 0 && count <= depth,"invalid Metal DFlash2 request");
        drafter->propose(anchor,pos,embedding,head,count,ids,tree);
    }

    int advance(const int* ids, int n, int pos, int* emitted, DraftTree* tree) override {
        require(ids && emitted && n > 0 && n <= depth+1 && pos >= 0 &&
                pos <= context_limit-n,"invalid Nano verification block");
        static_assert(max_depth == 4); // five 5-bit ancestor masks in Args
        uint32_t paths = 0;
        bool alternate[max_depth+1]{};
        if (tree) {
            require(draft_active && tree->nodes == n-1,"invalid Nano tree size");
            paths = 1;
            int children[max_depth+1]{};
            for (int j = 1; j < n; ++j) {
                int parent = tree->parent[j];
                require(parent >= 0 && parent < j,"invalid Nano tree parent");
                alternate[j] = children[parent]++ != 0;
                tree->branches += alternate[j];
                uint32_t ancestors = (paths >> (5*parent)) & 31u;
                paths |= (ancestors | (1u<<j)) << (5*j);
            }
            if (!tree->branches) paths = 0;
        }
        // Auto interleaves prompt lookup, trees and ordinary steps. Use
        // decode reductions even on short lookup blocks so a timing choice
        // cannot change the greedy sequence.
        verifying = auto_verify || pos+n > Context || tree;
        forward(ids,pos,n,true,paths);
        run("nano_read",{{streams,read_head,norm_head,x}},n);
        project(head,x,output,n);
        verifying = false;
        finish();
        const auto* rows = static_cast<const float*>(gpu::host_view(output));
        int keep = 0, current = 0;
        block_start = pos;
        while (keep < n) {
            const float* row = rows+current*Vocab;
            int id = int(std::max_element(row,row+Vocab)-row);
            accepted[keep] = current;
            emitted[keep++] = id;
            int child = current+1;
            if (tree) {
                while (child < n && (tree->parent[child] != current || ids[child] != id)) ++child;
                if (child == n) break;
                tree->side_hits += alternate[child];
                if (id == eos) { tree->matched_eos = true; break; }
            } else if (id == eos || child == n || id != ids[child]) break;
            current = child;
        }
        // finish() made the shared buffers idle. Parent rows precede children,
        // so forward compaction never overwrites a later source. The last
        // emitted token is the next pending anchor, not a committed input.
        if (paths) {
            for (int dst = 1; dst < keep; ++dst) {
                int src = accepted[dst];
                if (src == dst) continue;
                auto compact = [&](float* buffer, int width, int start) {
                    auto p = static_cast<float*>(gpu::host_view(buffer)) + size_t(start)*width;
                    std::copy_n(p+src*width,width,p+dst*width);
                };
                for (const auto& l : layers) if (l.keys) {
                    compact(l.keys,256,pos);
                    compact(l.values,256,pos);
                    if (l.idx_keys) compact(l.idx_keys,IndexDim,pos);
                }
                compact(drafter->features,draft::Taps*D,0);
            }
        }
        select_row(current,current != n-1);
        if (draft_active) drafter->commit(pos,keep);
        return keep;
    }
};
} // namespace

nano_auto::Inputs NemoChonk::inspect(const std::string& path, int depth, bool dflash, bool chat_cache, int requested) {
    // Account for the stream before inspecting the working set, just as
    // open() does. Leave room for allocator rounding in Auto.
    Memory probe;
    auto hw = budget(GgufModel::open(path),depth,dflash,chat_cache,requested);
    if (!requested && hw.max_context > 4096) {
        // OS counters can move between model inspection and opening.
        hw.max_context = (hw.max_context - std::min(8192,hw.max_context/4))/1024*1024;
    }
    return hw;
}

std::unique_ptr<NemoChonk> NemoChonk::open(const std::string& path, int capacity, int depth,
        const std::string& draft, bool staged, bool cache, CpuOptions cpu, PrefillOptions prefill) {
    require(draft.empty() || depth > 0,"DFlash2 requires a positive depth");
    require(!cpu.threads && !cpu.profile && !staged && !cache && !prefill.iq2s_tc &&
            !prefill.mx_prefill && !prefill.async_load,"CUDA-specific options are not supported on Nano Metal");
    return std::make_unique<NanoMetal>(path,capacity,depth,draft,prefill);
}
} // namespace strata::poly
