#include "strata/poly/kernels.hpp"
#include "launch.hpp"
#include "hw_topo.hpp"
#include "muse_ring.hpp"
#include "../../../src/poly/poly_tree.hpp"
#include <Metal/Metal.hpp>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cstdlib>
namespace strata::poly {
namespace {
struct Args {
    const void* p[11]{};
    int64_t pos=0;
    int dim=0,heads=0,kv=0,rows=0,window=0,ring=0,whole=0,stride=0,rot=0,sections=1,kind=0;
    float scale=0,eps=0;
    int8_t depth[8]{},anc[8][8]{}; // Inline topology for Muse, copied with the launch.
};
static_assert(sizeof(Args)==224);
const std::string& attention_source() {
    static const auto source=metal_detail::read_source(STRATA_POLY_ATTENTION_SOURCE);
    return source;
}
void run(const char* name,const Args& a,void* stream,gpu::metal::Grid groups,gpu::metal::Resources res={},uint32_t threads=32,size_t shared=0) {
    metal_detail::dispatch("poly_attention",attention_source(),name,a,stream,groups,threads,res,shared);
}

// Keep the trial independent of the caller's pending commands, graph capture and KV data.
metal_detail::MuseRingTrial measure_muse_ring() {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto* dev = gpu::metal::device();
    if (!dev || !dev->supportsFamily(MTL::GPUFamilyApple1)) return {};
    constexpr size_t shared = (4 * 4 * 130 * sizeof(float) + 31) / 16 * 16;
    std::string err;
    auto pipeline = [&](const char* name) {
        return gpu::metal::pipeline("poly_attention", attention_source().c_str(), name, err);
    };
    auto* tree = pipeline("poly_muse_tree_fast");
    auto* ring = pipeline("poly_muse_ring4");
    for (auto* p : {tree, ring}) {
        if (!p || p->threadExecutionWidth() != 32 || p->maxTotalThreadsPerThreadgroup() < 128 ||
            p->staticThreadgroupMemoryLength() + shared > dev->maxThreadgroupMemoryLength()) return {};
    }

    // Same launch as a full window (16 live splits and one empty tail). The last
    // branch reads a non-linear suffix across the end of the smallest valid ring.
    constexpr int slots = 2048 + 7, splits = 17;
    constexpr size_t q = 8 * 32 * 128 * sizeof(float), kv = slots * 256 * sizeof(__fp16);
    constexpr size_t runs = 8 * 32 * splits * 130 * sizeof(float);
    auto queue = NS::TransferPtr(dev->newCommandQueue());
    auto buf = NS::TransferPtr(dev->newBuffer(q + 2 * kv + 2 * runs, MTL::ResourceStorageModeShared));
    if (!queue || !buf || !buf->contents() || !buf->gpuAddress()) return {};
    auto* data = static_cast<unsigned char*>(buf->contents());
    uint32_t seed = 1;
    auto sample = [&] { seed = seed * 1664525u + 1013904223u; return int(seed >> 16) / 32768.f - 1.f; };
    for (size_t i = 0; i < q / sizeof(float); ++i) reinterpret_cast<float*>(data)[i] = sample();
    for (size_t i = 0; i < 2 * kv / sizeof(__fp16); ++i) reinterpret_cast<__fp16*>(data + q)[i] = sample();
    auto* result = data + q + 2 * kv;
    std::memset(result, 0, 2 * runs); // Empty splits write only the max and sum.
    Args a;
    const auto base = buf->gpuAddress();
    a.p[0] = reinterpret_cast<void*>(base);
    a.p[1] = reinterpret_cast<void*>(base + q);
    a.p[2] = reinterpret_cast<void*>(base + q + kv);
    a.pos = slots - 3; a.window = 2048; a.ring = slots; a.rot = int(a.pos - a.window + 1);
    a.dim = 128; a.heads = 32; a.kv = 2; a.rows = 8; a.stride = splits; a.kind = 2;
    a.scale = 1.f / std::sqrt(128.f);
    PolyTreeSpec fork{};
    const int8_t parents[] = {-1, 0, 1, 2, 1, 4, 5, 6};
    rebuild_poly_tree_dfs(8, parents, nullptr, nullptr, fork, nullptr);
    std::memcpy(a.depth, fork.depth, sizeof(a.depth));
    std::memcpy(a.anc, fork.anc, sizeof(a.anc));

    auto time = [&](MTL::ComputePipelineState* p) {
        auto* cb = queue->commandBuffer();
        if (!cb) return 0.;
        auto* enc = cb->computeCommandEncoder();
        if (!enc) return 0.;
        a.p[9] = reinterpret_cast<void*>(base + q + 2 * kv + (p == ring ? runs : 0));
        enc->setComputePipelineState(p);
        enc->useResource(buf.get(), MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
        enc->setBytes(&a, sizeof(a), 0);
        enc->setThreadgroupMemoryLength(shared, 0);
        for (int i = 0; i < 3; ++i)
            enc->dispatchThreadgroups({8, 8, splits}, {128, 1, 1});
        enc->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        return cb->status() == MTL::CommandBufferStatusCompleted ? cb->GPUEndTime() - cb->GPUStartTime() : 0.;
    };
    metal_detail::MuseRingTrial trial;
    if (!(time(tree) > 0) || !(time(ring) > 0) || std::memcmp(result, result + runs, runs)) return {};
    if (!(reinterpret_cast<float*>(result)[1] > 0)) return {}; // First live split has a positive sum.
    trial.matched = true;
    for (int i = 0; i < 4; ++i) {
        // Alternate the order to balance GPU clock ramp-up.
        for (int j = 0; j < 2; ++j) {
            const bool candidate = (i + j) % 2;
            const double seconds = time(candidate ? ring : tree);
            if (!(seconds > 0)) return {};
            (candidate ? trial.ring : trial.tree)[i] = seconds;
        }
    }
    return trial;
}
void store(const float* x,void* cache,void* scales,int n,int64_t pos,const long long* at,int rows,int ring,int kind,void* s) {
    if(n<=0 || rows<=0) return;
    if(kind && n%32) throw std::invalid_argument("Q8 KV rows must be a multiple of 32");
    Args a; a.p[0]=x;a.p[1]=cache;a.p[2]=scales;a.p[3]=at;a.dim=n;a.pos=pos;a.rows=rows;a.ring=ring;a.kind=kind;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t out_b=kind?(uint64_t(n/32)*34ULL*rows):(2ULL*uint64_t(n)*rows);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::KvCopy,4ULL*uint64_t(n)*rows+out_b,0});
    }
    const gpu::metal::Access modes[4]={gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::W,gpu::metal::Access::R};
    const size_t sizes[4]={4ULL*size_t(n)*size_t(rows),0,0,at?16ULL*size_t(rows):0};
    run("poly_store",a,s,{uint32_t((uint64_t(n)*rows+31)/32),1,1},{a.p,4,true,nullptr,modes,sizes});
}
}
const metal_detail::MuseRingTrial& metal_detail::muse_ring_trial() {
    // The Metal runtime has one device for the process. Cache failures too.
    static const MuseRingTrial trial = [] {
        try { return measure_muse_ring(); }
        catch (const std::exception&) { return MuseRingTrial{}; }
    }();
    return trial;
}

static bool use_muse_ring() {
    static const bool enabled = metal_detail::muse_ring_trial().use_ring();
    return enabled;
}

void muse_select_q4(const int32_t* ids, const float* values, const float* gate, const void* prev, const void* next,
                    int anchor, int steps, int vocab, Likeliest* picks, void* stream) {
    Args a;
    a.p[0] = ids; a.p[1] = values; a.p[2] = gate; a.p[3] = prev; a.p[4] = next; a.p[5] = picks;
    a.rows = steps; a.dim = vocab; a.pos = anchor;
    using A = gpu::metal::Access;
    const A modes[] = {A::R, A::R, A::R, A::R, A::R, A::W};
    const size_t n = steps, codes = size_t(vocab) * 8 * 18;
    const size_t sizes[] = {64*n, 64*n, 1024*n, codes, codes, n*sizeof(Likeliest)};
    run("poly_muse_select_q4", a, stream, {1, 1, 1}, {a.p, 6, true, nullptr, modes, sizes}, 512);
}

void muse_head_norm(const float* x, const float* w, float* y, int dim, int heads, int rot, float theta,
                    int64_t pos, int rows, float eps, void* stream) {
    Args a;
    a.p[0] = x; a.p[1] = w; a.p[2] = y;
    a.dim = dim; a.heads = heads; a.rot = rot; a.scale = theta; a.pos = pos; a.eps = eps;
    const size_t bytes = sizeof(float) * size_t(dim) * heads * rows;
    const gpu::metal::Access modes[] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[] = {bytes, sizeof(float) * size_t(dim), bytes};
    run("poly_muse_head_norm", a, stream, {uint32_t(rows * heads), 1, 1}, {a.p, 3, true, nullptr, modes, sizes});
}
void head_norm_rope(const float* x,int stride,const float* w,float* y,int dim,int heads,int rot,float theta,
                    int64_t pos,int rows,float eps,void* s,const float* freq,const int32_t* axes,int sections,const long long* at) {
    if(dim<=0 || dim>1024 || rot<0 || rot>dim || rot%2 || sections<=0) throw std::invalid_argument("Metal head norm/rope shape");
    Args a; a.p[0]=x;a.p[1]=w;a.p[2]=y;a.p[3]=freq;a.p[4]=axes;a.p[5]=at;
    a.dim=dim;a.stride=stride;a.heads=heads;a.rot=rot;a.scale=theta;a.pos=pos;a.rows=rows;a.eps=eps;a.sections=sections;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t elems=uint64_t(dim)*heads*rows;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,8ULL*elems,4ULL*elems});
    }
    const size_t row_floats=stride?size_t(stride):size_t(heads)*size_t(dim);
    const size_t x_b=rows>1?4ULL*((size_t(rows-1)*row_floats)+size_t(heads)*size_t(dim)):4ULL*size_t(heads)*size_t(dim);
    const size_t y_b=4ULL*size_t(rows)*size_t(heads)*size_t(dim);
    const gpu::metal::Access modes[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                       gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R};
    const size_t sizes[6]={x_b,4ULL*size_t(dim),y_b,0,0,at?16ULL*size_t(rows):0};
    run("poly_rope",a,s,{uint32_t(rows*heads),1,1},{a.p,6,true,nullptr,modes,sizes});
}
void head_norm_rope_rows(const float* x,int stride,const float* w,float* y,int dim,int heads,int rot,float theta,
                         int rows,float eps,void* s,int sections,const long long* turns) {
    if(dim<=0 || dim>1024 || rot<0 || rot>dim || rot%2 || sections<=0) throw std::invalid_argument("Metal head norm/rope rows shape");
    if(rows<=0) return;
    Args a; a.p[0]=x;a.p[1]=w;a.p[2]=y;a.p[5]=turns;
    a.dim=dim;a.stride=stride;a.heads=heads;a.rot=rot;a.scale=theta;a.pos=0;a.rows=rows;a.eps=eps;a.sections=sections;a.kind=1;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t elems=uint64_t(dim)*heads*rows;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,8ULL*elems,4ULL*elems});
    }
    const size_t row_floats=stride?size_t(stride):size_t(heads)*size_t(dim);
    const size_t x_b=rows>1?4ULL*((size_t(rows-1)*row_floats)+size_t(heads)*size_t(dim)):4ULL*size_t(heads)*size_t(dim);
    const size_t y_b=4ULL*size_t(rows)*size_t(heads)*size_t(dim);
    const gpu::metal::Access modes[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                       gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R};
    const size_t sizes[6]={x_b,4ULL*size_t(dim),y_b,0,0,turns?16ULL*size_t(rows):0};
    run("poly_rope",a,s,{uint32_t(rows*heads),1,1},{a.p,6,true,nullptr,modes,sizes});
}
void store_f16(const float* x,uint16_t* cache,int n,int64_t pos,int rows,void* s) { store(x,cache,nullptr,n,pos,nullptr,rows,0,0,s); }
void store_f16_at(const float* x,uint16_t* cache,int n,const long long* at,int rows,int ring,void* s) { store(x,cache,nullptr,n,0,at,rows,ring,0,s); }
// The Metal kernels read a q8 cache's rows back to back (Kvq8::rs 0 or n); Qwen35 interleaves its layers on CUDA only.
void store_q8(const float* x,int8_t* codes,uint16_t* scales,int n,int64_t pos,int rows,void* s,size_t rs) {
    if(rs && rs!=size_t(n)) throw std::invalid_argument("Metal q8 cache rows are n codes apart");
    store(x,codes,scales,n,pos,nullptr,rows,0,1,s);
}
void store_q8_at(const float* x,int8_t* codes,uint16_t* scales,int n,const long long* at,int rows,int ring,void* s,size_t rs) {
    if(rs && rs!=size_t(n)) throw std::invalid_argument("Metal q8 cache rows are n codes apart");
    store(x,codes,scales,n,0,at,rows,ring,1,s);
}
void store_q4(const float* x,block_q4_0* out,int n,int64_t pos,int rows,void* s) {
    if(n<=0 || rows<=0) return;
    if(n%32) throw std::invalid_argument("Q4 KV rows must be a multiple of 32");
    Args a; a.p[0]=x;a.p[1]=out;a.dim=n;a.pos=pos;a.rows=rows;
    const size_t nb=size_t(n)/32;
    if(__builtin_expect(gpu::metal::prof_level()>0,0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::KvCopy,4ULL*uint64_t(n)*rows+18ULL*uint64_t(nb)*rows,0});
    const gpu::metal::Access modes[2]={gpu::metal::Access::R,gpu::metal::Access::W};
    const size_t sizes[2]={4ULL*size_t(n)*size_t(rows),0ULL};
    run("poly_store_q4",a,s,{uint32_t((nb*size_t(rows)+255)/256),1,1},{a.p,2,true,nullptr,modes,sizes},256);
}
void store_q4_at(const float* x,block_q4_0* out,int n,const long long* at,int rows,int ring,void* s) {
    if(n<=0 || rows<=0) return;
    if(n%32) throw std::invalid_argument("Q4 KV rows must be a multiple of 32");
    Args a; a.p[0]=x;a.p[1]=out;a.p[3]=at;a.dim=n;a.rows=rows;a.ring=ring;
    const size_t nb=size_t(n)/32;
    if(__builtin_expect(gpu::metal::prof_level()>0,0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::KvCopy,4ULL*uint64_t(n)*rows+18ULL*uint64_t(nb)*rows,0});
    const gpu::metal::Access modes[4]={gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::R,gpu::metal::Access::R};
    const size_t sizes[4]={4ULL*size_t(n)*size_t(rows),0ULL,0ULL,at?8ULL:0ULL};
    run("poly_store_q4",a,s,{uint32_t((nb*size_t(rows)+255)/256),1,1},{a.p,4,true,nullptr,modes,sizes},256);
}
void dequant_q4_to_q8(const block_q4_0* in,int8_t* codes,uint16_t* scales,int n,int rows,void* s,const long long* at) {
    if(n<=0 || rows<=0) return;
    if(n%32) throw std::invalid_argument("Q4 KV rows must be a multiple of 32");
    Args a; a.p[0]=in;a.p[1]=codes;a.p[2]=scales;a.p[3]=at;a.dim=n;a.rows=rows;
    const size_t nb=size_t(n)/32;
    if(__builtin_expect(gpu::metal::prof_level()>0,0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::KvCopy,18ULL*uint64_t(nb)*rows+uint64_t(n)*rows+2ULL*uint64_t(nb)*rows,0});
    const gpu::metal::Access modes[4]={gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::W,gpu::metal::Access::R};
    const size_t sizes[4]={0ULL,0ULL,0ULL,at?8ULL:0ULL};
    run("poly_dequant_q4_to_q8",a,s,{uint32_t((nb*size_t(rows)+255)/256),1,1},{a.p,4,true,nullptr,modes,sizes},256);
}
void merge_attn_piece(float* acc_out,float* acc_ml,const float* piece_out,const float* piece_ml,int rows,int heads,int dim,void* s) {
    if(rows<=0 || heads<=0 || dim<=0) return;
    Args a; a.p[0]=acc_out;a.p[1]=acc_ml;a.p[2]=piece_out;a.p[3]=piece_ml;a.dim=dim;a.heads=heads;a.rows=rows;
    const size_t row_cnt=size_t(rows)*size_t(heads);
    const gpu::metal::Access modes[4]={gpu::metal::Access::RW,gpu::metal::Access::RW,gpu::metal::Access::R,gpu::metal::Access::R};
    const size_t sizes[4]={4ULL*row_cnt*size_t(dim),8ULL*row_cnt,4ULL*row_cnt*size_t(dim),8ULL*row_cnt};
    const uint32_t th=uint32_t(std::clamp((dim+31)/32*32,32,256));
    run("poly_merge_attn_piece",a,s,{uint32_t(row_cnt),1,1},{a.p,4,true,nullptr,modes,sizes},th);
}
static void attend_impl(const float* q,const uint16_t* k,const uint16_t* v,int64_t pos,int rows,float*,int,float* out,
            int dim,int heads,int kv,float scale,void* s,int window,int ring,bool whole,const long long* at,int room,size_t,
            Kvq8 kq,Kvq8 vq,const float* sinks,size_t,float* ml_out,const PolyTreeSpec* tree,bool stable=false,bool muse_fast=false) {
    if(dim<=0 || dim>1024 || dim%4 || kv<=0 || heads%kv) throw std::invalid_argument("Metal attention shape");
    if((kq.rs && kq.rs!=size_t(kv)*dim) || (vq.rs && vq.rs!=size_t(kv)*dim))
        throw std::invalid_argument("Metal q8 cache rows are kv_heads * dim codes apart");
    if(sinks) throw std::invalid_argument("Metal attention has no attention sinks (Flint)");
    if(rows<=0) return;
    Args a;a.p[0]=q;a.p[1]=k;a.p[2]=v;a.p[3]=out;a.p[4]=at;
    a.p[5]=kq.codes;a.p[6]=kq.scales;a.p[7]=vq.codes;a.p[8]=vq.scales;a.p[10]=ml_out;
    a.dim=dim;a.heads=heads;a.kv=kv;a.pos=pos;a.rows=rows;a.scale=scale;a.window=window;a.ring=ring;a.whole=whole;
    // The keys a token of the call reads: up to its own, within the window.  A recorded launch reads its position on
    // the card and serves the contexts up to `room` rows: it is sized for the middle of them.  Without splits, a SIMD
    // group to each 128 of them or more, up to 16 (512 threads) and 16 KiB of threadgroup memory for the merge (16
    // for a head of 256, 8 for 512, 4 for 1024).  A prompt batch's rows give the card threadgroups enough: one SIMD
    // group each.
    if (tree) {
        std::memcpy(a.depth, tree->depth, sizeof(a.depth));
        std::memcpy(a.anc, tree->anc, sizeof(a.anc));
    }
    int64_t keys=at?std::max<int64_t>(room/2,rows):pos+rows;
    if(window>0) keys=std::min<int64_t>(keys,int64_t(window)+rows);
    // A token's keys among up to 32 threadgroups of 4 SIMD groups, about 16 keys a group, when there are 64 or
    // more: a SIMD group walks keys slowly (poly_attention), and a head and token was one threadgroup on a GPU of
    // 80 cores.  The runs meet in a scratch of its own (never freed: recorded launches keep its address).
    static void* scratch=nullptr;
    static bool tried=false;
    constexpr size_t kSplitFloats=size_t(4)<<20;
    int splits=1;
    if(rows<32 && (keys>=64 || stable)) {
        if(!tried) { tried=true; if(gpu::malloc_device_raw(&scratch,kSplitFloats*4)!=gpu::kSuccess) scratch=nullptr; }
        if(scratch) {
            splits=int(std::min<int64_t>((keys+127)/128,32));
            if (stable) {
                a.kind=2;
                splits=std::max(splits,2);
            }
            splits=int(std::min<size_t>(size_t(splits),kSplitFloats/(size_t(rows)*heads*(dim+2))));
        }
    }
    const int per=heads/kv;
    const bool use_256_q8_g4 = (dim==256 && kq.codes!=nullptr && vq.codes!=nullptr && per>=4 && gpu::metal::optimize());
    const int g_max=(dim<=128 || use_256_q8_g4)?4:1;
    // Direct indexing needs fully occupied four-group splits.
    // An eight-position tree uses physical slots pos..pos+7.
    static const bool direct_slots=[] {
        const char* v=std::getenv("STRATA_MUSE_DIRECT_SLOTS");
        return v && std::strcmp(v,"1")==0;
    }();
    const bool contiguous=muse_fast && direct_slots && stable && splits>1 && pos>=64 &&
                          pos<=65536 && (!ring || pos+8<=ring) && (!window || window>=64);
    static const bool vector_heads=[] {
        const char* v=std::getenv("STRATA_MUSE_ATTN_VEC4");
        return v && std::strcmp(v,"1")==0;
    }();
    const bool ring4 = metal_detail::muse_ring_shape(muse_fast, direct_slots, vector_heads, stable,
                                                     splits, window, ring, pos) &&
                       metal_detail::metal_autotune_enabled() && use_muse_ring();
    if (ring4) a.rot=int((pos-window+1)%ring); // root's first key in the ring
    const char* kname=ring4 ? "poly_muse_ring4" : contiguous ? (vector_heads ? "poly_muse_vec4" : "poly_muse_contiguous") : muse_fast ? "poly_muse_tree_fast" : tree ? "poly_muse_tree_attention" : use_256_q8_g4 ? "poly_attention_256_q8_g4" :
                      ((dim<=128)?"poly_attention_128":((dim<=256)?"poly_attention_256":"poly_attention"));
    const int nh_tile=std::min(per,g_max),n_gqa=(per+g_max-1)/g_max;
    int groups=1;
    if(splits>1) groups=4;
    else while(rows<32 && groups<16 && keys>=int64_t(groups)*256 && size_t(groups)*size_t(nh_tile)*2*(dim+2)*4<=16640) groups*=2;
    const size_t shared=(size_t(groups)*size_t(nh_tile)*(dim+2)*4+31)/16*16;
    if(splits>1) { a.stride=splits;a.p[9]=scratch; }
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t kv_bytes=kq.codes?(uint64_t(keys)*kv*(dim+dim/16)*2ULL):(4ULL*uint64_t(keys)*kv*dim);
        const uint64_t b=8ULL*uint64_t(rows)*heads*dim+kv_bytes;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,b,4ULL*uint64_t(rows)*heads*uint64_t(keys)*dim});
    }
    const size_t q_b=4ULL*size_t(rows)*size_t(heads)*size_t(dim);
    const size_t at_b=at?16ULL*size_t(rows):0ULL;
    const size_t scr_b=splits>1?4ULL*size_t(splits)*size_t(rows)*size_t(heads)*size_t(dim+2):0ULL;
    const size_t ml_b=ml_out?8ULL*size_t(rows)*size_t(heads):0ULL;
    if(splits>1) {
        const void* refs1[10]={q,k,v,nullptr,at,kq.codes,kq.scales,vq.codes,vq.scales,scratch};
        const gpu::metal::Access m1[10]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                          gpu::metal::Access::R,gpu::metal::Access::W};
        const size_t s1[10]={q_b,0,0,0,at_b,0,0,0,0,scr_b};
        run(kname,a,s,{uint32_t(kv*n_gqa),uint32_t(rows),uint32_t(splits)},
            {refs1,10,true,nullptr,m1,s1},uint32_t(32*groups),shared);
        const void* refs2[11]={nullptr,nullptr,nullptr,out,nullptr,nullptr,nullptr,nullptr,nullptr,scratch,ml_out};
        const gpu::metal::Access m2[11]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
        const size_t s2[11]={0,0,0,q_b,0,0,0,0,0,scr_b,ml_b};
        run("poly_attention_join",a,s,{uint32_t(heads),uint32_t(rows),1},{refs2,11,true,nullptr,m2,s2});
    } else {
        const gpu::metal::Access m1[11]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
        const size_t s1[11]={q_b,0,0,q_b,at_b,0,0,0,0,0,ml_b};
        run(kname,a,s,{uint32_t(kv*n_gqa),uint32_t(rows),uint32_t(splits)},
            {a.p,11,true,nullptr,m1,s1},uint32_t(32*groups),shared);
    }
}
void attend(const float* q,const uint16_t* k,const uint16_t* v,int64_t pos,int rows,float*,int,float* out,
            int dim,int heads,int kv,float scale,void* s,int window,int ring,bool whole,const long long* at,int room,size_t,
            Kvq8 kq,Kvq8 vq,const float* sinks,size_t,float* ml_out) {
    attend_impl(q,k,v,pos,rows,nullptr,0,out,dim,heads,kv,scale,s,window,ring,whole,at,room,0,kq,vq,sinks,0,ml_out,nullptr);
}

void muse_qkv8(const float* q, const float* qw, float* out, const float* k, const float* kw, const float* v,
               uint16_t* keys, uint16_t* vals, int rot, float theta, int64_t pos, float eps,
               const int8_t* depth, void* stream) {
    Args a;
    a.p[0]=q; a.p[1]=qw; a.p[2]=out; a.p[3]=k; a.p[4]=kw; a.p[5]=v;
    a.p[6]=keys+pos*256; a.p[7]=vals+pos*256;
    a.dim=128; a.rot=rot; a.scale=theta; a.pos=pos; a.eps=eps;
    for (int i=0;i<8;i++) a.depth[i]=depth ? depth[i] : int8_t(i);
    using A=gpu::metal::Access;
    const A modes[]{A::R,A::R,A::W,A::R,A::R,A::R,A::W,A::W};
    constexpr size_t qbytes=8*4096*sizeof(float), kvbytes=8*256*sizeof(float);
    const size_t sizes[]{qbytes,512,qbytes,kvbytes,512,kvbytes,kvbytes/2,kvbytes/2};
    run("muse_qkv8",a,stream,{8*34,1,1},{a.p,8,true,nullptr,modes,sizes});
}

void muse_post8(const float* x, const float* w, float* r, const float* next, float* y, float eps, void* stream) {
    Args a;
    a.p[0]=x; a.p[1]=w; a.p[2]=r; a.p[3]=next; a.p[4]=y;
    a.scale=1e-8f; a.eps=eps;
    using A=gpu::metal::Access;
    constexpr size_t width=6656*sizeof(float);
    const A access[]{A::R,A::R,A::RW,A::R,A::W};
    const size_t sizes[]{8*width,width,8*width,next?width:0,next?8*width:0};
    run("muse_post",a,stream,{8,1,1},{a.p,5,true,nullptr,access,sizes},1024);
}

void muse_tree_attend(const float* q,const uint16_t* k,const uint16_t* v,int64_t pos,float* out,
                      int window,int ring,const PolyTreeSpec& tree,bool stable,bool fast,void* s) {
    attend_impl(q,k,v,pos,8,nullptr,0,out,128,32,2,1.f/std::sqrt(128.f),s,window,ring,false,nullptr,
                0,0,{}, {},nullptr,0,nullptr,&tree,stable,fast);
}

void muse_tree_norm(const float* x,const float* w,float* y,int heads,int rot,float theta,int64_t pos,
                    float eps,const PolyTreeSpec& tree,void* s) {
    Args a;
    a.p[0]=x; a.p[1]=w; a.p[2]=y;
    a.dim=128; a.heads=heads; a.rot=rot; a.scale=theta; a.pos=pos; a.eps=eps; a.kind=1;
    std::memcpy(a.depth,tree.depth,sizeof(a.depth));
    const size_t bytes=8*128*sizeof(float)*heads;
    using A=gpu::metal::Access;
    const A modes[]={A::R,A::R,A::W};
    const size_t sizes[]={bytes,512,bytes};
    run("poly_muse_head_norm",a,s,{uint32_t(8*heads),1,1},{a.p,3,true,nullptr,modes,sizes});
}

void muse_tree_commit(uint16_t* keys,uint16_t* vals,int64_t pos,int ring,float* features,int width,
                      int n,const PolyCommitPath& path,void* s) {
    Args a;
    a.p[0]=keys; a.p[1]=vals; a.p[2]=width?features:nullptr;
    a.pos=pos; a.ring=ring; a.rows=n; a.dim=width;
    std::memcpy(a.depth,path.idx,sizeof(a.depth));
    using A=gpu::metal::Access;
    const A modes[]={A::RW,A::RW,A::RW};
    const size_t sizes[]={0,0,8*sizeof(float)*size_t(width)};
    run("poly_muse_tree_commit",a,s,{uint32_t(std::max(width,256)/128),1,1},
        {a.p,width?3u:2u,true,nullptr,modes,sizes},128);
}

void muse_tree_select(const int* ids,const float* logits,const float* gate,const void* prev,const void* next,
                      float* edges,const float* weights,const int* hist,int n,int vocab,void* out,void* s) {
    using A=gpu::metal::Access;
    Args a;
    a.p[0]=ids; a.p[1]=logits; a.p[2]=gate; a.p[3]=prev; a.p[4]=next; a.p[5]=hist; a.p[6]=edges;
    a.rows=n;
    const size_t codes=size_t(vocab)*144;
    const A modes[]={A::R,A::R,A::R,A::R,A::R,A::R,A::W};
    const size_t sizes[]={448,448,7168,codes,codes,size_t(n)*4,97*64};
    run("poly_muse_tree_edges",a,s,{97,1,1},{a.p,7,true,nullptr,modes,sizes},512);
    Args b;
    b.p[0]=ids; b.p[1]=logits; b.p[2]=edges; b.p[3]=weights; b.p[4]=hist; b.p[5]=out;
    static const bool repeat=[] {
        const char* v=std::getenv("STRATA_MUSE_TREE_REPEAT");
        return v && std::strcmp(v,"1")==0;
    }();
    b.kind=repeat ? 1 : 0;
    b.rows=n;
    const A access[]={A::R,A::R,A::R,A::R,A::R,A::W};
    const size_t lengths[]={448,448,97*64,1634*4,size_t(n)*4,40};
    run("poly_muse_tree_mlp",b,s,{1,1,1},{b.p,6,true,nullptr,access,lengths},512);
}

size_t attend_split_floats(int,int,int,int) { return 0; } // online softmax has no score workspace
void attend_batch(void*,const float* q,const uint16_t* k,const uint16_t* v,int64_t pos,int rows,float* score,
                  size_t score_n,float*,float* out,int dim,int heads,int kv,float scale,void* s,int window,int ring,
                  bool whole,Kvq8 kq,Kvq8 vq,uint16_t*,uint16_t*,size_t,const float* sinks,float* ml_out,
                  const AttnBias* bias) {
    if(bias) throw std::invalid_argument("Metal attention has no bias by distance (Inkling 2)");
    static const std::string source=metal_detail::read_source(STRATA_POLY_FLASH_SOURCE);
    static const bool ready=[] {
        std::string error;
        return gpu::metal::pipeline("poly_flash",source.c_str(),"poly_flash_g_64_1_0",error)!=nullptr;
    }();
    const bool flash=(dim==64 || dim==128 || dim==256) && !sinks && kv>0 && heads%kv==0 && gpu::metal::optimize() &&
                     ready && (!kq.codes || ((!kq.rs || kq.rs==size_t(kv)*dim) && (!vq.rs || vq.rs==size_t(kv)*dim)));
    if(!flash || rows<=0) {
        attend(q,k,v,pos,rows,score,rows,out,dim,heads,kv,scale,s,window,ring,whole,nullptr,0,score_n,kq,vq,sinks,0,ml_out);
        return;
    }
    static const bool flash256_mma=[] {
        const char* e=std::getenv("STRATA_METAL_FLASH256_MMA");
        return !(e && std::string(e)=="0");
    }();
    const int per=heads/kv;
    const bool use_256_mma=(dim==256 && per>=1 && per<=8 && flash256_mma);
    const bool is_q8=kq.codes!=nullptr;
    Args a;a.p[0]=q;a.p[1]=k;a.p[2]=v;a.p[3]=out;
    a.p[5]=kq.codes;a.p[6]=kq.scales;a.p[7]=vq.codes;a.p[8]=vq.scales;a.p[10]=ml_out;
    a.dim=dim;a.heads=heads;a.kv=kv;a.pos=pos;a.rows=rows;a.scale=scale;a.window=window;a.ring=ring;a.whole=whole;
    const int64_t first=window>0?std::max<int64_t>(0,pos-window+1):0;
    const int64_t keys=pos+rows-first;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t kv_bytes=is_q8?(2ULL*uint64_t(keys)*kv*(dim+dim/16)):(4ULL*uint64_t(keys)*kv*dim);
        const uint64_t b=8ULL*uint64_t(rows)*heads*dim+kv_bytes;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,b,4ULL*uint64_t(rows)*heads*uint64_t(keys)*dim});
    }
    const size_t q_b=4ULL*size_t(rows)*size_t(heads)*size_t(dim);
    const size_t ml_b=ml_out?8ULL*size_t(rows)*size_t(heads):0ULL;
    const gpu::metal::Access mf[11]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                     gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                     gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
    const size_t sf[11]={q_b,0,0,q_b,0,0,0,0,0,0,ml_b};
    if(use_256_mma) {
        const int qt=8/per;
        const char* name=is_q8?"poly_flash_256_mma_1":"poly_flash_256_mma_0";
        metal_detail::dispatch("poly_flash",source,name,a,s,{uint32_t(kv),uint32_t((rows+qt-1)/qt),1},
                               128u,{a.p,11,true,nullptr,mf,sf});
        return;
    }
    const int g_tile=(dim==256)?1:std::min(per,4),n_gqa=(per+g_tile-1)/g_tile;
    const std::string name="poly_flash_g_"+std::to_string(dim)+"_"+std::to_string(g_tile)+"_"+(is_q8?"1":"0");
    metal_detail::dispatch("poly_flash",source,name.c_str(),a,s,{uint32_t(kv*n_gqa),uint32_t((rows+15)/16),1},
                           uint32_t(g_tile*32),{a.p,11,true,nullptr,mf,sf});
}
}
