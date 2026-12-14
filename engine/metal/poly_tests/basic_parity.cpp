#include "strata/poly/kernels.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/metal.hpp"
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace g = strata::gpu;
namespace p = strata::poly;
void ck(g::Error e) { if(e != g::kSuccess) throw std::runtime_error(g::error_string(e)); }
struct Dev {
    void* ptr;
    explicit Dev(size_t n) { ck(g::malloc_device_raw(&ptr, n)); }
    ~Dev() { g::free_device(ptr); }
    float* f() { return static_cast<float*>(ptr); }
    void put(const void* x,size_t n) { ck(g::memcpy_sync(ptr,x,n,g::kHostToDevice)); }
    std::vector<float> read(size_t n) { std::vector<float> v(n); ck(g::memcpy_sync(v.data(),ptr,n*4,g::kDeviceToHost)); return v; }
};
bool near(float a, double b) { return std::isfinite(a) && std::abs(a-b) <= 3e-5 * (1+std::abs(b)); }
static int vector_gemv(g::Stream stream, bool sg = false) {
    int fails = 0;
    // Vectorized poly_gemv_v4 shapes (Inkling router 2304->128, sink 2304->24, k_dyn/v_dyn 2304->32, odd no=13)
    struct GemvCase { int ni, no, group, rows; };
    const std::vector<GemvCase> cases = sg ? std::vector<GemvCase>{
        {128, 257, 257, 1}, {260, 256, 256, 2}, {512, 513, 513, 3}, {1024, 512, 512, 4},
        {256, 259, 259, 5}, {256, 256, 256, 6}, {256, 256, 256, 7}, {2048, 512, 512, 8},
        {256, 256, 128, 3}, {256, 256, 256, 9}, {257, 256, 256, 1}} :
        std::vector<GemvCase>{GemvCase{2304, 128, 128, 1}, GemvCase{2304, 24, 24, 1}, GemvCase{2304, 32, 32, 1},
                       GemvCase{2304, 13, 13, 1}, GemvCase{2304, 128, 32, 3}, GemvCase{2304, 24, 8, 3},
                       GemvCase{256, 7, 7, 2}, GemvCase{260, 9, 3, 2}, GemvCase{257, 9, 3, 2}};
    for (GemvCase c : cases) {
        const int ng = c.no / c.group;
        std::vector<float> x(size_t(c.rows) * ng * c.ni), w(size_t(c.no) * c.ni);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(double(i) * .37);
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::cos(double(i) * .21) * .03;
        Dev dx(x.size() * 4), dw(w.size() * 4), dy(size_t(c.rows) * c.no * 4);
        dx.put(x.data(), x.size() * 4);
        for (int bf = 0; bf < 2; ++bf) {
            std::vector<float> weights = w;
            if (bf) {
                std::vector<uint16_t> bits(w.size());
                for (size_t i = 0; i < w.size(); ++i) {
                    uint32_t v; std::memcpy(&v, &w[i], 4);
                    bits[i] = uint16_t(v >> 16);
                    v &= 0xffff0000u;
                    std::memcpy(&weights[i], &v, 4);
                }
                dw.put(bits.data(), bits.size() * 2);
                p::gemv_bf16(static_cast<uint16_t*>(dw.ptr), dx.f(), dy.f(), c.ni, c.no, c.group, c.rows, stream);
            } else {
                dw.put(w.data(), w.size() * 4);
                p::gemv_f32(dw.f(), dx.f(), dy.f(), c.ni, c.no, c.group, c.rows, stream);
            }
            ck(g::stream_synchronize(stream));
            auto y = dy.read(size_t(c.rows) * c.no);
            for (int r = 0; r < c.rows; ++r)
                for (int o = 0; o < c.no; ++o) {
                    double sum = 0;
                    for (int i = 0; i < c.ni; ++i)
                        sum += double(weights[size_t(o) * c.ni + i]) * x[(size_t(r) * ng + o / c.group) * c.ni + i];
                    fails += !near(y[size_t(r) * c.no + o], sum);
                }
        }
    }
    return fails;
}
static int wide_route(g::Stream stream) {
    constexpr int rows = 4;
    int bad = 0, compared = 0;
    float worst = 0;
    for (int experts : {63, 64, 129, 256, 257, 384, 512}) {
        const int used = experts == 129 ? 1 : experts == 512 ? 32 : 8;
        const int count = used * rows;
        std::vector<float> logits(experts * rows), bias(experts), scales(experts);
        for (int i = 0; i < experts; ++i) {
            logits[i] = std::sin(i * .719) * 4;
            logits[experts + i] = 2;
            logits[2 * experts + i] = -INFINITY;
            logits[3 * experts + i] = i == experts - 1 ? 3 : i == 34 ? 1 : -INFINITY;
            bias[i] = float(i % 11) * .001f;
            scales[i] = .7f + .01f * (i % 7);
        }
        Dev lg(logits.size()*4), b(experts*4), scale(experts*4), ids(count*4), weights(count*4);
        lg.put(logits.data(), logits.size()*4);
        b.put(bias.data(), experts*4);
        scale.put(scales.data(), experts*4);
        for (int gate = 0; gate <= 4; ++gate) {
            std::vector<int32_t> pick(count), ref_ids(count);
            std::vector<float> ref;
            for (bool wide : {false,true}) {
                g::metal::set_optimize(wide);
                p::route_rows(lg.f(), experts, used, rows, gate, .75f, gate ? b.f() : nullptr,
                              scale.f(), gate != 3, 1.5f, static_cast<int32_t*>(ids.ptr), weights.f(), stream);
                ck(g::stream_synchronize(stream));
                ck(g::memcpy_sync(pick.data(),ids.ptr,count*4,g::kDeviceToHost));
                auto w = weights.read(count);
                if (!wide) { ref = w; ref_ids = pick; continue; }
                for (int i = 0; i < count; ++i) {
                    const auto first = pick.begin() + i - i % used;
                    const float err = std::abs(w[i] - ref[i]);
                    worst = std::max(worst, err);
                    ++compared;
                    if (pick[i] != ref_ids[i] || pick[i] < 0 || pick[i] >= experts ||
                        std::find(first, pick.begin()+i, pick[i]) != pick.begin()+i ||
                        !std::isfinite(w[i]) || !(err <= 2e-6f)) {
                        if (bad++ < 4) std::printf("experts=%d gate=%d i=%d id=%d/%d weight=%g/%g\n",
                                                   experts,gate,i,pick[i],ref_ids[i],w[i],ref[i]);
                    }
                }
            }
        }
    }
    std::printf("Metal route: %d mismatches in %d picks, max weight error %.9g\n",bad,compared,worst);
    return bad;
}

static int vector_likeliest(g::Stream stream) {
    constexpr int rows = 4;
    int bad = 0;
    double worst = 0;
    for (int n : {1, 3, 37, 1025, 106299, 248320}) {
        std::vector<float> x(n*rows);
        for (int i=0; i<n*rows; ++i) x[i]=float(9*std::sin(.017*i));
        x[n-1]=12;                          // scalar tail
        x[n]=x[2*n-1]=12;                   // tie spanning the row
        std::fill(x.begin()+2*n,x.begin()+3*n,-20.f);
        x[2*n+n/2]=0;                       // excluded terms at the threshold
        std::fill(x.begin()+3*n,x.end(),1); // all equal
        Dev logits(x.size()*4), result(rows*sizeof(p::Likeliest));
        logits.put(x.data(),x.size()*4);
        for (int count : {1,rows}) {
            auto* dst=static_cast<p::Likeliest*>(result.ptr);
            if (count==1) p::likeliest(logits.f(),n,dst,stream);
            else p::likeliest_rows(logits.f(),n,count,dst,stream);
            ck(g::stream_synchronize(stream));
            p::Likeliest got[rows];
            ck(g::memcpy_sync(got,dst,count*sizeof(*dst),g::kDeviceToHost));
            for (int r=0;r<count;++r) {
                const auto* start=x.data()+r*n;
                const auto* best=std::max_element(start,start+n);
                double sum=0;
                for (int i=0;i<n;++i)
                    if (start[i]>*best-20.f) sum+=std::exp(double(start[i])-double(*best));
                const double err=std::abs(got[r].prob*sum-1.);
                worst=std::max(worst,err);
                bad+=got[r].token!=best-start || !std::isfinite(err) || err>1.e-5;
            }
        }
    }
    std::printf("Metal likeliest: %d mismatches, max relative probability error %.9g\n",bad,worst);
    return bad;
}

int main(int argc, char** argv) {
    int fails = 0;
    g::Stream stream; ck(g::stream_create(&stream));
    if (argc == 2 && !std::strcmp(argv[1], "--route-256")) {
        if (setenv("STRATA_METAL_ROUTE_256","1",1)) return 1;
        fails=wide_route(stream);
        ck(g::stream_destroy(stream));
        return fails ? 1 : 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--likeliest")) {
        if (setenv("STRATA_METAL_LIKELIEST_V4","1",1)) return 1;
        g::metal::set_optimize(true);
        fails=vector_likeliest(stream);
        ck(g::stream_destroy(stream));
        return fails ? 1 : 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--gemv-sg")) {
        if (setenv("STRATA_METAL_GEMV_SG","1",1) || setenv("STRATA_METAL_FAST_GEMV","0",1)) return 1;
        g::metal::set_optimize(true);
        fails = vector_gemv(stream, true);
        ck(g::stream_destroy(stream));
        std::printf("Metal SG GEMV CPU-reference mismatches: %d\n", fails);
        return fails ? 1 : 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--gemv")) {
        fails = vector_gemv(stream);
        ck(g::stream_destroy(stream));
        std::printf("Metal GEMV CPU-reference mismatches: %d\n", fails);
        return fails ? 1 : 0;
    }
    fails += vector_gemv(stream);
    for(int n : {17,256,769,4096}) {
        const int rows=3, outputs=12, group=4, stride=n+7;
        std::vector<float> x(rows*3*n), w(outputs*n), scale(n), bias(n);
        for(size_t i=0;i<x.size();++i) x[i]=std::sin(double(i)*.37f);
        for(size_t i=0;i<w.size();++i) w[i]=std::cos(double(i)*.21f)*.03f;
        for(int i=0;i<n;++i) { scale[i]=.7f+.01f*(i%7); bias[i]=.01f*(i%3); }
        Dev dx(x.size()*4), dw(w.size()*4), ds(n*4), db(n*4), dy(rows*stride*4);
        dx.put(x.data(),x.size()*4); dw.put(w.data(),w.size()*4); ds.put(scale.data(),n*4); db.put(bias.data(),n*4);
        for(int kind=0;kind<2;++kind) {
            if(kind) p::layer_norm(dx.f(),ds.f(),db.f(),dy.f(),n,rows,1e-5,stream);
            else p::rms_norm(dx.f(),ds.f(),dy.f(),n,rows,1e-5,stream,stride);
            ck(g::stream_synchronize(stream)); auto y=dy.read(rows*stride);
            for(int r=0;r<rows;++r) {
                double mean=0,ss=0;
                if(kind) { for(int i=0;i<n;++i) mean+=x[r*n+i]; mean/=n; }
                for(int i=0;i<n;++i) { double z=x[r*n+i]-mean; ss+=z*z; }
                for(int i=0;i<n;++i) fails+=!near(y[r*(kind?n:stride)+i],(x[r*n+i]-mean)/std::sqrt(ss/n+1e-5)*scale[i]+(kind?bias[i]:0));
            }
        }
        for(int bf=0;bf<2;++bf) {
            std::vector<uint16_t> bits(w.size()); std::vector<float> weights=w;
            if(bf) {
                for(size_t i=0;i<w.size();++i) { uint32_t v; std::memcpy(&v,&w[i],4); bits[i]=v>>16; v &= 0xffff0000; std::memcpy(&weights[i],&v,4); }
                dw.put(bits.data(),bits.size()*2);
                p::gemv_bf16(static_cast<uint16_t*>(dw.ptr),dx.f(),dy.f(),n,outputs,group,rows,stream);
            } else p::gemv_f32(dw.f(),dx.f(),dy.f(),n,outputs,group,rows,stream);
            ck(g::stream_synchronize(stream)); auto y=dy.read(rows*outputs);
            for(int r=0;r<rows;++r) for(int o=0;o<outputs;++o) {
                double sum=0; for(int i=0;i<n;++i) sum+=double(weights[o*n+i])*x[(r*3+o/group)*n+i];
                fails+=!near(y[r*outputs+o],sum);
            }
        }
        p::axpy(dx.f(),.25f,dy.f(),n,false,stream); p::axpy(dx.f(),.5f,dy.f(),n,true,stream);
        p::add_bias(db.f(),dy.f(),n,1,stream); p::softcap(dy.f(),n,2,stream);
        ck(g::stream_synchronize(stream)); auto y=dy.read(n);
        for(int i=0;i<n;++i) fails+=!near(y[i],2*std::tanh((.75*x[i]+bias[i])/2));
    }
    // Run with and without STRATA_METAL_MOE_SUM_V4=1 to cover both dispatches.
    for (int n : {17, 256, 2048}) for (int used : {1, 4, 8, 10}) {
        constexpr int rows = 3;
        std::vector<float> x(size_t(rows) * used * n), w(rows * used), initial(rows * n);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(i * .23 + used);
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::cos(i * .51) * .07f + .1f;
        for (size_t i = 0; i < initial.size(); ++i) initial[i] = std::cos(i * .13) * .5f;
        Dev dx(x.size() * 4), dw(w.size() * 4), acc(initial.size() * 4);
        dx.put(x.data(), x.size() * 4); dw.put(w.data(), w.size() * 4); acc.put(initial.data(), initial.size() * 4);
        p::moe_sum(dx.f(), dw.f(), acc.f(), n, used, rows, stream);
        ck(g::stream_synchronize(stream));
        const auto got = acc.read(initial.size());
        for (int r = 0; r < rows; ++r) for (int c = 0; c < n; ++c) {
            double ref = initial[r * n + c];
            for (int k = 0; k < used; ++k) ref += double(w[r * used + k]) * x[(r * used + k) * n + c];
            fails += !near(got[r * n + c], ref);
        }
    }
    ck(g::stream_destroy(stream));
    std::printf("poly basic CPU-reference mismatches: %d\n",fails);
    return fails ? 1 : 0;
}
