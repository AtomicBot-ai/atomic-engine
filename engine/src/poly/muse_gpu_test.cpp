// Device-only, synthetic Muse FFN comparison. Optional argument: GGML type id, flash, iq2-decode or iq2-gsq.
#include "muse_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace strata::poly {
bool muse_flash128(const float* q, const uint16_t* k, const uint16_t* v, float* out, int64_t pos, int rows,
                   float scale, void* stream);
}

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct Device {
    void* p = nullptr;
    explicit Device(size_t bytes) { check(cudaMalloc(&p, bytes)); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
// Exercise both halves of each 16-head group, including a partial query
// tile and a partial key tile at the far end of a long global layer.
int compare_flash() {
    using namespace strata::poly;
    constexpr int rows = 33, end = 130945, dim = 128;
    constexpr size_t cells = size_t(end) * 2 * dim, width = rows * 32 * dim, scratch = 16 << 20;
    Device keys(cells * 2), values(cells * 2), queries(width * 4), output(width * 4);
    Device score(scratch * 4), work(scratch * 4);
    std::mt19937 gen(27);
    std::vector<uint16_t> kv(cells);
    for (void* dst : {keys.p, values.p}) {
        for (auto& x : kv) x = uint16_t((gen() & 0x8000) | (0x3000 + gen() % 4096));
        check(cudaMemcpy(dst, kv.data(), cells * 2, cudaMemcpyHostToDevice));
    }
    std::vector<float> ref(width), actual(width);
    for (auto& x : ref) x = float(int(gen() % 4096) - 2048) / 1024.f;
    check(cudaMemcpy(queries.p, ref.data(), width * 4, cudaMemcpyHostToDevice));
    const auto *k = static_cast<uint16_t*>(keys.p), *v = static_cast<uint16_t*>(values.p);
    auto *q = static_cast<float*>(queries.p), *y = static_cast<float*>(output.p);
    const float scale = 1.f / std::sqrt(float(dim));
    void* blas = blas_create(nullptr);
    attend_batch(blas, q, k, v, end - rows, rows, static_cast<float*>(score.p), scratch,
                 static_cast<float*>(work.p), y, dim, 32, 2, scale, nullptr);
    check(cudaMemcpy(ref.data(), y, width * 4, cudaMemcpyDeviceToHost));
    blas_destroy(blas);
    check(cudaMemset(y, 255, width * 4));
    if (!muse_flash128(q, k, v, y, end - rows, rows, scale, nullptr))
        throw std::runtime_error("Muse flash requires SM80 or newer");
    check(cudaMemcpy(actual.data(), y, width * 4, cudaMemcpyDeviceToHost));
    double err = 0, norm = 0;
    float peak = 0;
    for (size_t i = 0; i < width; ++i) {
        const float delta = ref[i] - actual[i];
        err += double(delta) * delta;
        norm += double(ref[i]) * ref[i];
        peak = std::max(peak, std::abs(delta));
    }
    std::printf("Muse flash relative L2 %.6g max abs %.6g\n", std::sqrt(err / norm), peak);
    return !(err < norm * 1.e-4 && peak < .005f);
}

struct Format { int type, bytes, offset; };
constexpr Format formats[] = {{16,66,0},{17,74,0},{22,82,0},{18,98,0},{21,110,0},
                              {10,84,80},{12,144,0},{13,176,0},{14,210,208},{23,136,0}};

int compare(Format f) {
    using namespace strata;
    constexpr int e = 6656, h = 19968;
    const size_t bytes = size_t(e)*h/256*f.bytes;
    Device weights(2*bytes), src(8*h*sizeof(float)), q(8*h/32*36), scratch(poly::muse::mmvq_scratch_bytes(h,8));
    Device ref(16*h*sizeof(float)), actual(16*h*sizeof(float));
    std::mt19937 rng(731+f.type);
    std::vector<unsigned char> data(2*bytes);
    for (size_t i = 0; i < data.size(); i+=4) {
        const auto v = rng();
        std::memcpy(&data[i], &v, 4);
    }
    for (size_t i = f.offset; i < data.size(); i+=f.bytes) {
        data[i+1] = 0x20 + rng()%10;
        if (f.type==10 || f.type==12 || f.type==13) data[i+3] = 0x20 + rng()%10;
    }
    check(cudaMemcpy(weights.p, data.data(), data.size(), cudaMemcpyHostToDevice));
    std::vector<float> x(8*h);
    for (float& a : x) a = float(int(rng()%65535)-32767)/17283.f;
    check(cudaMemcpy(src.p,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice));
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    kernels::native_quantize_q8_1(static_cast<float*>(src.p),q.p,8*h,1,stream);
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    int failed = 0;
    for (bool pair : {true,false}) for (int n=1; n<=8; ++n) {
        const int in = pair ? e : h, out = pair ? h : e;
        const void* w2 = pair ? static_cast<char*>(weights.p)+bytes : nullptr;
        auto run = [&](bool fast) {
            float* y = static_cast<float*>(fast ? actual.p : ref.p);
            float* y2 = pair ? y+n*out : nullptr;
            if (fast) poly::muse::ffn_mmvq(f.type,weights.p,w2,q.p,scratch.p,y,y2,in,out,n,stream);
            else {
                kernels::native_mmvq(f.type,weights.p,q.p,y,in,out,n,stream);
                if (pair) kernels::native_mmvq(f.type,w2,q.p,y2,in,out,n,stream);
            }
        };
        std::vector<float> a(n*out*(pair?2:1)), b(a.size());
        check(cudaMemset(actual.p,255,a.size()*sizeof(float)));
        run(false);
        run(true);
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(a.data(),ref.p,a.size()*sizeof(float),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(),actual.p,b.size()*sizeof(float),cudaMemcpyDeviceToHost));
        int diff = 0;
        for (size_t i=0; i<a.size(); ++i)
            diff += !std::isfinite(a[i]) || std::memcmp(&a[i],&b[i],sizeof(float)) != 0;
        failed += diff != 0;
        float us[2][5];
        for (int k=0; k<5; ++k) for (int j=0; j<2; ++j) {
            const int fast = (k+j)&1;
            check(cudaEventRecord(start,stream));
            for (int r=0; r<3; ++r) run(fast);
            check(cudaEventRecord(stop,stream));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms,start,stop));
            us[fast][k] = ms*1000.f/3;
        }
        for (auto& row : us) std::sort(row,row+5);
        std::printf("%d %s %d %d %.2f %.2f\n",f.type,pair?"pair":"down",n,diff,us[0][2],us[1][2]);
        std::fflush(stdout);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaStreamDestroy(stream));
    return failed;
}

// Match the Muse FFN and attention shapes, including partial last warps. Compare
// every FP32 bit and check the inverse permutation on all three tensors.
template<int h> int compare_decode(strata::poly::muse::Iq2Types types, int n=1) {
    using namespace strata;
    constexpr int e = 6656, width = h > e ? h : e;
    constexpr auto stride = [](unsigned t) { return t == 16 ? 66 : t == 17 ? 74 : 82; };
    const int sizes[] = {stride(types.gate), stride(types.up), stride(types.down)};
    constexpr size_t blocks = size_t(e)*h/256;
    const size_t bytes = blocks * (sizes[0]+sizes[1]+sizes[2]);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    Device weights(bytes), src(2*n*width*sizeof(float)), q(2*n*width/32*36), scratch(poly::muse::mmvq_scratch_bytes(width,n));
    Device ref(n*(2*h+e)*sizeof(float)), actual(n*(2*h+e)*sizeof(float));
    std::mt19937 rng(318);
    std::vector<unsigned char> data(bytes);
    for (size_t i=0; i<data.size(); i+=4) {
        const unsigned v=rng();
        std::memcpy(data.data()+i, &v, 4);
    }
    size_t offset = 0;
    for (int size : sizes)
        for (size_t i=0; i<blocks; ++i, offset+=size) data[offset+1]=0x20+rng()%10;
    std::vector<float> x(2*n*width);
    for (float& v : x) v = float(int(rng()%65535)-32767)/17283.f;
    auto* gate = static_cast<unsigned char*>(weights.p);
    auto* up = gate+blocks*sizes[0];
    auto* down = up+blocks*sizes[1];
    auto* qd = static_cast<char*>(q.p)+n*width/32*36;
    check(cudaMemcpy(gate,data.data(),data.size(),cudaMemcpyHostToDevice));
    check(cudaMemcpy(src.p,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice));
    kernels::native_quantize_q8_1(static_cast<float*>(src.p),q.p,2*n*width,1,stream);
    auto run = [&](int mode, bool pair) {
        auto* y = static_cast<float*>(mode ? actual.p : ref.p)+(pair ? 0 : 2*h*n);
        if (mode) {
            poly::muse::iq2_decode(pair?gate:down,pair?up:nullptr,pair?q.p:qd,scratch.p,
                                    y,pair?y+h*n:nullptr,pair?types.gate:types.down,types.up,h,stream,n);
        } else if (pair) {
            kernels::native_mmvq(types.gate,gate,q.p,y,e,h,n,stream);
            kernels::native_mmvq(types.up,up,q.p,y+h*n,e,h,n,stream);
        } else kernels::native_mmvq(types.down,down,qd,y,h,e,n,stream);
    };
    cudaEvent_t start,stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    auto time_us = [&](int mode, bool pair) {
        float samples[7];
        for (float& us : samples) {
            check(cudaEventRecord(start,stream));
            for (int i=0; i<6; ++i) run(mode,pair);
            check(cudaEventRecord(stop,stream));
            check(cudaEventSynchronize(stop));
            check(cudaEventElapsedTime(&us,start,stop));
            us *= 1000.f/6;
        }
        std::sort(samples,samples+7);
        return samples[3];
    };
    bool failed=false;
    std::vector<float> a((2*h+e)*n), b(a.size());
    for (int mode=0; mode<=1; ++mode) {
        if (mode==1) poly::muse::iq2_layout(gate,up,down,types,h,true,stream);
        run(mode,true);
        run(mode,false);
        auto& dst=mode ? b : a;
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(dst.data(),mode?actual.p:ref.p,dst.size()*sizeof(float),cudaMemcpyDeviceToHost));
        size_t diff=0;
        for (size_t i=0; i<a.size(); ++i)
            diff+=!std::isfinite(dst[i]) || std::memcmp(&a[i],&dst[i],sizeof(float))!=0;
        failed |= diff!=0;
        const float pair=time_us(mode,true), proj=time_us(mode,false);
        std::printf("iq2 decode width=%d rows=%d types=%u/%u/%u mode=%d diff=%zu gate_up_us=%.2f down_us=%.2f total_us=%.2f\n",
                    h,n,types.gate,types.up,types.down,mode,diff,pair,proj,pair+proj);
    }
    poly::muse::iq2_layout(gate,up,down,types,h,false,stream);
    check(cudaStreamSynchronize(stream));
    std::vector<unsigned char> restored(data.size());
    check(cudaMemcpy(restored.data(),gate,data.size(),cudaMemcpyDeviceToHost));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaStreamDestroy(stream));
    if (restored!=data) throw std::runtime_error("IQ2 layout round trip");
    return failed ? 1 : 0;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && !std::strcmp(argv[1], "flash")) return compare_flash();
    if (argc == 2 && !std::strcmp(argv[1], "iq2-decode")) return compare_decode<19968>({16,16,16}) || compare_decode<4096>({16,16,16});
    if (argc == 2 && !std::strcmp(argv[1], "iq2-repeat")) {
        for (int n : {1,2,3,4,8})
            if (compare_decode<19968>({16,16,16},n) || compare_decode<4096>({17,22,16},n)) return 1;
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "iq2-gsq"))
        return compare_decode<19968>({16,17,22}) || compare_decode<19968>({17,22,16}) ||
               compare_decode<4096>({17,16,17});
    int failures=0, tested=0;
    for (Format f : formats) if (argc==1 || f.type==std::atoi(argv[1])) {
        failures += compare(f);
        ++tested;
    }
    return !tested || failures ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 2;
}
