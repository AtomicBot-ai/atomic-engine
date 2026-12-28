// Check mixed-format Muse FFN products directly against the target CUDA
// kernels before attributing differences between GGUFs to quantization.
#include "muse_cpu.hpp"
#include "muse_mmvq.hpp"
#include "muse_overlap.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <random>
#include <stdexcept>

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

// Host and device split an output along rows. Check both halves against
// native CPU arithmetic, including non-power-of-two scales at Muse widths.
static int overlap(int only, bool variable = false) {
    using namespace strata;
    namespace muse = strata::poly::muse;
    const int channels = variable ? 256 : 48;
    const int cached_first = variable ? muse::Overlap::rows(channels, 19968, muse::Overlap::minimum) : 16;
    int bad=0, checked=0;
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    for (int type : {10,12,13,14,16,17,18,21,22,23}) {
        if (only && only!=type) continue;
        int diff=0;
        for (int width : {6656,19968}) {
            const int blocks=width/256, groups=width/32, bytes=quant::type_info(type)->bytes;
            std::mt19937 rng(291+type+width);
            std::vector<uint8_t> x(8*groups*36), w(channels*blocks*bytes);
            for (auto& v : x) v=uint8_t(rng()%255-127);
            for (int i=0; i<groups*8; ++i) x[i*36+1]=uint8_t(29+rng()%17);
            for (auto& v : w) v=uint8_t(rng());
            for (int i=0; i<channels*blocks; ++i) {
                auto* p=w.data()+i*bytes+(type==14 ? 208 : type==10 ? 80 : 0);
                p[1]=uint8_t(25+rng()%15);
                if (type==10 || type==12 || type==13) p[3]=uint8_t(25+rng()%15);
            }
            std::vector<muse::Tile> tiles(channels/8*blocks);
            std::vector<muse::Input> inputs(groups*8);
            std::vector<poly::detail::IqQ81Block> native(8*blocks);
            std::vector<muse::Sums> sums(8*blocks);
            std::vector<muse::IqTile> cache((channels-cached_first)*blocks);
            std::vector<muse::IqInput> iq(8*blocks);
            const bool tiled=muse::tileable(type) || type==21;
            if (tiled) {
                muse::pack_iq(type,cache.data(),w.data()+cached_first*blocks*bytes,(channels-cached_first)*blocks);
                muse::prepare_iq(iq.data(),x.data(),8*blocks);
            }
            if (type==23) {
                muse::pack(tiles.data(),w.data(),width,0,channels);
                muse::prepare(inputs.data(),x.data(),8*groups);
            } else muse::prepare_native(native.data(),sums.data(),x.data(),8*blocks);
            const size_t size=type==23 ? tiles.size()*sizeof(muse::Tile) : w.size();
            void *dx, *dw, *scratch;
            float *dy;
            check(cudaMalloc(&dx,x.size()));
            check(cudaMalloc(&dw,size));
            check(cudaMalloc(&scratch,muse::mmvq_scratch_bytes(width,8)));
            check(cudaMalloc(&dy,8*channels*sizeof(float)));
            check(cudaMemcpy(dx,x.data(),x.size(),cudaMemcpyHostToDevice));
            check(cudaMemcpy(dw,type==23 ? static_cast<void*>(tiles.data()) : w.data(),size,cudaMemcpyHostToDevice));
            for (int n=1; n<=8; ++n) {
                // Keep one CPU cache while the split moves in both directions.
                constexpr int percent[] = {12,25,37,50,24,46,19,32};
                const int prefix = variable ? muse::Overlap::rows(channels,19968,percent[n-1]) : cached_first;
                std::vector<float> ref(n*channels), got(n*channels);
                auto cpu = [&](float* dst, int start, bool use_cache) {
                    if (type==23) muse::mul(tiles.data(),inputs.data(),dst,width,channels,n,start,channels);
                    else if (use_cache) muse::mul_iq(type,cache.data(),iq.data(),dst+cached_first,width,channels,n,
                                                    start-cached_first,channels-cached_first);
                    else muse::mul_native(type,w.data(),native.data(),sums.data(),dst,width,channels,n,start,channels);
                };
                cpu(ref.data(),0,false);
                muse::host_rows(type,dw,dx,scratch,dy,width,prefix,n,stream);
                cpu(got.data(),prefix,tiled);
                check(cudaStreamSynchronize(stream));
                check(cudaMemcpy2D(got.data(),channels*sizeof(float),dy,prefix*sizeof(float),
                                   prefix*sizeof(float),n,cudaMemcpyDeviceToHost));
                for (int j=0; j<channels*n; ++j) {
                    if (std::memcmp(&ref[j],&got[j],sizeof(float)) && ++diff==1)
                        std::fprintf(stderr,"type=%d width=%d n=%d j=%d ref=%g got=%g\n",type,width,n,j,ref[j],got[j]);
                    ++checked;
                }
            }
            cudaFree(dx); cudaFree(dw); cudaFree(dy); cudaFree(scratch);
        }
        bad+=diff;
        std::printf("Muse split %s differences %d\n",quant::type_info(type)->name,diff);
    }
    cudaStreamDestroy(stream);
    std::printf("Checked %d values\n",checked);
    return bad || !checked;
}

int main(int argc, char** argv) {
    using namespace strata;
    namespace muse = strata::poly::muse;
    if (!quant::isa_ok(quant::Isa::AvxVnni)) return 77;
    if (argc>1 && std::strcmp(argv[1],"auto")==0) return overlap(argc>2 ? std::atoi(argv[2]) : 0,true);
    if (argc>1 && std::strcmp(argv[1],"overlap")==0) return overlap(argc>2 ? std::atoi(argv[2]) : 0);
    constexpr int width = 768, channels = 32, groups = width / 32, blocks = width / 256;
    std::vector<uint8_t> x(8*groups*36);
    std::mt19937 rng(1257);
    for (auto& v : x) v = uint8_t(int(rng()%11)-5);
    for (int i = 0; i < groups*8; ++i) {
        x[i*36] = 0;
        x[i*36+1] = uint8_t(i%2 ? 0x38 : 0x3c);
        x[i*36+2] = x[i*36+3] = 0;
    }
    std::vector<poly::detail::IqQ81Block> input(8*blocks);
    std::vector<muse::Sums> sums(8*blocks);
    muse::prepare_native(input.data(),sums.data(),x.data(),8*blocks);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    void *dx = nullptr, *dw = nullptr;
    float* dy = nullptr;
    check(cudaMalloc(&dx,x.size()));
    check(cudaMalloc(&dw,channels*blocks*210));
    check(cudaMalloc(&dy,channels*8*sizeof(float)));
    check(cudaMemcpy(dx,x.data(),x.size(),cudaMemcpyHostToDevice));
    int errors = 0, checked = 0;
    const bool tiled = argc > 1 && std::strcmp(argv[1], "iq-tile") == 0;
    std::vector<muse::IqInput> tx(8*blocks);
    if (tiled) muse::prepare_iq(tx.data(), x.data(), 8*blocks);
    for (int type : {10,12,13,14,16,17,18,21,22}) {
        if (tiled ? !muse::tileable(type) : (argc > 1 && type != std::atoi(argv[1]))) continue;
        std::mt19937 weights(700+type);
        const auto bytes = quant::type_info(type)->bytes;
        std::vector<uint8_t> w(channels * blocks * bytes);
        for (auto& v : w) v = uint8_t(weights());
        // Binary-exact scales and small integer codes keep rounding out of
        // this check, including the IQ kernels' signed integer divisions.
        for (int i = 0; i < channels * blocks; ++i) {
            auto* p = w.data() + i*bytes + (type==14 ? 208 : type==10 ? 80 : 0);
            p[0]=0; p[1]=uint8_t(i%2 ? 0x34 : 0x38);
            if (type==10 || type==12 || type==13) { p[2]=0; p[3]=0x30; }
        }
        check(cudaMemcpy(dw,w.data(),w.size(),cudaMemcpyHostToDevice));
        kernels::native_mmvq(type,dw,dx,dy,width,channels,8,stream);
        check(cudaStreamSynchronize(stream));
        std::vector<float> expected(channels*8);
        check(cudaMemcpy(expected.data(),dy,expected.size()*sizeof(float),cudaMemcpyDeviceToHost));
        std::vector<muse::IqTile> tw(channels*blocks);
        if (tiled) muse::pack_iq(type,tw.data(),w.data(),channels*blocks);
        int diff = 0, compared = 0;
        for (int n = 1; n <= 8; ++n) {
            if (!tiled && n > 3 && n < 8) continue;
            compared += channels*n;
            std::vector<float> actual(channels*n);
            for (int r : {0,16})
                if (tiled) muse::mul_iq(type,tw.data(),tx.data(),actual.data(),width,channels,n,r,r+16);
                else muse::mul_native(type,w.data(),input.data(),sums.data(),actual.data(),width,channels,n,r,r+16);
            for (int j=0; j<channels*n; ++j) {
                if (actual[j]!=expected[j] && ++diff==1)
                    std::fprintf(stderr,"type=%d n=%d j=%d CPU=%g CUDA=%g\n",type,n,j,actual[j],expected[j]);
            }
        }
        std::printf("Muse %s differences %d / %d\n",quant::type_info(type)->name,diff,compared);
        errors += diff;
        ++checked;
    }
    cudaFree(dx); cudaFree(dw); cudaFree(dy); cudaStreamDestroy(stream);
    return errors || !checked;
}
