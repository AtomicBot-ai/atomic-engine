// Focused Metal parity without a model download.
#include "test_utils.hpp"
#include "../src/poly/nemochonk_launch.hpp"
#include <algorithm>
#include <numeric>
#include <string_view>

using strata::poly::nano_metal::launch;

static int selection(g::Stream s) {
    int bad = 0;
    // Stable top-k across the window boundary and on a long, tied prefix.
    for (int size : {2049,32768}) {
        std::vector<float> scores(size*2);
        for (int i=0; i<size; ++i) scores[i]=scores[size+i]=float((i*97)%113-57);
        scores.back()=100;
        Buffer input(scores), selected(4096*4);
        launch(s,"nano_select",{{input.ptr,selected.ptr},size,size-2},2,1,256);
        ck(g::stream_synchronize(s));
        auto got=selected.read<int>(4096);
        for (int j=0; j<2; ++j) {
            std::vector<int> order(size-1+j);
            std::iota(order.begin(),order.end(),0);
            std::stable_sort(order.begin(),order.end(),[&](int a,int b) {
                return scores[j*size+a]>scores[j*size+b];
            });
            std::sort(order.begin(),order.begin()+2048);
            bad += !std::equal(order.begin(),order.begin()+2048,got.begin()+j*2048);
        }
    }
    std::printf("Nano sparse selection: %d mismatched rows\n",bad);
    return bad;
}

int main(int argc, char** argv) {
    int bad = 0;
    g::Stream s;
    ck(g::stream_create(&s));
    bad += selection(s);
    if (argc == 2 && std::string_view(argv[1]) == "--select") {
        ck(g::stream_destroy(s));
        return bad != 0;
    }
    // Two time steps, three ordered updates, distinct keys for every head.
    constexpr int n = 2, inner = 1536, channels = 16896;
    auto state = values(inner*128,.02f), qkv = values(n*channels,.08f);
    auto alpha = values(n*24), beta = values(n*72), dt = values(24,.5f);
    auto decay = std::vector<float>(24,-.2f), gate = values(n*inner);
    Buffer ds(state), dq(qkv), da(alpha), db(beta), dd(decay), dtb(dt), dg(gate);
    launch(s,"nano_delta",{{ds.ptr,dq.ptr,da.ptr,db.ptr,dd.ptr,dtb.ptr,dg.ptr},n},inner);
    for (int j = 0; j < n; ++j) for (int i = 0; i < inner; ++i) {
        int h = i/64;
        auto row = state.data()+128*i;
        auto q = qkv.data()+j*channels+128*h;
        float decay_factor = std::exp(decay[h]*std::log1p(std::exp(alpha[j*24+h]+dt[h])));
        for (int k = 0; k < 128; ++k) row[k] *= decay_factor;
        for (int step = 0; step < 3; ++step) {
            auto key = q+(1+step)*3072;
            float v = qkv[j*channels+12288+step*inner+i];
            float residual = v-std::inner_product(row,row+128,key,0.f);
            float corr = residual/(1+std::exp(-beta[j*72+step*24+h]));
            for (int k = 0; k < 128; ++k) row[k] += key[k]*corr;
        }
        auto& z = gate[j*inner+i];
        z *= std::inner_product(row,row+128,q,0.f)/std::sqrt(128.f)/(1+std::exp(-z));
    }
    ck(g::stream_synchronize(s));
    bad += compare(ds.read<float>(state.size()),state,"Nano recurrence");
    bad += compare(dg.read<float>(gate.size()),gate,"Nano output gate");

    // Selection is biased, weights are not. Equal scores prefer lower IDs.
    std::vector<float> probs(512,.25f), bias(512);
    probs[470] = .5f;
    bias[321] = 1.f;
    Buffer dp(probs), dBias(bias), ids(40), weights(40), invalid(std::vector<float>{0});
    launch(s,"nano_top",{{dp.ptr,dBias.ptr,ids.ptr,weights.ptr,invalid.ptr},1,0,3.16f},1);
    ck(g::stream_synchronize(s));
    bad += ids.read<int>(10) != std::vector<int>({321,470,0,1,2,3,4,5,6,7});
    std::vector<float> expected(10,3.16f/11);
    expected[1] *= 2;
    bad += compare(weights.read<float>(10),expected,"Nano router");

    // Cross 2048 with a sparse list that excludes row zero on the last query.
    std::vector<float> vals(2049*256);
    std::fill_n(vals.begin(),256,2048.f);
    std::fill_n(vals.end()-256,256,4096.f);
    Buffer keys(std::vector<float>(vals.size())), kv(vals), queries(values(2*4096));
    Buffer out(2*4096*4), rows(2*2048*4);
    std::vector<int> sel(4096);
    std::iota(sel.begin(),sel.begin()+2048,0);
    std::iota(sel.begin()+2048,sel.end(),1);
    rows.put(sel.data(),sel.size()*4);
    launch(s,"nano_mqa",{{queries.ptr,keys.ptr,kv.ptr,out.ptr,rows.ptr},2,2047},16,2,256);
    ck(g::stream_synchronize(s));
    std::vector<float> ref(8192,1.f);
    std::fill(ref.begin()+4096,ref.end(),2.f);
    bad += compare(out.read<float>(ref.size()),ref,"Nano sparse MQA");
    ck(g::stream_destroy(s));
    return bad != 0;
}
