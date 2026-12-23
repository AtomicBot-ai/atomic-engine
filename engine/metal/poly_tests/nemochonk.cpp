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

// Two output tiles, different signed scales and both Q4_0 nibbles.
static int draft_projection(g::Stream s) {
    constexpr int blocks = 3, outputs = 32;
    struct Q4 { _Float16 d; uint8_t q[16]; };
    struct Q8 { _Float16 d, sum; int8_t q[32]; };
    static_assert(sizeof(Q4) == 18 && sizeof(Q8) == 36);
    Q4 w[outputs][blocks]{};
    Q8 x[16][blocks]{};
    for (int i = 0; i < outputs; ++i) for (int b = 0; b < blocks; ++b) {
        w[i][b].d = _Float16((i%7-b-2)/64.f);
        for (int k = 0; k < 16; ++k) w[i][b].q[k] = uint8_t(i*37+b*53+k*11);
    }
    for (int t = 0; t < 16; ++t) for (int b = 0; b < blocks; ++b) {
        x[t][b].d = _Float16((t+b+1)/512.f);
        for (int k = 0; k < 32; ++k) x[t][b].q[k] = (t*41+b*7+k*17)%255-127;
    }
    std::vector<float> ref(16*outputs);
    for (int t = 0; t < 16; ++t) for (int i = 0; i < outputs; ++i)
        for (int b = 0; b < blocks; ++b) {
            int dot = 0;
            for (int k = 0; k < 32; ++k) {
                int q = (w[i][b].q[k%16] >> (k/16*4)) & 15;
                dot += (q-8)*x[t][b].q[k];
            }
            ref[t*outputs+i] += dot*float(w[i][b].d)*float(x[t][b].d);
        }
    Buffer weight(sizeof(w)), input(sizeof(x)), out(ref.size()*sizeof(float));
    weight.put(w,sizeof(w));
    input.put(x,sizeof(x));
    launch(s,"nano_dproject16",{{weight.ptr,input.ptr,out.ptr},blocks,outputs},outputs/16,1,64);
    ck(g::stream_synchronize(s));
    return compare(out.read<float>(ref.size()),ref,"DFlash Q4 projection");
}

// Compare the parallel softmax with a serial FP64 reference. Use uneven
// partitions and a local window that has already wrapped the KV ring.
static int draft_attention(g::Stream s) {
    constexpr int ring = 4112, end = ring+13, width = 128;
    auto q = values(width), keys = values(end*1024), vals = values(end*1024,.5f);
    Buffer query(q), k(keys), v(vals), out(width*sizeof(float));
    int bad = 0;
    for (int local : {0,1}) {
        launch(s,"nano_dattn",{{query.ptr,k.ptr,v.ptr,out.ptr},local,end},1,1,256);
        ck(g::stream_synchronize(s));
        std::vector<double> sum(width);
        double total = 0;
        for (int j = local ? end-ring : 0; j < end; ++j) {
            const int off = (local ? j%ring : j)*1024;
            double dot = std::inner_product(q.begin(),q.end(),keys.begin()+off,0.0);
            double weight = std::exp(dot/std::sqrt(double(width)));
            for (int i = 0; i < width; ++i) sum[i] += weight*vals[off+i];
            total += weight;
        }
        std::vector<float> ref(width);
        for (int i = 0; i < width; ++i) ref[i] = float(sum[i]/total);
        bad += compare(out.read<float>(width),ref,local ? "DFlash local" : "DFlash global");
    }
    return bad;
}

int main(int argc, char** argv) {
    int bad = 0;
    g::Stream s;
    ck(g::stream_create(&s));
    if (argc == 2 && std::string_view(argv[1]) == "--draft-projection") {
        bad = draft_projection(s);
        ck(g::stream_destroy(s));
        return bad != 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--draft-attention") {
        bad = draft_attention(s);
        ck(g::stream_destroy(s));
        return bad != 0;
    }
    bad += selection(s);
    if (argc == 2 && std::string_view(argv[1]) == "--select") {
        ck(g::stream_destroy(s));
        return bad != 0;
    }
    bad += draft_attention(s);
    bad += draft_projection(s);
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
