// Focused Metal parity without a model download.
#include "test_utils.hpp"
#include "../src/poly/nemochonk_launch.hpp"
#include "../src/poly/nemochonk_selector.hpp"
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

// A new position inside the same bidirectional draft block advances the
// left edge by one. Both windows wrap before the first query here.
static int draft_attention(g::Stream s) {
    constexpr int width = 128, rows = 4, d = 3072;
    auto q = values(rows*d);
    Buffer query(q), out(rows*d*sizeof(float));
    int bad = 0;
    for (int window : {4096,16384}) {
        int ring = window+16, end = ring+13;
        auto keys = values(ring*1024,.2f), vals = values(ring*1024,.5f);
        // Amplify an off-by-one error at the left edge.
        for (int j = 13; j <= 17; ++j) std::fill_n(vals.data()+j*1024,width,float(window));
        Buffer k(keys), v(vals);
        launch(s,"nano_dattn",{{query.ptr,k.ptr,v.ptr,out.ptr},window,end},1,rows,256);
        ck(g::stream_synchronize(s));
        auto got = out.read<float>(rows*d);
        for (int row = 0; row < rows; ++row) {
            std::vector<double> sum(width);
            double total = 0;
            const auto* x = q.data()+row*d;
            for (int j = end-16+row+1-window; j < end; ++j) {
                const int off = (j%ring)*1024;
                double dot = std::inner_product(x,x+width,keys.begin()+off,0.0);
                double weight = std::exp(dot/std::sqrt(double(width)));
                for (int i = 0; i < width; ++i) sum[i] += weight*vals[off+i];
                total += weight;
            }
            std::vector<float> ref(width);
            for (int i = 0; i < width; ++i) ref[i] = float(sum[i]/total);
            bad += compare({got.begin()+row*d,got.begin()+row*d+width},ref,
                           window == 4096 ? "DFlash local" : "DFlash global");
        }
    }
    return bad;
}

static int draft_readout(g::Stream s) {
    constexpr int rows = 2, d = 3072, taps = 5;
    auto streams = values(rows*3*d,.6f);
    Buffer state(streams), x(rows*d*4), features(rows*d*taps*4);
    std::vector<float> expected(rows*d*taps);
    for (int slot = 0; slot < taps; ++slot) {
        std::vector<float> read{.3f,.1f*slot,.8f};
        std::vector<float> norm(d,.5f+slot);
        Buffer r(read), w(norm);
        launch(s,"nano_read",{{state.ptr,r.ptr,w.ptr,x.ptr}},rows);
        launch(s,"nano_capture",{{x.ptr,features.ptr},slot,taps},d/256,rows,256);
        ck(g::stream_synchronize(s));
        for (int j = 0; j < rows; ++j) {
            float* dst = expected.data()+(j*taps+slot)*d;
            double sum = 0;
            for (int i = 0; i < d; ++i) {
                for (int k = 0; k < 3; ++k) dst[i] += streams[(j*3+k)*d+i]*read[k];
                sum += dst[i]*dst[i];
            }
            for (int i = 0; i < d; ++i) dst[i] *= norm[i]/std::sqrt(sum/d+1e-5);
        }
    }
    return compare(features.read<float>(expected.size()),expected,"DFlash block readout");
}

static int draft_selector() {
    using strata::poly::nano_metal::draft_pick;
    constexpr int vocab = 33, rank = 256;
    std::vector<uint16_t> prev(vocab*rank), next(vocab*rank);
    std::vector<float> logits(vocab,-10.f), h(rank);
    h[0] = 1;
    prev[0] = 0x3f80; // 1
    // A tie after BF16 rounding keeps the better unconditioned logit.
    logits[1] = 11.091674f;
    logits[2] = 11.236878f;
    next[rank] = 0xbdd4;   // -0.103515625
    next[2*rank] = 0xbe9c; // -0.3046875
    int bad = draft_pick(logits.data(),vocab,h.data(),0,prev.data(),next.data()) != 2;
    // Equal BF16 logits prefer the lower ID. Candidate 32 misses the
    // shortlist, so its transition bonus must have no effect.
    std::fill(logits.begin(),logits.end(),1.f);
    logits[32] += .001f;
    next[32*rank] = 0x4000;
    bad += draft_pick(logits.data(),vocab,h.data(),0,prev.data(),next.data()) != 0;
    std::printf("DFlash selector: %d mismatches\n",bad);
    return bad;
}

// The root has two alternatives. The second branch has the more likely
// continuation, even though its first token was not the greedy draft.
static int tree_plan() {
    using namespace strata::poly::nano_metal;
    int ids[4]{}, parents[5]{};
    auto scores = [](int depth, int token) {
        Shortlist top{};
        for (int i=0;i<32;++i) top[i]={-100.f,i+10};
        if (!depth) {
            top[0].logit=std::log(.6f);
            top[1].logit=std::log(.4f);
        } else if (token==10) {
            for (auto& c:top) c.logit=0;
        } else top[2].logit=0;
        return top;
    };
    int count=expand_tree<4>(1,2,3,ids,parents,scores);
    int bad=count!=3 || ids[0]!=10 || ids[1]!=11 || ids[2]!=12 ||
            parents[1]!=0 || parents[2]!=0 || parents[3]!=2;
    count=expand_tree<4>(1,2,4,ids,parents,[](int,int) {
        Shortlist top{};
        for (int i=0;i<32;++i) top[i]={i ? -100.f : 0.f,i+2};
        return top;
    });
    bad+=count!=1 || ids[0]!=2;
    std::printf("Nano tree plan: %d mismatches\n",bad);
    return bad;
}

static int tree_verification(g::Stream s) {
    // Paths 0, 0-1, 0-2, 0-2-3, 0-1-4. Row four jumps back over two
    // siblings. Compare its state to a standalone chain with rows 0,1,4.
    constexpr uint32_t paths=1u|(3u<<5)|(5u<<10)|(13u<<15)|(19u<<20);
    constexpr int inner=1536,channels=16896,n=5;
    auto input=values(channels*n,.12f);
    auto run=[&](int count, uint32_t mask) {
        std::vector<float> packed;
        // nano_conv consumes separate Q, K, V matrices in that order.
        int offset=0;
        for (int width:{3072,9216,4608}) {
            for (int j=0;j<count;++j) {
                int row=mask?j:(j==2?4:j);
                auto first=input.begin()+offset+row*width;
                packed.insert(packed.end(),first,first+width);
            }
            offset+=n*width;
        }
        Buffer src(packed), history(values(3*channels)), conv(values(4*channels));
        Buffer qkv(count*channels*4), histories((count-1)*3*channels*4);
        Buffer state(values(inner*128,.02f)), states((count-1)*inner*128*4);
        Buffer alpha(std::vector<float>(count*24,.3f)),beta(std::vector<float>(count*72,.2f));
        Buffer dt(values(24)), decay(std::vector<float>(24,-.2f)), gate(values(count*inner));
        launch(s,"nano_conv",{{src.ptr,history.ptr,conv.ptr,qkv.ptr,histories.ptr},count,0,0,mask},channels/256,1,256);
        launch(s,"nano_delta",{{state.ptr,qkv.ptr,alpha.ptr,beta.ptr,decay.ptr,dt.ptr,gate.ptr,states.ptr},count,0,0,mask},inner);
        ck(g::stream_synchronize(s));
        auto result=state.read<float>(inner*128), h=history.read<float>(3*channels);
        result.insert(result.end(),h.begin(),h.end());
        return result;
    };
    int bad=compare(run(n,paths),run(3,0),"Nano tree recurrence and history",0);
    // Cross 2048 inside the tree. Rank the newest keys first. The last
    // row must include its parent and exclude both rows on the other path.
    constexpr int pos=2046, stride=pos+n;
    std::vector<float> keys(stride*128),vals(stride*256);
    for (int j=0;j<stride;++j) keys[j*128]=float(j);
    for (int j=0;j<n;++j) std::fill_n(vals.data()+(pos+j)*256,256,2048.f*(1<<j));
    Buffer k(keys), q(std::vector<float>(n*512,1.f)), w(std::vector<float>(n*4,1.f));
    Buffer scores(n*stride*4), ids(n*2048*4), values_buf(vals);
    Buffer queries(std::vector<float>(n*4096)), kv(std::vector<float>(stride*256)), out(n*4096*4);
    launch(s,"nano_index",{{q.ptr,w.ptr,k.ptr,scores.ptr},stride,pos,.25f,paths},(stride+7)/8,n);
    launch(s,"nano_select",{{scores.ptr,ids.ptr},stride,pos,0,paths},n,1,256);
    launch(s,"nano_mqa",{{queries.ptr,kv.ptr,values_buf.ptr,out.ptr,ids.ptr},n,pos,0,paths},16,n,256);
    ck(g::stream_synchronize(s));
    auto selected=ids.read<int>(n*2048);
    bad+=selected[4*2048]!=1 || selected[5*2048-3]!=pos ||
         selected[5*2048-2]!=pos+1 || selected[5*2048-1]!=pos+4;
    std::vector<float> ref(n*4096);
    for (int j=0;j<n;++j) {
        uint32_t path=(paths>>(5*j))&31;
        std::fill_n(ref.begin()+j*4096,4096,float(path)*2048/(j?2048:2047));
    }
    bad+=compare(out.read<float>(ref.size()),ref,"Nano tree sparse MQA");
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
    if (argc == 2 && std::string_view(argv[1]) == "--draft-readout") {
        bad = draft_readout(s) + draft_selector();
        ck(g::stream_destroy(s));
        return bad != 0;
    }
    if (argc != 2 || std::string_view(argv[1]) != "--draft-tree") bad += selection(s);
    if (argc == 2 && std::string_view(argv[1]) == "--select") {
        ck(g::stream_destroy(s));
        return bad != 0;
    }
    bad += tree_plan() + tree_verification(s);
    if (argc == 2 && std::string_view(argv[1]) == "--draft-tree") {
        ck(g::stream_destroy(s));
        return bad != 0;
    }
    bad += draft_readout(s) + draft_selector();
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
