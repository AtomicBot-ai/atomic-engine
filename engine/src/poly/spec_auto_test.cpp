#ifdef NDEBUG
#undef NDEBUG
#endif
#include "spec_auto.hpp"
#include <cassert>
#include <fstream>
using P = strata::poly::SpecAuto;

void check_auto_offload() {
    assert(P::swap_capacity(64,12.4,1u<<20) == 64);
    assert(P::swap_capacity(64,4.,1u<<20) == 32);
    assert(P::swap_capacity(64,4.,2u<<20) == 16);
    assert(P::swap_capacity(64,0.,1u<<20) == 64);
    assert(P::swap_capacity(8,0.1,2u<<20) == 8);
    assert(P::compare_basin(6,0.32,8192,false,false,0));
    assert(!P::compare_basin(6,0.32,8192,false,false,1));
    assert(!P::compare_basin(6,0.32,4096,false,false,0));
    assert(!P::compare_basin(6,0.32,8192,true,false,0));
    assert(!P::compare_basin(6,0.32,8192,false,true,0));
    assert(!P::compare_basin(8,0.99,8192,false,false,0));
}

void check_long_refresh() {
    constexpr int n = 8192, out = 129;
    const int bin = P::bin(n, true);
    auto add = [&](P& p, P::Mode mode, double ms) {
        P::Choice c{bin, mode, "test"};
        assert(p.observe(c, out, ms, true, mode == P::Native ? 0 : 128, true));
        p.record_cost(c, {}, n, 3000.);
    };
    auto pick = [&](const P& p, int tokens = 129, bool reuse = false) {
        return p.transfer(n, true, true, true, p, tokens, reuse).mode;
    };
    P initial;
    for (int i = 0; i < 4; ++i) add(initial, P::Dflash, 640.);
    assert(initial.bucket(bin).scores[P::Dflash].tps == 200.);
    assert(pick(initial) == P::Mtp);
    assert(pick(initial, P::min_tokens-1) == P::Dflash);
    assert(initial.transfer(n, true, false, true, initial, out).mode == P::Native);
    auto train = [&](double mtp_ms) {
        P p = initial;
        add(p, P::Mtp, mtp_ms);
        for (int i = 0; i < 3; ++i) add(p, P::Dflash, 640.);
        assert(pick(p) == P::Native);
        add(p, P::Native, 1400.);
        for (int i = 0; i < 3; ++i) add(p, P::Dflash, 640.);
        return p;
    };
    P slow = train(1100.);
    assert(pick(slow) == P::Dflash);
    assert(pick(slow, 0) == P::Mtp);  // legacy cadence
    P close = train(710.);
    assert(pick(close) == P::Mtp);   // close in total response time
    assert(pick(close, out, true) == P::Dflash);  // decode alone is much slower
    assert(close.transfer(n, true, false, true, close, out).mode == P::Dflash);
    for (int i = 0; i < 28; ++i) add(slow, P::Dflash, 640.);
    assert(pick(slow) == P::Mtp);    // bounded delay, even for an expensive probe
}

void check_work(const std::filesystem::path& dir) {
    std::vector<int32_t> text(8192);
    for (int i=0; i<8192; ++i) text[i] = i;
    assert(P::text_band(text)==0 && P::text_band({1,2,3})==-1);
    std::copy_n(text.begin(),512,text.end()-512);
    assert(P::text_band(text)==0); // Outside the 4096-token history.
    std::fill(text.end()-512,text.end(),19);
    assert(P::text_band(text)==3);

    P layouts[3];
    auto& dense=layouts[P::Dense];
    constexpr int n=8192, out=129;
    const int bin=P::bin(n,true);
    const P::Choice df{bin,P::Dflash,"measured"};
    auto add = [&](P& p, int band, int rounds, double price, P::Mode m=P::Dflash) {
        P::Choice c{bin,m,"measured"};
        assert(p.observe(c,out,rounds*price,true,rounds*3,true));
        p.record_cost(c,{},n,5000.);
        P::Curve curve;
        curve.bind(.7);
        for (int i=0;i<rounds;++i) curve.add(4,128/rounds,price);
        p.commit_curve(c,curve);
        std::array<int,9> windows{};
        windows[4]=rounds;
        assert(!p.record_work(c,band,windows,out,129-rounds));
        assert(p.record_work(c,band,windows,out,128-rounds));
    };
    assert(!dense.open(dir,91));
    add(dense,3,32,20.);
    add(dense,0,128,20.);
    add(layouts[P::Basin],3,32,25.);
    // Basin has no hard example yet. Borrow only until its first sample.
    auto easy=P::forecast(layouts,bin,3), hard=P::forecast(layouts,bin,0);
    assert(dense.latency(df,n,out)>layouts[1].latency(df,n,out));
    assert(dense.latency(df,n,out,easy[0])==5640. && layouts[1].latency(df,n,out,easy[1])==5800.);
    assert(dense.latency(df,n,out,hard[0])==7560. && layouts[1].latency(df,n,out,hard[1])==8200.);
    assert(easy[0].favorable && !hard[0].favorable && !P::forecast(layouts,bin,1)[0].favorable);
    assert(!P::forecast(layouts,bin,-1)[0].tps[P::Dflash]);
    assert(!P::forecast(layouts,bin+1,3)[0].tps[P::Dflash]);
    add(layouts[P::Basin],0,64,25.);
    add(layouts[P::Hybrid],0,32,30.);
    const auto separated=P::forecast(layouts,bin,0);
    assert(dense.latency(df,n,out,separated[0])==7560.);
    assert(layouts[1].latency(df,n,out,separated[1])==6600.);
    assert(layouts[2].latency(df,n,out,separated[2])==5960.);
    const auto unseen=P::forecast(layouts,bin,1);
    assert(dense.latency(df,n,out,unseen[0])==6600.); // own mean of 32 and 128
    assert(layouts[1].latency(df,n,out,unseen[1])==6200.); // own mean of 32 and 64
    add(dense,0,128,20.);
    add(dense,0,128,20.);
    auto pick=[&](int band) {
        return dense.transfer(n,true,true,true,dense,out,false,P::forecast(layouts,bin,band)[0]).mode;
    };
    assert(pick(0)==P::Mtp && pick(3)==P::Dflash);
    for (int i=0;i<3;++i) add(dense,3,32,20.);
    assert(pick(3)==P::Mtp); // bounded even on a run of favorable prompts
    add(dense,0,64,20.,P::Mtp);
    assert(dense.observe({bin,P::Native,"refresh"},out,3200.,true,0,true));
    assert(pick(3)==P::Dflash && pick(0)==P::Mtp);
    assert(dense.save());
    P restored[3];
    assert(restored[0].open(dir,91));
    assert(P::forecast(restored,bin,3)[0].tps[P::Dflash]==200.);
    assert(P::forecast(restored,bin,0)[0].tps[P::Dflash]==50.);
    const auto path=dir/"spec-v4-91.txt";
    std::ifstream in(path);
    std::string file((std::istreambuf_iterator<char>(in)),{});
    in.close();
    const auto tail=file.find("work-v1");
    assert(tail!=std::string::npos);
    std::ofstream(path)<<file.substr(0,tail)<<"work-v1\n-1\n";
    P damaged;
    assert(!damaged.open(dir,91));
    std::ofstream(path)<<file.substr(0,tail);
    assert(damaged.open(dir,91) && damaged.latency(df,n,out)==dense.latency(df,n,out));
    assert(!damaged.bucket(bin).scores[P::Dflash].work[3].known());
    std::filesystem::remove(path);
}

void check_layout_margin(const std::filesystem::path& dir) {
    constexpr int n=8192, out=129;
    const int bin=P::bin(n,true);
    const P::Choice df{bin,P::Dflash,"measured"};
    std::array<P::Estimate,3> prices{};
    prices[0]={5971.99/n,1140.31/128};
    prices[1]={5817.41/n,1254.08/128};
    auto decide=[&](int fastest, int safe, const char* reason="time") {
        P::DevicePlan plan{fastest,0,reason};
        auto t=P::stabilize(plan,prices,n,out,safe,false);
        return std::make_pair(plan,t);
    };
    // A 41 ms lead in a seven-second request is inside the initial margin.
    const auto first=decide(P::Basin,n+out);
    assert(first.first.layout==P::Dense && first.second.selection==1);
    assert(std::strcmp(first.first.reason,"decode")==0);
    for (const char* reason : {"probe_offload","reserve","backoff","explicit","probe_basin","probe"})
        assert(!decide(P::Basin,n+out,reason).second.selection);
    assert(!decide(P::Basin,n).second.selection);

    P p;
    assert(!p.open(dir,94));
    assert(p.observe(df,65,640.,true,32,true));
    p.record_cost(df,{},n,6000.);
    std::array<int,9> hist{};
    hist[2]=32;
    assert(p.record_work(df,2,hist,65,32));
    const auto& t=first.second;
    p.record_layout(df,2,t.before,t.selection,n,65,t.before.total(n,65)*.96);
    assert(p.save());
    P restored;
    assert(restored.open(dir,94));
    P::Forecast f;
    f.band=2;
    auto prior=restored.estimate(df,f);
    assert(prior.selected==1 && std::abs(prior.error-.04)<1e-8);
    f.band=0;
    assert(!restored.estimate(df,f).selected && !restored.estimate(df,f).error);
    prices[0].selected=prior.selected;
    prices[0].error=prior.error;
    prices[1].input=5660./n;
    auto held=decide(P::Basin,n+out);
    assert(held.first.layout==P::Dense && !std::strcmp(held.first.reason,"hold"));
    assert(held.second.selection==2 && held.second.previous==P::Dense);
    prices[0].error=.9;
    prices[1].input=5300./n;
    assert(decide(P::Basin,n+out).first.layout==P::Basin); // clear win despite outlier
    prices[1]={5870./n,1254./128,0.,2};
    assert(decide(P::Dense,n+out).first.layout==P::Basin); // can hold either layout
    prices[1].input=0.;
    assert(decide(P::Dense,n+out).first.layout==P::Dense); // no comparable prefill
    const auto path=dir/"spec-v4-94.txt";
    std::ofstream(path,std::ios::app)<<"partial";
    assert(!restored.open(dir,94));
    std::filesystem::remove(path);
}

void check_mtp_widths(const std::filesystem::path& dir) {
    const P::Choice mtp{P::bin(8192,true),P::Mtp,"test"};
    const auto path = dir/"spec-v4-93.txt";
    P p;
    assert(!p.open(dir,93));
    P::Curve cost;
    cost.bind(0.);
    auto answer=[&](int band, int progress) {
        auto w=p.mtp_window(mtp,band,cost);
        assert(!w.prior && !w.legacy);
        std::array<int,9> hist{};
        for (int i=0;i<16;++i) {
            for (auto* curve : {&cost,&w.serial}) {
                curve->add(2,2,10.);
                curve->add(3,progress,12.);
            }
            ++hist[2]; ++hist[3];
        }
        const int steps=16*(2+progress);
        assert(p.observe(mtp,steps+1,352.,true,48,true));
        p.commit_curve(mtp,cost);
        assert(p.record_work(mtp,band,hist,steps+1,steps-32,&w.serial));
    };
    answer(2,3);
    answer(0,1);
    assert(p.save());
    P again;
    assert(again.open(dir,93));
    // Both groups share the latest timings but only their own progress.
    auto wide=again.mtp_window(mtp,2,cost), narrow=again.mtp_window(mtp,0,cost);
    assert(wide.prior==32 && narrow.prior==32);
    // A cold profile used to close widths 4..8 forever after just a
    // few bad three-row rounds. Give the other widths a chance.
    assert(wide.limit(cost,8,29)==8 && narrow.limit(cost,8,29)==8);
    assert(narrow.limit(cost,3,29)==2 && wide.limit(cost,3,29)==3);
    for (int i=0;i<4;++i) narrow.serial.add(4,1,14.);
    assert(narrow.limit(cost,8,29)==2);
    assert(narrow.limit(cost,8,64)==8 && wide.limit(cost,2,29)==2);
    assert(!again.mtp_window(mtp,3,cost).prior && !again.mtp_window(mtp,-1,cost).prior);
    assert(!again.mtp_window({mtp.bucket+1,P::Mtp,"test"},2,cost).prior);
    // A discarded answer or rejected histogram cannot change the prior.
    narrow.serial.add(3,3,12.);
    assert(!again.record_work(mtp,0,std::array<int,9>{},129,0,&narrow.serial));
    assert(again.mtp_window(mtp,0,cost).prior==32);
    auto moved=cost;
    moved.bind(.4);
    assert(!again.mtp_window(mtp,2,moved).prior);
    again.commit_curve(mtp,moved);
    moved.add(3,1,16.);
    assert(!again.mtp_window(mtp,2,moved).prior);

    std::ifstream in(path);
    const std::string file((std::istreambuf_iterator<char>(in)),{});
    in.close();
    const auto tail=file.find("mtp-v1");
    assert(tail!=std::string::npos);
    std::ofstream(path)<<file.substr(0,tail)<<"mtp-v1\n65 1\n";
    assert(!again.open(dir,93));
    std::ofstream(path)<<file.substr(0,tail);
    assert(again.open(dir,93));
    const auto old=again.mtp_window(mtp,2,cost);
    assert(!old.prior && !old.legacy); // work-v1 alone has no per-width yields
    std::ofstream(path)<<file.substr(0,file.find("work-v1"));
    assert(again.open(dir,93));
    auto legacy=again.mtp_window(mtp,2,cost);
    assert(legacy.legacy && !legacy.prior);
    assert(legacy.limit(cost,8,29)==8); // unlabelled slow history cannot cap
    legacy.serial=narrow.serial;
    assert(legacy.limit(wide.serial,8,29)==8 && legacy.widened==1);
    std::filesystem::remove(path);
}

void check_band_probes(const std::filesystem::path& dir) {
    constexpr int n=8192, out=129;
    const int bin=P::bin(n,true);
    auto add=[&](P& p, P::Mode m, int band, double pass_ms) {
        const int rounds = band==0 ? 64 : 32;
        const P::Choice c{bin,m,"test"};
        assert(p.observe(c,out,pass_ms*rounds,true,rounds*3,true));
        p.record_cost(c,{},n,3000.);
        P::Curve curve;
        curve.bind(0.);
        for (int i=0;i<rounds;++i) curve.add(4,128/rounds,pass_ms);
        p.commit_curve(c,curve);
        std::array<int,9> hist{};
        hist[4]=rounds;
        assert(p.record_work(c,band,hist,out,128-rounds));
    };
    P profiles[3];
    auto& p=profiles[0];
    assert(!p.open(dir,92));
    for (int k : {2,3,0,3}) add(p,P::Dflash,k,16.);
    add(p,P::Mtp,0,10.);
    auto choose=[&](int band, int limit=129, bool reused=false, bool mtp=true) {
        return p.transfer(n,true,mtp,true,p,limit,reused,P::forecast(profiles,bin,band)[0]);
    };
    // Both have timed the less predictable text. Explore once when a
    // different band recurs and the penalty is small enough.
    const auto probe=choose(2);
    assert(probe.mode==P::Mtp && std::strcmp(probe.reason,"band")==0);
    assert(choose(2,31).mode==P::Dflash && choose(2,out,false,false).mode==P::Dflash);
    assert(choose(2,out,true).mode==P::Dflash); // no comparable prefill
    assert(std::strcmp(choose(0).reason,"band")!=0);
    assert(std::strcmp(choose(1).reason,"band")!=0); // neither has seen it
    const auto f=P::forecast(profiles,bin,2)[0];
    P expensive=p;
    expensive.record_cost(probe,{},n,6000.);
    assert(expensive.transfer(n,true,true,true,expensive,out,false,f).mode==P::Dflash);
    auto costly=f;
    costly.tps[P::Mtp]*=0.9;
    assert(p.transfer(n,true,true,true,p,out,false,costly).mode==P::Dflash);

    add(p,P::Mtp,2,10.);
    assert(p.save());
    p=P{};
    assert(p.open(dir,92));
    assert(std::strcmp(choose(3).reason,"band")!=0);
    add(p,P::Dflash,3,16.);
    add(p,P::Dflash,2,16.);
    assert(choose(3).mode!=P::Native && std::strcmp(choose(3).reason,"band")!=0); // slot used
    for (int i=0;i<4;++i) add(p,P::Dflash,2,16.);
    assert(choose(3).mode==P::Native); // bounded native delay
    assert(p.observe({bin,P::Native,"refresh"},out,1500.,true,0,true));
    for (int i=0;i<3;++i) add(p,P::Dflash,2,16.);
    assert(std::strcmp(choose(3).reason,"band")==0); // regular slot
    std::filesystem::remove(dir/"spec-v4-92.txt");
}

void check_prompt_1024() {
    const char* gpu = "NVIDIA GeForce RTX 4070 Laptop GPU";
    const auto cfg = P::startup(7068, 14818, -1, true);
    assert(cfg.batch == 256 && cfg.reserve == 1280 && cfg.limit == 6);
    assert(P::default_prompt_batch(cfg, gpu, true, 8448, 7068) == 1024);
    assert(P::default_prompt_batch(cfg, gpu, true, 1023, 7068) == 256);
    assert(P::default_prompt_batch(cfg, gpu, false, 8448, 7068) == 256);
    assert(P::default_prompt_batch(cfg, "NVIDIA GeForce RTX 4070", true, 8448, 7068) == 256);
    const auto tight = P::startup(7068, 14818, 4608, true);
    assert(P::default_prompt_batch(tight, gpu, true, 8448, 7068) == 256);
    const auto large = P::startup(23151, 14818, -1, true);
    assert(P::default_prompt_batch(large, "NVIDIA GeForce RTX 5090 Laptop GPU", true, 8448, 23151) == 512);
}

int main(int argc, char** argv) {
    check_prompt_1024();
    if (argc == 2 && std::string(argv[1]) == "--auto3-1024") return 0;
    check_auto_offload();
    check_long_refresh();
    if (argc != 2) return 2;
    const auto dir = std::filesystem::path(argv[1]) / ("auto-spec-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!std::filesystem::create_directories(dir)) return 2;
    check_work(dir);
    check_layout_margin(dir);
    check_mtp_widths(dir);
    check_band_probes(dir);
    const auto small = P::startup(3500,8192,-1,true), large = P::startup(20000,32768,-1,true);
    const auto offloaded = P::startup(7068,23107,-1,true);
    assert(offloaded.batch == 256 && offloaded.limit == 6);
    assert(P::startup(7068,23107).limit == 4);  // no block drafter
    assert(P::startup(16384,16384).limit == 8);
    assert(P::startup(12288,20480,3072,true).limit == 6);
    assert(P::startup(12288,20480,3072,true).reserve == 3072);
    assert(P::startup(24576,0,-1,true).limit == 4);
    assert(small.batch < large.batch && small.limit == 4 && large.limit == 8);
    assert(small.reserve > 0);
    assert(P::split_window(6,0.30) && P::split_window(8,0.60));
    assert(!P::split_window(4,0.30) && !P::split_window(8,0.95));
    using M = P::Memory;
    assert(P::limit(6, M{8000,2000}, M{2000,256}) == 6);
    assert(P::limit(6, M{8000,500}, M{2000,256}) == 4);
    assert(P::limit(8, M{8000,2000}, M{2000,256}) == 8);
    assert(P::limit(8, M{2600,2000}, M{2000,256}) == 4);
    assert(P::limit(8, M{8000,300}, M{2000,256}) == 2);
    assert(P::limit(8, M{1900,300}, M{2000,256}) == 1);
    P::Curve cold;
    for (int i=0; i<10; ++i) cold.add(4,3,14.);
    assert(cold.confidence(8)==0.);
    for (int i=0; i<4; ++i) cold.add(2,2,10.);
    assert(cold.confidence(8)>0. && cold.confidence(8)<0.5 && cold.confidence(2)==0.);
    // One fast 8-row sample cannot set its price. Previous answer
    // acceptance must not affect the price of a DFlash2 width.
    P::Curve measured_widths;
    measured_widths.rows[1]={12.4,1.57,13};
    measured_widths.rows[2]={13.3,2.43,7};
    measured_widths.rows[3]={15.9,2.0,25};
    measured_widths.rows[7]={5.,8.,1};
    auto prices=measured_widths.prices(.17,8);
    assert(prices[2]<1. && prices[3]>1. && prices[7]==0.);
    measured_widths.rows[3].tokens=4.;
    assert(measured_widths.prices(.17,8)==prices);
    assert(measured_widths.prices(.17,2)[1]==0.);
    for (auto& r : measured_widths.rows) r.ms*=2.;
    assert(measured_widths.prices(.17,8)==prices);
    measured_widths.rows[0]={25.,1.,3};
    assert(measured_widths.prices(.17,8)[0]==0.);
    measured_widths.rows[0].samples=4;
    auto priced_anchor=measured_widths.prices(.17,8);
    assert(priced_anchor[0]>1. && priced_anchor[2]==prices[2]);
    P::Curve f;
    f.bind(0.33);
    assert(f.slope(0.18,8)==0.18);
    for (int i=0; i<10; ++i)
        for (int t=1; t<=8; ++t) f.add(t, std::min(t,2), 10.+(t-1)*4.);
    assert(f.slope(0.18,8)>0.34 && f.serial_limit(8,12)==2);
    assert(f.serial_limit(8,64)==8);
    auto drift = f;
    for (int i=0; i<3; ++i) drift.add(1,1,100.);
    assert(drift.rows[7].samples==0);
    f.add(8,9,1.);
    assert(f.rows[7].samples==10);
    P p;
    assert(!p.open(dir, 57));
    auto next = [&]() { return p.choose(1024, true, true, true); };
    auto record = [&](double ms) { assert(p.observe(next(),112,ms,true,next().mode == P::Native ? 0 : 20)); };
    assert(next().mode == P::Native);
    assert(!p.observe(next(),31,2,true,0) && !p.observe(next(),112,100,false,0));
    record(1000);
    assert(next().mode == P::Mtp && !p.observe(next(),112,500,true,0));
    record(700);
    assert(next().mode == P::Dflash);
    assert(p.choose(1024,true,true,false).mode == P::Mtp);
    record(800);
    assert(next().mode == P::Mtp);
    assert(p.choose(1024,true,false,true).mode == P::Dflash);
    assert(p.choose(1024,true,false,false).mode == P::Native);
    assert(p.choose(2049,true,true,true).mode == P::Native);
    assert(p.choose(1024,false,true,true).mode == P::Native);
    p.record_cost({0,P::Native,""}, {50,40}, 1024, 1024);
    p.record_cost({0,P::Mtp,""}, {60,30}, 1024, 1500);
    p.record_cost({0,P::Dflash,""}, {120,100}, 1024, 1900);
    const P::Memory floor{2560,256};
    assert(p.need(0,P::Mtp,floor).ram==2570 && p.need(0,P::Mtp,floor).gpu==256);
    assert(p.need(0,P::Dflash,floor).ram==2630 && p.need(0,P::Dflash,floor).gpu==316);
    p.commit_curve({0,P::Dflash,""}, f);
    assert(p.fastest({0,P::Mtp,""},1024,10,true,true).mode==P::Native);
    assert(p.fastest({0,P::Native,""},1024,1000,true,true).mode==P::Mtp);
    assert(p.save());
    P reload;
    assert(reload.open(dir,57) && reload.choose(1024,true,true,true).mode==P::Mtp);
    assert(reload.need(0,P::Dflash,floor).ram==2630);
    auto loaded = reload.bucket(0).scores[P::Dflash].curve;
    assert(loaded.rows[7].samples==10 && loaded.slope(0.18,8)==f.slope(0.18,8));
    assert(!reload.bucket(0).scores[P::Mtp].curve.rows[7].samples);
    assert(!reload.bucket(1).scores[P::Dflash].curve.rows[7].samples);
    loaded.bind(.8);
    assert(!loaded.rows[7].samples && loaded.confidence(8)==0.);
    assert(reload.latency(next(),1024,101)==2200);
    const P::Choice measured{0,P::Native,"measured"}, probe{0,P::Mtp,"calibrate"};
    assert(P::layout(0,false,measured,probe,100,200)==1);
    assert(P::layout(1,true,measured,probe,100,200)==1);
    assert(P::layout(0,true,measured,probe,100,200)==0);
    assert(P::layout(1,false,measured,measured,100,200)==0);
    assert(P::layout(0,false,measured,measured,200,100)==1);
    const double inf = std::numeric_limits<double>::infinity();
    const auto pick = [&](int safe, bool force, bool risk, bool blocked, double fp, double hy) {
        return P::plan(131072,131201,safe,force,risk,blocked,false,fp,220000,hy);
    };
    assert(pick(131201,false,false,false,inf,inf).layout==P::Dense);
    assert(pick(131201,false,true,false,91000,inf).layout==P::Hybrid);
    assert(pick(131201,false,true,false,91000,92000).layout==P::Dense);
    assert(pick(131201,false,true,false,91000,87000).layout==P::Hybrid);
    assert(pick(131201,true,false,false,91000,inf).cut==131071);
    auto guarded = pick(118783,false,false,false,91000,inf);
    assert(guarded.layout==P::Hybrid && guarded.cut==118528);
    assert(pick(1024,false,false,false,91000,inf).layout==P::Basin);
    assert(pick(131201,false,true,true,91000,inf).layout==P::Basin);
    assert(reload.transfer(65536,true,true,true,reload).mode==P::Mtp);
    assert(reload.transfer(65536,true,false,true,reload).mode==P::Dflash ||
           reload.transfer(65536,true,false,true,reload).mode==P::Native);
    assert(reload.transfer(65536,true,false,false,reload).mode==P::Native);
    reload.reject(6,2700);
    assert(reload.save());
    P restored;
    assert(restored.open(dir,57) && restored.blocked(6,2800) && !restored.blocked(6,3000));
    assert(!restored.blocked(5,2700));
    P other;
    assert(!other.open(dir,58));
    for (int i=0;i<10;++i) record(700);
    assert(next().mode == P::Native);
    record(1000);
    assert(next().mode == P::Mtp);
    record(700);
    assert(next().mode == P::Dflash);
    record(300);
    assert(next().mode == P::Dflash);
    P tie;
    assert(tie.observe(tie.choose(1,true,true,false),112,1000,true,0));
    assert(tie.observe(tie.choose(1,true,true,false),112,980,true,12));
    assert(tie.choose(1,true,true,false).mode==P::Native);
    std::ofstream(dir/"spec-v4-57.txt") << "57 4 2";
    P partial;
    assert(!partial.open(dir,57) && partial.choose(1,true,true,true).mode==P::Native);
    std::filesystem::remove(dir/"spec-v4-57.txt");
    std::filesystem::remove(dir);
    return 0;
}
