// Offline PI256 diagnostic. One capture of 12 windows followed by four
// FORCE8 replays of the same 96 tokens, in the specified order.
void MuseGlimmer::plan_replay(const char* order) {
    if (!split_requested() || !cpu_ffn_ || check_split_)
        throw std::runtime_error("Mask replay requires Muse CPU/GPU split");
    replay_order_=order;
    if (replay_order_.empty() || replay_order_.size()%5) throw std::runtime_error("Bad replay length");
    for (size_t i=0;i<replay_order_.size();i+=5) {
        auto row=replay_order_.substr(i,5);
        std::sort(row.begin()+1,row.end());
        if(row!="01234") throw std::runtime_error("Bad replay order");
    }
    replay_bank_.resize(4*replay_windows*52*624);
}

// PI256 has already sorted all 32 octets within each 256-channel tile.
// Skip the weakest CPU octets, balancing rounding across adjacent tiles.
// Carry any shortfall from tiles with too many GPU rows into other tiles.
void MuseGlimmer::capture_ranks(int il,int window) {
    constexpr int pct[]={10,25,40,50};
    auto* ranks=reinterpret_cast<const uint8_t*>(pi_host_);
    auto& layer=hot_[il];
    uint8_t cold[78][32],sizes[78]={},take[78]={};
    for(int tile=0;tile<78;tile++) {
        uint32_t seen=0;
        for(int i=0;i<32;i++) {
            int id=ranks[tile*32+i];
            if(id>=32 || (seen&(1u<<id))) throw std::runtime_error("Invalid PI256 ranks");
            seen|=1u<<id;
            int o=tile*32+id;
            if(layer.cpu_bits[o/4]&(1<<(o%4))) cold[tile][sizes[tile]++]=uint8_t(id);
        }
    }
    // Nested, with the same nearest-integer phase for all four budgets.
    int phase=(window*52+il)%5*20+10;
    int used=0;
    for (int k=0;k<4;k++) {
        auto* bits=replay_mask(k,window,il);
        std::fill_n(bits,624,0u);
        auto quota=[&](int t){return (32*t*pct[k]+phase)/100;};
        auto add=[&](int t,int n){
            int count=std::min(n,int(sizes[t])-int(take[t]));
            take[t]+=uint8_t(count);
            used+=count;
        };
        for(int t=0;t<78;t++) add(t,std::max(0,quota(t+1)-quota(t)-int(take[t])));
        if (used>quota(78)) throw std::runtime_error("Nested mask quota exceeded");
        while(used<quota(78)) {
            int prev=used;
            for (int t=0;t<78 && used<quota(78);t++) add(t,1);
            if(prev==used) throw std::runtime_error("Insufficient CPU rows");
        }
        for(int t=0;t<78;t++) for(int i=0;i<take[t];i++){
            int o=t*32+cold[t][i];
            bits[o/4]|=255u<<(8*(o%4));
        }
    }
    std::fill_n(pi_host_,624,0u); // Capture uses every row, including all GPU rows.
}
