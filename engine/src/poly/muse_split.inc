// Included in strata::poly only for CUDA + AVX-VNNI.
void muse_merge_rows(const float*,const float*,const uint32_t*,float*,float*,int,void*);
void muse_hot_down(const void*,const uint32_t*,const void*,float*,int,void*);

void MuseGlimmer::load_hot(int il, uint8_t* head) {
    constexpr int D=6656, N=19968, H=128, K=hot_rows/8, stride=D/256*136;
    auto& layer=hot_[il];
    auto& b=blocks_[il];
    auto upload_hot=[&](const void* data,size_t bytes) {
        void* p=dmalloc(bytes,"Muse hot FFN");
        ck(cudaMemcpy(p,data,bytes,cudaMemcpyHostToDevice),"Muse hot FFN upload");
        return p;
    };
    auto* w=head+D*H*2;
    auto* prior=reinterpret_cast<float*>(w+N*H*2)+H;
    std::vector<float> original(prior,prior+N);
    for (auto v:original) if (!(v>=0 && std::isfinite(v))) throw std::runtime_error("Invalid Muse activity");
    // Preserve both IQ4_XS weight scales and Q8_1 activation groups.
    auto& perm=layer.order;
    perm.resize(N);
    std::iota(perm.begin(),perm.end(),0);
    for (int i=0;i<N;i+=32)
        std::stable_sort(perm.begin()+i,perm.begin()+i+32,[&](int a,int b){return original[a]<original[b];});
    std::vector<uint8_t> old(w,w+N*H*2);
    std::vector<float> score(N/8);
    for (int j=0;j<N;j++) {
        std::memcpy(w+j*H*2,old.data()+perm[j]*H*2,H*2);
        prior[j]=original[perm[j]];
        score[j/8]+=prior[j];
    }
    std::vector<uint32_t> ids(N/8);
    std::iota(ids.begin(),ids.end(),0);
    std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return score[a]>score[b];});
    ids.resize(K);
    std::sort(ids.begin(),ids.end());
    std::vector<uint8_t> resident(N/8);
    layer.cpu_bits.assign(N/32,15);
    for (auto id:ids) {
        resident[id]=1;
        layer.cpu_bits[id/4]&=~(1<<(id%4));
    }
    layer.ids=static_cast<uint32_t*>(upload_hot(ids.data(),K*sizeof(uint32_t)));
    layer.resident=static_cast<uint8_t*>(upload_hot(resident.data(),resident.size()));
    std::vector<uint8_t> sorted(N*stride),compact(hot_rows*stride);
    auto reorder=[&](Dev mat,const char* name) {
        auto* src=gg_->data(*tensor(il,name));
        on_threads(N/64,[&](int r){
            for(int j=r*64;j<(r+1)*64;j++)
                std::memcpy(sorted.data()+j*stride,src+perm[j]*stride,stride);
            muse::pack(static_cast<muse::Tile*>(mat.p),sorted.data(),D,r*64,(r+1)*64);
        });
        for(int j=0;j<K;j++)
            std::memcpy(compact.data()+j*8*stride,sorted.data()+ids[j]*8*stride,8*stride);
        return upload_hot(compact.data(),compact.size());
    };
    layer.gate=reorder(b.ffn_gate,"ffn_gate.weight");
    layer.up=reorder(b.ffn_up,"ffn_up.weight");
    auto* down=static_cast<muse::Tile*>(b.ffn_down.p);
    std::vector<muse::HotDown> gpu(D*K);
    on_threads(D/8,[&](int row) {
        auto* tiles=down+row*(N/256);
        for(int g=0;g<N/32;g++){
            auto& codes=tiles[g/8].codes[g%8];
            uint8_t before[4][32];
            std::memcpy(before,codes,sizeof(before));
            for(int o=0;o<4;o++) for(int j=0;j<4;j++){
                int lo=perm[g*32+8*o+j]%32,hi=perm[g*32+8*o+j+4]%32;
                for(int lane=0;lane<8;lane++) {
                    auto nibble=[&](int k){return (before[(k%16)/4][4*lane+k%4]>>(4*(k/16)))&15;};
                    codes[o][4*lane+j]=uint8_t(nibble(lo)|(nibble(hi)<<4));
                }
            }
        }
        for(int i=0;i<K;i++){
            int g=ids[i]/4;
            auto& t=tiles[g/8];
            for(int l=0;l<8;l++){
                auto& dst=gpu[(row*8+l)*K+i];
                std::memcpy(&dst.q,t.codes[g%8][ids[i]%4]+4*l,4);
                dst.scale=t.base[l]*t.scale[g%8][l];
            }
        }
    });
    layer.down=upload_hot(gpu.data(),gpu.size()*sizeof(muse::HotDown));
    if(!check_split_) perm.clear();
}

void MuseGlimmer::split_project(const Block& b,int il,int n,bool masked) {
    constexpr int D=6656,N=19968;
    auto& layer=hot_[il];
    auto* x=static_cast<muse::Input*>(cpu_input_);
    const bool check=masked && check_split_ && !checked_split_;
    auto read=[&](void* dst,const void* src,size_t sz){
        ck(cudaMemcpyAsync(dst,src,sz,cudaMemcpyDeviceToHost,cs(st_)),"Muse split read");
        sync_st("Muse split inputs");
    };
    auto observe=[&](){
        ++parallel_calls_;
        auto status=cudaStreamQuery(cs(st_));
        if(status==cudaErrorNotReady) ++cpu_before_gpu_done_;
        else ck(status,"Muse split status");
    };
    if(!masked) kernels::native_quantize_q8_1(cur_,q8_,D,n,st_);
    read(cpu_q_,q8_,36*n*(D/32));
    const uint32_t* mask=pi_host_;
    int slot=-1;
    if (masked && !replay_order_.empty()) {
        slot=replay_order_[replay_step_/replay_windows]-'0';
        int win=int(replay_step_%replay_windows);
        if(slot==0) capture_ranks(il,win);
        else mask=replay_mask(slot-1,win,il);
    }
    if(masked) {
        if (gpu_mmvq_ && kernels::native_mmvq_multi_exact()) {
            muse::ffn_mmvq(int(b.ffn_gate.type),layer.gate,layer.up,q8_,gpu_codes_,
                           hot_g_,hot_u_,D,hot_rows,n,st_);
            if (profile_ffn_) gpu_calls_[b.ffn_gate.type]+=2;
        } else {
            kernels::native_mmvq(int(b.ffn_gate.type),layer.gate,q8_,hot_g_,D,hot_rows,n,st_);
            kernels::native_mmvq(int(b.ffn_up.type),layer.up,q8_,hot_u_,D,hot_rows,n,st_);
        }
    }
    muse::prepare(x,cpu_q_,n*(D/32));
    if(masked) observe();
    uint8_t live[N/32];
    uint16_t active[N/8];
    int count=0;
    for(int g=0;g<N/32;g++){
        live[g]=masked?layer.cpu_bits[g]:15;
        for(int o=0;o<4;o++) {
            if(masked && (mask[g]&(1u<<(8*o)))) live[g]&=~(1<<o);
            if(live[g]&(1<<o)) active[count++]=uint16_t(4*g+o);
        }
    }
    // Validate the effective CPU work independently of CUDA's skip counters.
    if (masked && pi_fixed_pct_[il] && N-hot_rows-8*count != 8*muse::fixed_prefix(78,pi_fixed_pct_[il],il))
        throw std::runtime_error("Muse live PI256 mask quota mismatch");
    if (slot>=0) {
        replay_skips_[slot]+=N-hot_rows-8*count;
        ++replay_calls_[slot];
        if(il==51) ++replay_step_;
    }
    const int ff=n*N;
    if(masked) std::fill_n(cpu_out_,2*ff,0.f);
    const int pieces=(count+1)/2;
    on_threads(2*pieces,[&](int task){
        const auto* w=static_cast<const muse::Tile*>((task<pieces?b.ffn_gate:b.ffn_up).p);
        float* dst=cpu_out_+(task<pieces?0:ff);
        int start=2*(task%pieces);
        for(int i=start;i<std::min(start+2,count);i++) {
            int j=active[i]*8;
            muse::mul(w,x,dst,D,N,n,j,j+8);
        }
    });
    h2d(g_,cpu_out_,ff*sizeof(float));
    h2d(u_,cpu_out_+ff,ff*sizeof(float));
    if(masked) muse_merge_rows(hot_g_,hot_u_,layer.ids,g_,u_,hot_rows,st_);

    // Compare with unmodified GGUF and the original dense CPU kernel, using
    // the same retained neurons. Do this once, during warm-up only.
    auto validate=[&](const char* name,const float* actual,bool down){
        int in=down?N:D,out=down?D:N;
        std::vector<float> ref(n*out),got(n*out);
        read(got.data(),actual,n*out*sizeof(float));
        std::vector<muse::Tile> raw((N/256)*(D/8));
        muse::pack(raw.data(),gg_->data(*tensor(il,name)),in,0,out);
        if(down) {
            std::vector<uint8_t> original(n*(N/32)*36);
            for(int i=0;i<n*(N/32);i++) {
                auto* dst=original.data()+36*i;
                auto* src=cpu_q_+36*i;
                std::memcpy(dst,src,4);
                for(int k=0;k<32;k++) dst[4+layer.order[32*(i%(N/32))+k]%32]=src[4+k];
            }
            muse::prepare(x,original.data(),n*(N/32));
        }
        muse::mul(raw.data(),x,ref.data(),in,out,n,0,out);
        double err=0,energy=0;
        for(int t=0;t<n;t++) for(int j=0;j<out;j++){
            bool skip=!down && ((pi_host_[j/32]>>(j%32))&1u);
            double v=skip?0:ref[t*out+(down?j:layer.order[j])];
            double diff=got[t*out+j]-v;
            if(skip && diff!=0) throw std::runtime_error("Nonzero skipped neuron");
            energy+=v*v;
            err+=diff*diff;
        }
        double rel=std::sqrt(err/energy);
        std::fprintf(stderr,"Muse split check %d %s rel=%.9g\n",il,name,rel);
        if(!(rel<1e-4)) throw std::runtime_error("Muse split reference mismatch");
    };
    if(check) {validate("ffn_gate.weight",g_,false);validate("ffn_up.weight",u_,false);}
    kernels::native_swiglu_quantize_q8_1(g_,u_,q8_,N,n,st_);
    read(cpu_q_,q8_,36*n*(N/32));
    if(masked) muse_hot_down(layer.down,layer.ids,q8_,hot_y_,hot_rows/8,st_);
    muse::prepare_down(x,cpu_q_,live,N/32,n);
    if(masked) observe();
    on_threads(D/16,[&](int r){
        muse::mul_down(static_cast<const muse::Tile*>(b.ffn_down.p),x,live,cpu_out_,N,D,n,16*r,16*r+16);
    });
    h2d(fo_,cpu_out_,n*D*sizeof(float));
    if(masked) axpy(hot_y_,1.f,fo_,n*D,true,st_);
    if(check) {validate("ffn_down.weight",fo_,true);checked_split_=true;}
}
