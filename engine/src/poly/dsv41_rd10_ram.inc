// Opt-in Windows measurement only. Single controller, one request per process.
// IDs are layer*384+expert. No addresses, no modifications to the eviction policy.
#ifdef STRATA_DS41_WIN_AHEAD
struct Rd10Ram {
    struct Victim { int id,tier,pre; };
    std::vector<Victim> pending;
    int serial=0;
    bool seen[40]{};
    bool returning=false;
    IO_COUNTERS io{};
    std::chrono::steady_clock::time_point started;
    FILE* f=nullptr;
    unsigned request=0;
    bool limited=false;
    static Rd10Ram* get() {
        static const bool on=Dsv41Groups::enabled("STRATA_POLY_DS41_RD10_RAM");
        if(!on) return nullptr;
        static thread_local Rd10Ram instance;
        static const bool persistent=Dsv41Groups::enabled("STRATA_POLY_DS41_LONG") && Dsv41Groups::enabled("STRATA_POLY_DS41_PERSIST");
        if(persistent && Dsv41Memory::active) {
            unsigned next=Dsv41Memory::active->request;
            if(instance.request!=next) {
                instance.request=next;instance.serial=0;instance.limited=false;
                std::fprintf(instance.f,"R\t%u\n",next);
            }
            if(instance.limited)return nullptr;
            if(instance.serial>=512 || std::ftell(instance.f)>14*1024*1024) {
                instance.limited=true;
                std::fprintf(stderr,"RD11_RAM_LIMIT req=%u\n",next);
                return nullptr;
            }
        }
        return &instance;
    }
    Rd10Ram() {
        f=std::fopen("rd10-ram.tsv","wb");
        if(!f) throw std::runtime_error("RD10 open");
        std::setvbuf(f,nullptr,_IOFBF,65536);
        std::fprintf(f,"version\t1\t%zu\n",page_bytes());
        pending.reserve(40*384);
    }
    ~Rd10Ram(){ if(f && std::fclose(f)) std::fprintf(stderr,"RD10_RAM_ERROR\n"); }
    // Count interior pages of every span. Shared boundary pages are excluded.
    static int ws(const Layer& L,int e,bool resident) {
        PSAPI_WORKING_SET_EX_INFORMATION buf[256];
        unsigned count=0;
        auto consume=[&](size_t k) {
            if(!resident) {count+=(unsigned)k;return;}
            if(!QueryWorkingSetEx(GetCurrentProcess(),buf,(DWORD)(k*sizeof(buf[0]))))
                throw std::runtime_error("RD10 QueryWorkingSetEx");
            for(size_t j=0;j<k;++j) count+=unsigned(buf[j].VirtualAttributes.Valid);
        };
        const size_t page=page_bytes();
        expert_bytes(L,e,e+1,[&](const uint8_t* p,size_t bytes) {
            const uintptr_t a=(uintptr_t(p)+page-1)/page, b=(uintptr_t(p)+bytes)/page;
            if(!resident) { if(b>a)count+=unsigned(b-a);return; }
            size_t k=0;
            for(uintptr_t i=a;i<b;++i) {
                buf[k]={};buf[k++].VirtualAddress=reinterpret_cast<void*>(i*page);
                if(k==256){consume(k);k=0;}
            }
            if(k)consume(k);
        });
        return int(count);
    }
    void start_trim(const Dsv41Memory& mem, bool hot, uint64_t target, bool ranked,
                    const std::vector<uint8_t>& keep) {
        if(++serial>512 || keep.size()<40*384 || !pending.empty())throw std::logic_error("RD10 trim bounds");
        std::fprintf(f,"T\t%d\t%d\t%llu\t%d\t%llu\t%d\t",serial,mem.phase,
                     (unsigned long long)mem.stats.calls,int(hot),(unsigned long long)target,int(ranked));
        for(size_t i=0;i<40*384;i+=4)
            std::fputc("0123456789abcdef"[keep[i]+2*keep[i+1]+4*keep[i+2]+8*keep[i+3]],f);
        std::fputc('\n',f);
    }
    void before(const Layer& L,int id,int tier) {
        pending.push_back({id,tier,ws(L,id%384,true)});
    }
    void finish_trim(const std::vector<Layer>& layers) {
        for(auto& d:pending) {
            const Layer& L=layers[d.id/384];const int e=d.id%384;
            std::fprintf(f,"D\t%d\t%d\t%d\t%d\t%d\t%d\n",serial,d.id,d.tier,ws(L,e,false),d.pre,ws(L,e,true));
        }
        pending.clear();
        if(std::fflush(f) || std::ftell(f)>16*1024*1024)throw std::runtime_error("RD10 trace bounds");
    }
    void layer(const Dsv41Memory& mem,const Layer& L,int il,const int32_t* ids,int count) {
        bool hit[384]{};
        if(!seen[il]) {
            seen[il]=true;
            std::fprintf(f,"M\t%d\t%zu\t%zu\t%zu\n",il,L.gu_stride,L.gu_stride==L.gu_bytes?L.u_stride:size_t(0),L.d_bytes);
        }
        auto calls=(unsigned long long) mem.stats.calls;
        std::fprintf(f,"G\t%d\t%llu\t%d",mem.phase,calls,il);
        returning=false;
        for(int i=0;i<count;++i) {
            int e=ids[i];if(e<0||e>=384)throw std::logic_error("RD10 expert id");
            if(hit[e])continue;
            hit[e]=true;
            const auto it=mem.state.find(L.exp_gate+size_t(e)*L.gu_stride);
            const bool ret=it!=mem.state.end() && it->second.dropped>=0;
            if(ret)std::fprintf(f,"\t%d:%d",e,ws(L,e,true));
            else std::fprintf(f,"\t%d",e);
            returning|=ret;
        }
        std::fputc('\n',f);
        if(returning) {
            if(!GetProcessIoCounters(GetCurrentProcess(),&io))throw std::runtime_error("RD10 IO");
            started=std::chrono::steady_clock::now();
        }
    }
    void after() {
        if(!returning)return;
        auto dt=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-started).count();
        IO_COUNTERS now{};
        if(!GetProcessIoCounters(GetCurrentProcess(),&now))throw std::runtime_error("RD10 IO");
        std::fprintf(f,"U\t%.3f\t%llu\n",dt,(unsigned long long)(now.ReadTransferCount-io.ReadTransferCount));
        returning=false;
    }
};
#endif
