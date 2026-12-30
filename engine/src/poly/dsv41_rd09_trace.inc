// Diagnostic groups for a single uncached request, emitted after decode.
// Slot replacement is measured at assignment. A join wait is a layer-wide
// quantity, reported ONCE, never charged to each overlapping upload.
    const bool rd_trace_ = Dsv41Groups::enabled("STRATA_POLY_DS41_RD09_TRACE");
    struct Record {
        int window, id, rows, uses, last, prev;
        float mean, maximum;
        int gpu=0, gu=0, gh=0, dh=0, gs=-1, ds=-1, gv=-1, dv=-1, gb=0, db=0;
        size_t gu_bytes=0, down_bytes=0;
        double score=0, wait_us=0, prob=0;
    };
    std::vector<Record> rd_records_;
    std::unordered_map<int,std::pair<int,int>> rd_history_;
    size_t rd_start_=0;
    int rd_window_=0;
    int rd_id(const uint8_t* key) const {return key ? calibration_ids_.at(key) : -1;}
    void rd_begin(bool begin) {
        if (begin) ++rd_window_;
        if (rd_records_.size()>40u*36u*384u) throw std::logic_error("RD09 single request bound");
        rd_start_=rd_records_.size();
        const auto& b=batch_;
        for (int u=0;u<b.groups;++u) {
            const int a=b.starts[u], stop=b.starts[u+1], uses=stop-a;
            const int id=rd_id(b.jobs[b.by[a]].gate);
            auto& prev=rd_history_[id];
            int last=0;
            float total=0, top=0;
            for (int j=a;j<stop;++j) {
                const auto& e=b.jobs[b.by[j]];
                last=std::max(last,e.row);
                total+=e.weight;top=std::max(top,e.weight);
            }
            Record r{rd_window_,id,b.rows,uses,last,prev.first==rd_window_-1?prev.second:0,total/uses,top};
            r.gu_bytes=2*b.gate_bytes;r.down_bytes=b.down_bytes;
            rd_records_.push_back(r);
            prev={rd_window_,uses};
        }
    }
    void rd_down(const Candidate& a,int slot) {
        Record& r=rd_records_[rd_start_+a.group];
        r.gpu=count_+1;r.dh=a.slot>=0;r.ds=slot;
        r.dv=r.dh ? -1 : rd_id(slots_[slot].key);
        r.db=int(std::count_if(slots_.begin(),slots_.end(),[](const Slot& s){return s.busy;}));
    }
    void rd_gu(const Candidate& a,int slot,bool hit) {
        Record& r=rd_records_[rd_start_+a.group];
        r.gu=1;r.gh=hit;r.gs=slot;
        r.gv=hit ? -1 : rd_id(resident_.at(slot).gate);
        r.gb=int(std::count_if(resident_.begin(),resident_.end(),[](const Resident& s){return s.busy;}));
    }
    void rd_save() const noexcept {
        if(!rd_trace_)return;
        auto* f=std::fopen("rd09.tsv","wb");
        if(!f){std::fprintf(stderr,"RD09_TRACE_WRITE_ERROR\n");return;}
        std::fputs("request\twindow\tlayer\texpert_id\trows\tuses\tlast_row\tprevious_uses\tmean_weight\tmax_weight\tgpu_selected\tgu_selected\tgu_hit\tdown_hit\tgu_fill\tdown_fill\tgu_slot\tdown_slot\tgu_victim\tdown_victim\tgu_busy\tdown_busy\tgu_bytes\tdown_bytes\twait_us\tscore\tprob\n",f);
        for (auto& r:rd_records_) {
            std::fprintf(f,"1\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.8g\t%.8g\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%zu\t%zu\t%.3f\t%.8g\t%.8g\n",
              r.window,r.id/384,r.id%384,r.rows,r.uses,r.last,r.prev,r.mean,r.maximum,r.gpu,r.gu,r.gh,r.dh,
              r.gu&&!r.gh,r.gpu&&!r.dh,r.gs,r.ds,r.gv,r.dv,r.gb,r.db,r.gu_bytes,r.down_bytes,r.wait_us,r.score,r.prob);
        }
        if(std::fclose(f))std::fprintf(stderr,"RD09_TRACE_WRITE_ERROR\n");
    }
