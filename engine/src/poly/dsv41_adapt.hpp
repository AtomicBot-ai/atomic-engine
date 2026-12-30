#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <fstream>
#include <stdexcept>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly {
// The caller records a gate once per verification group, independent of
// which processor served it. Only a completed turn can update the ranking.
class Ds41TurnProfile {
    std::vector<float> prior_, history_;
    std::vector<unsigned> pending_;
    unsigned turn_ = 0, committed_ = 0;
    // Optional shared MLP: predict demand in the next reply in CPU group
    // equivalents per window. The fitted table is indexed by layer/expert.
    static constexpr size_t N=40*384, F=9, H=12;
    std::vector<float> net_, value_;
    std::vector<unsigned> routes_;
    unsigned windows_=0;
    float estimate(size_t i) const {
        const float k=static_cast<float>(std::max(1u,windows_));
        const float g=static_cast<float>(pending_[i]);
        const float x[F]={std::log1p(g),g/k,routes_[i]/k,
            std::log1p(history_[i]-g),std::log1p(prior_[i]),
            std::log1p(100.f*net_[42+i]),std::log1p(100.f*net_[42+N+i]),
            float(i/384)/39.f,std::log1p(k)};
        const auto w=net_.data()+42+2*N;
        float z=w[H*(F+2)];
        for (size_t j=0;j<H;++j) {
            float v=w[F*H+j];
            for (size_t t=0;t<F;++t) v+=w[t*H+j]*x[t];
            z+=w[(F+1)*H+j]*std::max(0.f,v);
        }
        return net_[1]*net_[2+i/384]*std::exp(std::clamp(z,-14.f,2.f));
    }
public:
    void load_net(const char* path) {
        if (prior_.size()!=N || turn_) throw std::invalid_argument("DS41 turn net layout");
        std::ifstream in(path,std::ios::binary);
        char magic[8]{};
        std::vector<float> raw(42+2*N+H*(F+2)+1);
        if (!in.read(magic,8) || std::string(magic,8)!="D41TN001" ||
            !in.read(reinterpret_cast<char*>(raw.data()),raw.size()*sizeof(float)) ||
            in.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("DS41 turn net file");
        for (size_t i=0;i<raw.size();++i)
            if (!std::isfinite(raw[i]) || std::abs(raw[i])>100000.f ||
                (i<42+2*N && raw[i]<0.f) || (i>0 && i<42 && !raw[i]))
                throw std::runtime_error("DS41 turn net values");
        net_=std::move(raw);
        routes_.resize(N);
        value_.resize(N);
        std::fprintf(stderr,"DS41_TURN_NET features=9 hidden=12 swap_us=%.2f horizon=%.2f\n",net_[0],net_[1]);
    }
    struct Move { size_t slot, id; };
    explicit Ds41TurnProfile(const std::vector<uint32_t>& counts)
        : prior_(counts.size()), history_(counts.size()), pending_(counts.size()) {
        uint32_t peak=1;
        for (auto v:counts) peak=std::max(peak,v);
        for (size_t i=0;i<counts.size();++i) prior_[i]=8.f*counts[i]/peak;
    }
    void observe(unsigned request, size_t id, unsigned uses=1, bool first_layer_group=false) {
        if (request!=turn_) {
            // An uncommitted (e.g. cancelled) request leaves no history.
            std::fill(pending_.begin(),pending_.end(),0);
            turn_=request;
            windows_=0;
            std::fill(routes_.begin(),routes_.end(),0);
        }
        ++pending_.at(id);
        if (!net_.empty()) {
            routes_[id]+=uses;
            if (first_layer_group && id<384) ++windows_;
        }
    }
    // Prompt-only mode never calls observe() or commits turn history. Rank by
    // routed rows, breaking ties with the immutable preload prior.
    void prompt_use(unsigned request, size_t id, unsigned uses) {
        if (turn_!=request) {
            std::fill(pending_.begin(),pending_.end(),0);
            turn_=request;
        }
        pending_.at(id)+=uses;
    }
    std::vector<Move> prompt_plan(unsigned request, const std::vector<size_t>& slots, size_t fixed = 0) const {
        std::vector<Move> moves;
        if (!request || turn_!=request) return moves;
        std::vector<bool> live(prior_.size());
        std::vector<size_t> victims, candidates;
        for (size_t j=0;j<slots.size();++j) {
            live.at(slots[j])=true;
            // Keep the fixed prefix live so it cannot become a candidate.
            if (j >= fixed && !pending_[slots[j]]) victims.push_back(j);
        }
        for (size_t id=0;id<live.size();++id)
            if (!live[id] && pending_[id]>=2) candidates.push_back(id);
        std::stable_sort(victims.begin(),victims.end(),[&](size_t a,size_t b){
            return prior_[slots[a]]<prior_[slots[b]];
        });
        std::stable_sort(candidates.begin(),candidates.end(),[&](size_t a,size_t b){
            return pending_[a]!=pending_[b] ? pending_[a]>pending_[b] : prior_[a]>prior_[b];
        });
        const size_t count=std::min({slots.size()/4,size_t(512),victims.size(),candidates.size()});
        for (size_t j=0;j<count;++j) moves.push_back({victims[j],candidates[j]});
        return moves;
    }
    std::vector<Move> finish(unsigned request, const std::vector<size_t>& slots, size_t limit,
                             bool steady = false, size_t fixed = 0) {
        std::vector<Move> moves;
        if (!request || request!=turn_ || request==committed_) return moves;
        committed_=request;
        std::vector<bool> live(prior_.size());
        std::vector<size_t> victims, candidates;
        for (size_t i=0;i<slots.size();++i) {
            live.at(slots[i])=true;
            if (i >= fixed) victims.push_back(i);
        }
        for (size_t i=0;i<prior_.size();++i) {
            // Balance recent turns so one long answer cannot immediately
            // evict most of the previous topic. Keep learned inputs unchanged.
            const float decay = steady && net_.empty() ? .875f : .5f;
            history_[i]=history_[i]*decay+pending_[i];
            if (!net_.empty() && (live[i] || pending_[i])) value_[i]=estimate(i);
            if (!live[i] && pending_[i]>=(net_.empty()?2u:1u)) candidates.push_back(i);
        }
        const auto score=[&](size_t i){return net_.empty()?prior_[i]+history_[i]:value_[i];};
        std::stable_sort(victims.begin(),victims.end(),[&](size_t a,size_t b){
            return score(slots[a])<score(slots[b]);
        });
        std::stable_sort(candidates.begin(),candidates.end(),[&](size_t a,size_t b){
            return score(a)>score(b);
        });
        for (size_t i=0;i<std::min({limit,candidates.size(),victims.size()});++i) {
            const size_t v=victims[i], id=candidates[i];
            if (score(id)<score(slots[v])+(net_.empty()?1.f:net_[0])) break;
            moves.push_back({v,id});
        }
        return moves;
    }
};
}
