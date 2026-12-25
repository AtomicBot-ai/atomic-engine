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
    // Compare hypothetical swaps against exactly the same resident set.
    // Keep expert IDs, because slot contents can change before the next turn.
    struct Shadow {
        std::vector<std::pair<size_t,size_t>> swaps;
        int64_t gain(const std::vector<unsigned>& demand) const {
            int64_t hits = 0;
            for (const auto& pair : swaps)
                hits += int64_t(demand[pair.first]) - int64_t(demand[pair.second]);
            return hits;
        }
    } frequency_, learned_;
    bool automatic_ = false, use_net_ = false, have_result_ = false;
    int64_t freq_gain_ = 0, net_gain_ = 0;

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
    bool using_net() const { return use_net_; }
    bool compared() const { return have_result_; }
    const char* policy() const { return use_net_ ? "net" : freq_gain_ < 0 ? "hold" : "frequency"; }
    int64_t frequency_gain() const { return freq_gain_; }
    int64_t network_gain() const { return net_gain_; }
    void load_net(const char* path, bool automatic = false) {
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
        automatic_ = automatic;
        use_net_ = !automatic;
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
    std::vector<Move> finish(unsigned request, const std::vector<size_t>& slots, size_t limit) {
        if (!request || request!=turn_ || request==committed_) return {};
        // Only the immediately following, complete request is evidence.
        // On ties and after cancellation the inexpensive rule takes priority.
        if (automatic_) {
            have_result_ = committed_ && request == committed_ + 1;
            freq_gain_ = have_result_ ? frequency_.gain(pending_) : 0;
            net_gain_ = have_result_ ? learned_.gain(pending_) : 0;
            use_net_ = net_gain_ > std::max<int64_t>(0, freq_gain_);
        }
        committed_=request;
        std::vector<bool> live(prior_.size());
        for (auto id : slots) live.at(id)=true;
        for (size_t i=0;i<prior_.size();++i) {
            history_[i]=history_[i]*.5f+pending_[i];
            if (!net_.empty() && (live[i] || pending_[i])) value_[i]=estimate(i);
        }
        auto rank = [&](bool network, Shadow& shadow) {
            std::vector<Move> moves;
            std::vector<size_t> victims, candidates;
            for (size_t i=0;i<slots.size();++i) victims.push_back(i);
            for (size_t i=0;i<prior_.size();++i)
                if (!live[i] && pending_[i]>=(network?1u:2u)) candidates.push_back(i);
            const auto score=[&](size_t i){return network?value_[i]:prior_[i]+history_[i];};
            std::stable_sort(victims.begin(),victims.end(),[&](size_t a,size_t b){
                return score(slots[a])<score(slots[b]);
            });
            std::stable_sort(candidates.begin(),candidates.end(),[&](size_t a,size_t b){
                return score(a)>score(b);
            });
            shadow.swaps.clear();
            for (size_t i=0;i<std::min({limit,candidates.size(),victims.size()});++i) {
                const size_t v=victims[i], id=candidates[i];
                if (score(id)<score(slots[v])+(network?net_[0]:1.f)) break;
                moves.push_back({v,id});
                if (automatic_) shadow.swaps.emplace_back(id, slots[v]);
            }
            return moves;
        };
        if (!automatic_) return rank(use_net_, learned_);
        auto freq = rank(false, frequency_);
        auto net = rank(true, learned_);
        if (use_net_) return net;
        if (freq_gain_ < 0) return {};  // Neither proposal helped. Leave the cache alone.
        return freq;
    }
};
}
