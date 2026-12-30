// R2 DSpark. One mapped engine, one greedy stream. The calling thread
// owns this state. Only update between windows after the worker has joined.
#pragma once
#include "dsv41_groups.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>

namespace strata::poly {
struct Ds41Schedule {
    static bool enabled() {
#ifdef STRATA_DS41_R2_CUDA
        static const bool on = Dsv41Groups::enabled("STRATA_POLY_DS41_SCHEDULE");
        return on;
#else
        return false;
#endif
    }
    static bool background() {
        static const bool on = enabled() && Dsv41Groups::enabled("STRATA_POLY_DS41_ASYNC_SEED");
        return on;
    }
    static bool adapt() {
#if defined(__linux__) && defined(STRATA_DS41_R2_CUDA)
        static const bool on = enabled() && Dsv41Groups::enabled("STRATA_POLY_DS41_ADAPT");
        return on;
#else
        return false;
#endif
    }
    static bool idle_only() {
        static const bool on = background() && Dsv41Groups::enabled("STRATA_POLY_DS41_SEED_IDLE");
        return on;
    }
    size_t reserve_bytes = 0;
    static constexpr size_t MiB = size_t(1)<<20;
    static constexpr size_t layers = 40;
    static constexpr size_t full_min = 3*layers; // one triple per layer
    bool planned = false, compact = false, down_only = false, seeded = false;
    bool direct = false;
    size_t draft_limit = 0;
    int cap = 5, max_moves = 8, rounds = 0, cooldown = 0;
    double stage = 0, copy = 0, stall = 0, coverage = 0;
    double tried[6]{}, passed[6]{}, fixed = 0, marginal = 0;
    void workspace(size_t available, size_t reserve) {
        if (planned) return;
        planned = true;
        reserve_bytes = reserve;
        const size_t floor = reserve+128*MiB;
        const size_t room = available>floor ? available-floor : 0;
        // Never shrink below the reserve. Keep the uncompressed draft
        // placement on tight cards. Only experts receive the difference.
        compact = room < 2*96*MiB && room >= 2*18*MiB;
        draft_limit = room-std::min(room/2,96*MiB);
        std::fprintf(stderr,"DS41_SCHED_WORK free=%zu reserve=%zu compact=%d draft_limit=%zu\n",
                     available,reserve,int(compact),draft_limit);
    }
    void configure(size_t room_slots,size_t base_slots) {
        down_only = room_slots < full_min;
        max_moves = int(std::min<size_t>(base_slots,8));
        cap = std::min(max_moves,5);
        std::fprintf(stderr,"DS41_SCHED_PLAN room_slots=%zu base=%zu down_only=%d cap=%d\n",
                     room_slots,base_slots,int(down_only),cap);
    }
    // Confidence determines the upper bound. Only shorten a costly tail
    // after observing actual proposals and verification timings. Never
    // increase width beyond the drafter's confidence or skip verification.
    int width(int proposed) const {
        if (proposed < 4 || rounds < 4 || marginal<=0) return proposed;
        int best = proposed;
        double best_rate = 0, expected = 1, full_rate = 0;
        for (int w=1;w<=proposed;++w) {
            if (w>1) {
                if (tried[w-1]<3) return proposed;
                expected+=(passed[w-1]+1.)/(tried[w-1]+2.);
            }
            if (w<3) continue;
            const double rate=expected/(fixed+w*marginal);
            if (rate>best_rate) {best_rate=rate;best=w;}
            full_rate=rate;
        }
        // Periodic full opportunities refresh censored tail positions.
        return (rounds%8 && best_rate>1.10*full_rate) ? best : proposed;
    }
    void observe(int width,int accepted,int before,double draft,double verify,
                 int routes,const Dsv41HybridStats& h) {
        ++rounds;
        for(int j=1;j<=5;++j) {
            tried[j]*=.95; passed[j]*=.95;
            if(j<width) {tried[j]+=1;passed[j]+=int(j<=accepted);}
        }
        const auto smooth = [&](double& v,double x) { v = v==0 ? x : .75*v+.25*x; };
        // CPU expert time is an upper bound on the scalable portion of
        // the round. Stage/copy may overlap CPU execution, so use observed
        // join stall rather than charging them all to elapsed time.
        const double scalable = std::min(verify,std::max(0.,h.cpu_ms));
        if (width>1) {
            smooth(fixed,draft+verify-scalable);
            smooth(marginal,scalable/width);
        }
        const int uploads=h.groups-h.hits;
        if (uploads>0) {
            smooth(stage,h.stage_ms/uploads);
            smooth(copy,h.h2d_ms/uploads);
        }
        smooth(coverage,double(h.joint_routes)/std::max(1,routes));
        smooth(stall,h.wait_ms/std::max(1.,h.cpu_ms));
        const int prev=cap;
        if (cooldown>0) --cooldown;
        else if (h.groups>0 && (stall>.08 || (uploads>0 && h.stage_ms>h.cpu_ms && stall>.04))) {
            cap=std::max(1,cap-1); cooldown=1;
        } else if (h.groups>0 && stall<.025 && h.h2d_ms+h.gpu_ms < .55*h.cpu_ms) {
            cap=std::min(max_moves,cap+1); cooldown=1;
        }
        // Never discard the resident cache on a noisy single observation.
        // Fall back to the priced down scheduler on sustained low use.
        if (seeded && rounds>=3) {
            // A hit on all three matrices saves CPU work even if this window
            // spent time waiting for the GPU. Still fall back on low coverage.
            static const bool prefer_resident =
                Dsv41Groups::enabled("STRATA_POLY_DS41_PREFER_RESIDENT");
            if (direct && (coverage<.04 || (!prefer_resident && stall>.18))) direct=false;
            else if (!direct && (coverage>.10 || rounds%8==0)) direct=true;
        }
        std::fprintf(stderr,"DS41_SCHED round=%d from=%d width=%d accepted=%d direct_next=%d "
                     "cap=%d next=%d stall=%.5f coverage=%.5f stage_ms=%.4f copy_ms=%.4f "
                     "fixed_ms=%.3f row_ms=%.3f\n",
                     rounds,before,width,accepted,int(direct),prev,cap,stall,coverage,stage,copy,fixed,marginal);
    }
};
inline thread_local Ds41Schedule ds41_sched;
} // namespace strata::poly
