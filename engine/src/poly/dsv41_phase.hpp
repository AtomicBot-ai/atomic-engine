#pragma once
#include <cstring>
#include <stdexcept>
namespace strata::poly {
struct Ds41Phase {
    enum class Mode { off, prefill, verify, both };
    static Mode parse(const char* mode, const char* head, const char* cap, bool cost) {
        const bool present=head && *head;
        if (cost) throw std::invalid_argument("DS41 MICRO_COST depends on the speculative suffix");
        if (!mode || !*mode) {
            if (!present) return Mode::off; // historical exact control
            mode="both";
        }
        if (!std::strcmp(mode,"off")) {
            if (present) throw std::invalid_argument("DS41 off requires no MICRO_HEAD");
            return Mode::off;
        }
        if (!present || !cap || !*cap)
            throw std::invalid_argument("DS41 active phase requires MICRO_HEAD and explicit MICRO_CAP");
        if (!std::strcmp(mode,"prefill")) return Mode::prefill;
        if (!std::strcmp(mode,"verify")) return Mode::verify;
        if (!std::strcmp(mode,"both")) return Mode::both;
        throw std::invalid_argument("DS41 unexpected MICRO_PHASE");
    }
    static bool active(Mode m, int phase) {
        if (m==Mode::off) return false;
        if (phase!=0 && phase!=1) throw std::logic_error("DS41 missing phase");
        return m==Mode::both || (phase==0 ? m==Mode::prefill : m==Mode::verify);
    }
    template<class Predictor>
    static unsigned mask(const Predictor& head,const float* x,int il,const int* ids,const float* w) {
        float sketch[256];
        Predictor::sketch(x,sketch);
        return head.omit(sketch,il,ids,w);
    }
};
}
