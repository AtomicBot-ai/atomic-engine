#pragma once

#include <algorithm>
#include <stdexcept>
#include <string_view>

namespace strata::poly {
struct Ds41TurnOptions {
    const char* profile = nullptr;
    const char* net = nullptr;
    bool snapshot = false, adapt = false, physical = false, baseline = false;

    // Supplying only model paths selects Auto. Diagnostic switches preserve
    // individual experiments and --baseline replays the original R2 policy.
    bool automatic() const { return !(baseline || physical || snapshot || adapt); }
    bool last_checkpoint() const { return automatic() || snapshot; }

    static Ds41TurnOptions parse(int n, const char* const* args) {
        Ds41TurnOptions opt;
        auto flag = [](std::string_view s) { return s.substr(0, 2) == "--"; };
        for (int i = 0; i < n; ++i) {
            const std::string_view arg(args[i]);
            if (i == 0 && !arg.empty() && !flag(arg)) opt.profile = args[i];
            else if (arg == "--baseline" && !opt.baseline) opt.baseline = true;
            else if (arg == "--snapshot-last" && !opt.snapshot) opt.snapshot = true;
            else if (arg == "--physical-workers" && !opt.physical) opt.physical = true;
            else if (arg == "--turn-profile" && !opt.adapt) opt.adapt = true;
            else if (arg == "--turn-net" && !opt.adapt && i+1 < n &&
                     *args[i+1] && !flag(args[i+1])) {
                opt.net = args[++i];
                opt.adapt = true;
            } else throw std::invalid_argument("invalid, missing or duplicate 1214 option");
        }
        if (opt.baseline && (opt.snapshot || opt.adapt || opt.physical))
            throw std::invalid_argument("1214 baseline excludes turn options");
        if (opt.adapt && !opt.profile)
            throw std::invalid_argument("adaptive 1214 requires an expert frequency profile");
        return opt;
    }

    int workers(int logical, int cores, int hardware) const {
        // Preserve the measured pool size where it fits. The physical core
        // option leaves a core for the host and never changes CPU affinity.
        int limit = hardware > 0 ? std::min(hardware, 64) : 64;
        if (logical > 0) limit = std::min(limit, logical);
        if ((physical || automatic()) && cores > 0)
            limit = std::min(limit, std::max(1, cores - 1));
        return physical && cores > 0 ? limit : std::min(limit, 20);
    }
};
}  // namespace strata::poly
