#include "mtp_window.hpp"

using strata::poly::MtpWindow;

int main() {
    using strata::poly::copy_capacity;
    if (copy_capacity(4, 4, 256) != 3 || copy_capacity(4, 3, 256) != 2 ||
        copy_capacity(4, 2, 256) != 1 || copy_capacity(2, 4, 256) != 1 ||
        copy_capacity(4, 4, 1) != 1 || copy_capacity(4, 4, 0) || copy_capacity(4, 1, 256)) return 10;
    MtpWindow plan;
    float high[] = {0.99f, 0.99f, 0.99f}, low[] = {0.05f, 0.99f, 0.99f};
    plan.observe(2, 2, high, 900, true);
    plan.observe(2, 2, high, 0, false);
    if (plan.rate(2) || plan.probe(4) != 2 || plan.probe(1) != 1) return 1;
    for (int i = 0; i < 8; ++i) {
        int w = plan.probe(4);
        if (w < 1 || w > 4) return 2;
        plan.observe(w, w, high, 10 + 3 * w, false);
    }
    if (plan.probe(4) || !plan.start(false)) return 3;
    if (!plan.extend(2, high) || plan.extend(2, low)) return 4;
    if (!plan.extend(3, high) || plan.extend(3, low)) return 5;
    // Rejecting the first proposal gives no evidence about later ones.
    // Confidence at depth zero falls, while a known expensive extra row
    // must lose even with high confidence.
    for (int i = 0; i < 100; ++i) plan.observe(2, 1, high, 30, false);
    if (plan.start(false) || !plan.start(true)) return 6;
    if (plan.probe(2) != 1 || plan.probe(4) < 1) return 7;
    for (int i = 0; i < 50; ++i) plan.observe(3, 3, high, 100, false);
    if (plan.extend(2, high)) return 8;
    // With the same costs as in the initial example, a
    // repeated mismatch at depth two should stop further paid proposals.
    MtpWindow reject;
    for (int i = 0; i < 60; ++i) {
        reject.observe(2, 2, high, 16, false);
        reject.observe(3, 2, high, 19, false);
    }
    return reject.extend(2, high) ? 9 : 0;
}
