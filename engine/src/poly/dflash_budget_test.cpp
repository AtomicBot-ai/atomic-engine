#include "dflash_budget.hpp"
int main() {
    using strata::poly::DFlashBudget;
    using strata::poly::dflash_window_limit;
    if (dflash_window_limit(0, true, true, 1024) != 8 ||
        dflash_window_limit(0, true, false, 1024) != 4 ||
        dflash_window_limit(0, false, true, 1024) != 4 ||
        dflash_window_limit(0, true, true, 3) != 3 ||
        dflash_window_limit(4, true, true, 1024) != 4 ||
        dflash_window_limit(8, true, false, 4) != 8) return 20;
    DFlashBudget b;
    float high[7] = {1, 1, 1, 1, 1, 1, 1}, low[7] = {1, .01f, .01f, .01f, .01f, .01f, .01f};
    int32_t ids[7] = {1, 2, 3, 4, 5, 6, 7};
    if (b.generate(7) != 7 || b.plan(high, 7, 7, 0).neural != 7) return 1;
    if (b.plan(low, 7, 7, 0).neural != 1 || !b.plan(low, 7, 1, 4).extra) return 2;
    b.observe(7, 7, 1, 1000, true);
    if (b.plan(high, 7, 7, 0).neural != 7) return 3;
    b.observe(7, 1, 1, 4, false);
    b.observe(7, 7, 1, 1000, false);
    if (b.plan(high, 7, 7, 0).neural == 7) return 4;
    DFlashBudget c;
    for (int i = 0; i < 11; ++i) {
        c.remember(ids, high, 7);
        c.emitted(1);
        c.emitted(42);
    }
    if (c.generate(7) >= 7 || c.generate(1) != 1) return 5;
    c.remember(ids, high, 7);
    if (c.generate(7) != 7) return 6;
    for (int i = 0; i < 50; ++i)
        c.copied(6, 0);
    if (c.plan(low, 7, 1, 6).extra) return 7;
    // A plausible sibling beats a one-token linear plan. Repeated misses
    // and expensive verification must eventually suppress that fork.
    strata::poly::DFlashTree tree;
    tree.n = 3;
    tree.token[1] = 1;
    tree.token[2] = 42;
    tree.depth[1] = tree.depth[2] = 1;
    tree.reach[1] = .52f;
    tree.reach[2] = .46f;
    float uncertain[2] = {.52f, .1f};
    DFlashBudget adaptive;
    if (adaptive.tree_width(tree, uncertain, ids, 2, 1) != 3) return 8;
    adaptive.observed_tree(2, 2, 1, 1, 1000, true);
    if (adaptive.tree_width(tree, uncertain, ids, 2, 1) != 3) return 9;
    for (int i = 0; i < 10; ++i) adaptive.observed_tree(2, 2, 0, 1, 22, false);
    if (adaptive.tree_width(tree, uncertain, ids, 2, 1)) return 10;
    DFlashBudget certain;
    if (certain.tree_width(tree, high, ids, 2, 2)) return 11;
    DFlashBudget trimmed;
    for (int i = 0; i < 10; ++i) {
        trimmed.remember(ids, high, 7);
        trimmed.emitted(1);
        trimmed.emitted(i % 2 ? 42 : 2);
        if (!(i % 2)) trimmed.emitted(42);
    }
    if (trimmed.generate(1, true) != 1 || trimmed.generate(7, true) < trimmed.generate(7)) return 12;
    return 0;
}
