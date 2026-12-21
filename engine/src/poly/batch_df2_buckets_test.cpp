// src/poly/batch_df2_buckets_test.cpp - Unit tests for fixed-graph {2,4,6,8} prefix bucketing & DFlash2 ladder.
#include "batch_df2_buckets.hpp"

#include <cstdio>

namespace {
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}
}  // namespace

int main() {
    using namespace strata::poly;
    using Mode = PolyBatchDf2Mode;
    check(parse_poly_batch_df2_mode(nullptr) == Mode::Auto && parse_poly_batch_df2_mode("auto") == Mode::Auto &&
              parse_poly_batch_df2_mode("1") == Mode::On && parse_poly_batch_df2_mode("") == Mode::Off &&
              parse_poly_batch_df2_mode("0") == Mode::Off && parse_poly_batch_df2_mode("10") == Mode::Off,
          "auto by default, explicit override, unknown values off");
    for (size_t n : {0, 1, 2, 3, 4, 5, 2, 1}) {
        check(!poly_batch_df2_use_slots(Mode::Off, n), "rollback disables every width");
        check(poly_batch_df2_use_slots(Mode::Auto, n) == (n == 2), "auto follows active pairs");
        check(poly_batch_df2_use_slots(Mode::On, n) == (n >= 2 && n <= 4), "explicit mode preserves 2-4");
    }
    check(poly_batch_df2_shape_supported(2, 256, 128, 30) &&
              poly_batch_df2_shape_supported(4, 12, 128, 30) &&
              !poly_batch_df2_shape_supported(1, 256, 128, 30) &&
              !poly_batch_df2_shape_supported(5, 256, 128, 30) &&
              !poly_batch_df2_shape_supported(2, 11, 128, 30) &&
              !poly_batch_df2_shape_supported(2, 256, 64, 30) &&
              !poly_batch_df2_shape_supported(2, 256, 128, 0), "slot and buffer limits");
    const auto wide = parse_poly_df2_buckets("7,7,7,7", true);
    for (int slots = 2; slots <= 4; ++slots) {
        int proposals = poly_df2_bucket_extra(wide, slots, 7, 7, 7, kPolyBatchDf2Rows);
        check((proposals + 1) * slots <= kPolyBatchDf2Rows, "verify rows include the anchor");
    }

    {
        const auto off = parse_poly_df2_buckets(nullptr, false);
        const auto off0 = parse_poly_df2_buckets("0", true);
        const auto off_word = parse_poly_df2_buckets("off", true);
        const auto def_auto = parse_poly_df2_buckets(nullptr, true);
        const auto def1 = parse_poly_df2_buckets("1", false);
        const auto csv = parse_poly_df2_buckets("3,3,2,2,2,2,1,1", false);
        check(!off.enabled && !off0.enabled && !off_word.enabled, "parse: off / 0 / nullptr(default_on=false)");
        check(def_auto.enabled && def1.enabled && csv.enabled, "parse: default_on / 1 / explicit CSV");
        check(poly_df2_bucket_extra(def_auto, 2, 7, 7, 99, 31) == 3 &&
                  poly_df2_bucket_extra(def_auto, 4, 7, 7, 99, 31) == 2 &&
                  poly_df2_bucket_extra(def_auto, 6, 7, 7, 99, 31) == 1 &&
                  poly_df2_bucket_extra(def_auto, 8, 7, 7, 99, 31) == 0,
              "default ladder picks uniform widths 3/2/1/0 for c=2/4/6/8");
        check(poly_df2_bucket_extra(csv, 6, 7, 7, 99, 31) == 2 &&
                  poly_df2_bucket_extra(csv, 8, 7, 7, 99, 31) == 1 &&
                  csv.max_width == 3,
              "explicit CSV overrides c=7..8 draft width");
        check(poly_df2_bucket_extra(csv, 8, 7, 7, 99, 16) == 1 &&
                  poly_df2_bucket_extra(def_auto, 4, 7, 7, 1, 31) == 1 &&
                  poly_df2_bucket_extra(csv, 8, 7, 7, 99, 8) == 0,
              "respects requested_cap and win_cap");
    }

    {
        check(poly_df2_prefix_bucket(1, 8, 2, 2) == 2 &&
                  poly_df2_prefix_bucket(3, 8, 3, 2) == 4 &&
                  poly_df2_prefix_bucket(3, 8, 4, 2) == 4 &&
                  poly_df2_prefix_bucket(5, 8, 5, 2) == 6 &&
                  poly_df2_prefix_bucket(5, 8, 6, 2) == 6 &&
                  poly_df2_prefix_bucket(7, 8, 7, 2) == 8 &&
                  poly_df2_prefix_bucket(7, 8, 8, 2) == 8 &&
                  poly_df2_prefix_bucket(7, 8, 1, 2) == 0 &&
                  poly_df2_prefix_bucket(5, 6, 4, 2) == 0 &&
                  poly_df2_prefix_bucket(5, 6, 2, 2) == 0 &&
                  poly_df2_prefix_bucket(2, 8, 2, 2) == 0,
              "prefix bucket pads <=1-slack prefixes to {2,4,6,8} and rejects >1-slot waste");
    }

    std::printf("%s\n", g_fail == 0 ? "batch_df2_buckets_test: all passed" : "batch_df2_buckets_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}
