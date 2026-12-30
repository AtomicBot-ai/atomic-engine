#include "auto_prefill.hpp"

using namespace strata::poly::auto_prefill;

static_assert(shape("qwen4exp", 40, 2048, 256, 8, 512, 1024));
static_assert(shape("qwen35moe", 40, 2048, 256, 8, 512, 1024));
static_assert(shape("lfm2moe", 40, 2048, 64, 4, 1536, 1024));
static_assert(shape("lfm2moe", 40, 2048, 64, 4, 1536, 2048));
static_assert(!shape("clover_moe", 40, 2048, 256, 8, 512, 1024));
static_assert(!shape("qwen4exp", 40, 2048, 256, 8, 512, 2048));
static_assert(!shape("qwen35moe", 40, 2048, 256, 8, 1024, 1024));
static_assert(!shape("lfm2moe", 40, 2048, 256, 8, 512, 1024));

constexpr auto q4 = choose("qwen4exp", false, 1024);
constexpr auto q36 = choose("qwen35moe", false, 1024);
constexpr auto lfm = choose("lfm2moe", false, 2048);
static_assert(choose("lfm2moe", false, 1024) == Plan::off);
static_assert(choose("lfm2moe", true, 2048) == Plan::off);
static_assert(choose("qwen4exp", true, 1024) == Plan::fixed);
static_assert(choose("qwen35moe", true, 1024) == Plan::fixed);
static_assert(choose("lfm2moe", true, 1024) == Plan::fixed);
static_assert(early(Plan::fixed) && early(q4) && !early(q36) && !early(lfm));

constexpr bool single(Plan p, int rows) { return use(p, rows, false, false, false); }
static_assert(!single(Plan::off, 1023));
static_assert(!single(Plan::fixed, 1022) && single(Plan::fixed, 1023) && single(Plan::fixed, 3071));
static_assert(single(q4, 1023) && single(q4, 1024) && !single(q4, 1025));
static_assert(single(q36, 1023) && single(q36, 2047));
static_assert(!single(lfm, 1023) && single(lfm, 2047) && single(lfm, 2048) && !single(lfm, 2049));
static_assert(!use(Plan::fixed, 2047, true, false, false));  // resident
static_assert(!use(Plan::fixed, 2047, false, true, false));  // co-read
static_assert(!use(Plan::fixed, 2047, false, false, true));  // tiled KV

int main() {}
