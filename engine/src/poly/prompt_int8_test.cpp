#include "prompt_int8.hpp"
#include <cstdio>

using namespace strata::poly;

static_assert(prompt_int8_model("inkling2", false) && prompt_int8_model("inkling2_loop", true));
static_assert(prompt_int8_model("gemma4", true) && prompt_int8_model("qwen4exp", true));
static_assert(!prompt_int8_model("gemma4", false) && !prompt_int8_model("qwen4exp", false));
static_assert(!prompt_int8_model("qwen35moe", true) && !prompt_int8_model("glm5next", true));
static_assert(prompt_int8_tiles(1, 7, 5, nullptr, nullptr));
static_assert(!prompt_int8_tiles(-1, 7, 5, nullptr, nullptr));
static_assert(!prompt_int8_tiles(0, 7, 5, "1", "1"));
static_assert(!prompt_int8_tiles(1, 7, 5, "0", "1"));
static_assert(!prompt_int8_tiles(1, 7, 5, "1", "0"));
static_assert(!prompt_int8_tiles(1, 7, 0, nullptr, nullptr));
static_assert(!prompt_int8_tiles(1, 8, 0, nullptr, nullptr));
static_assert(!prompt_int8_tiles(1, 12, 0, nullptr, nullptr));

int main() {
    std::puts("prompt INT8 model and Turing tile selection: OK");
}
