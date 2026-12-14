// PolyStrata #495/#507: three IQ2_S / IQ3_XXS experts followed by Q4_K.
#include "expert_layout.hpp"

using namespace strata::poly;

constexpr size_t odd = expert_stride(512 * 82 + 256 * 98 + 256, 82, 82, 98);
static_assert(odd == 96432 && odd % 82 == 0 && odd % 98 == 0);
static_assert(aligned_expert_base(3 * odd, 512 * 144));
static_assert(!aligned_expert_base(3 * 80360, 512 * 144));  // old 8-byte stride
static_assert(!aligned_expert_base(3 * odd, 512 * 144 + 8));
static_assert(!aligned_expert_base(0, 512 * 144));
static_assert(expert_stride(512 * 144, 144, 144) == 512 * 144);
static_assert(expert_stride(4 * 82, 82, 82) == 8 * 82);
constexpr size_t mixed = expert_stride(335872 + 270336, 82, 66);
static_assert(mixed >= 335872 + 270336 && mixed % 16 == 0 && mixed % 82 == 0 && mixed % 66 == 0);

int main() { return 0; }
