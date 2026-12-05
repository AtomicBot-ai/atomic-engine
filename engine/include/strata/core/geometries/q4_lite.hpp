// include/strata/core/geometries/q4_lite.hpp - G1, the 35B-A3B class scaled onto Flash-Next's layer set: hidden 2048, 40 layers, 16:2 heads, 32 GDN value heads, 256 experts top-8, ff 512, hc low rank 256
// Matches Qwen4-35B-A3B (40 trunk layers, excluding the optional embedded draft).
#pragma once

#include "strata/core/q4_lite_shape.hpp"

namespace strata::core {

inline constexpr const char* kGeometryName = "q4_lite";
inline constexpr ModelGeometry kCompiledGeometry = kQwen4Geometry;

}  // namespace strata::core
