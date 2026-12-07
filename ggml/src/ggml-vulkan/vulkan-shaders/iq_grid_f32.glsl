// Adreno returned incorrect magnitudes when converting unpack8 to float.
// Extract unsigned bytes in 32-bit lanes in the mobile reference build.
#ifdef ATOMIC_ANDROID_QWEN4
vec4 iq_grid_f32(uint x) {
    return vec4(x & 255u, (x >> 8) & 255u, (x >> 16) & 255u, x >> 24);
}
#else
#define iq_grid_f32(x) vec4(unpack8(x))
#endif
