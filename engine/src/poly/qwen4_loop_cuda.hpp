// Adapted from PolyStrata dbfda7b9d5b5 (VecSzn), pinned at 0903bdb96a62.
#pragma once

namespace strata::poly {

/// Prepares HCWorkspaceEntry inputs for [rows, hc, n_embd]:
///   ns[t, c] = rms_norm(s_prev[t, c], w_norm_s[c], eps)
///   na[t, c] = rms_norm(anchor[t, c], w_norm_a[c], eps)
///   cat_in[t, 0..hc*n_embd-1] = ns[t], cat_in[t, hc*n_embd..2*hc*n_embd-1] = na[t]
///   stats[(t*hc+c)*2 + 0] = rms(anchor[t, c])
///   stats[(t*hc+c)*2 + 1] = s_hat_mul_ref_rms ? rms(anchor[t, c]) : rms(anchor[t, c]) / rms(ns[t, c])
void q4_loop_entry_prep(const float* anchor, const float* s_prev,
                        const float* w_norm_s, const float* w_norm_a,
                        float* cat_in, float* stats,
                        int n_embd, int hc, int rows, float eps, bool s_hat_mul_ref_rms, void* stream);

/// Combines HCWorkspaceEntry low-rank projection output `delta` [rows, hc * n_embd] with `anchor` and `ns` (first half
/// of `cat_in`):
///   s_hat = ns * stats[1]
///   delta_eff = delta_rms_match ? delta * (stats[0] / rms(delta)) : delta
///   out = anchor + gs_tanh * (s_hat - anchor) + gm_eff * delta_eff
void q4_loop_entry_combine(const float* anchor, const float* cat_in, const float* delta, const float* stats,
                           const float* gs_tanh, const float* gm_eff, float* out,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream);

/// Applies HCCrossPassMixer low-rank residual bridge in place on `x_io` [rows, hc * n_embd]:
///   delta_eff = delta_rms_match ? delta * (rms(x_io) / rms(delta)) : delta
///   x_io = one_plus_dk_eff * x_io + gamma_eff * delta_eff
void q4_loop_mixer_combine(float* x_io, const float* delta,
                           const float* one_plus_dk_eff, const float* gamma_eff,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream);

/// Applies optional inference-time LoopCD-Hidden extrapolation in place on `s_final` [rows, hc * n_embd]:
///   ext = s_final + omega * (s_final - s_ref)
///   s_final = rms_match(ext, s_final)   (per-stream [n_embd] when per_stream=true, else global [hc*n_embd])
void q4_loop_cd_hidden(float* s_final, const float* s_ref, float omega,
                       int n_embd, int hc, int rows, bool per_stream, float eps, void* stream);

} // namespace strata::poly
