# atomic-engine throughput by model and machine

All rates are tokens per second. Each arrow compares two configurations on
one machine. The studies used different builds, prompts and sampling paths.
The Windows Nano cache change is measured [separately](README.md).
The linked measurements below predate it.

## CUDA memory balancing

Off → Auto, before applying memory pressure. Windows used an RTX 4070 Laptop
8 GiB and i7-14700HX. The 4080 used an EPYC 7742. The first three rows are
[medians of six](../2026-12-29-memory-speed/) and the last two are
[single samples](../2026-12-30-cuda-memory-auto/) with the combined cache
allocation for Nano. Streaming uses intervals from the first token to the last.

| Model | GPU and OS | Input / output | Prefill | Generation |
|---|---|---:|---:|---:|
| Muse Glimmer 1.5 IQ2_XXS_XS | 4070 Laptop Windows | 1024 / 64 | 394 → 399 | 10.90 → 10.88 |
| Qwen4 AD-IQ2_XS, MTP | 4070 Laptop Windows | 1024 / 64 | 1400 → 1389 | 112.3 → 99.3 |
| Qwen4 AD-IQ2_XS, no draft | 4070 Laptop Windows | 1024 / 64 | 1393 → 1386 | 68.6 → 68.8 |
| Muse Glimmer 1.5 IQ2_XXS_XS | 4080 Linux | 256 / 24 | 1292 → 1294 | 74.20 → 74.03 |
| Nano IQ2_M | 4080 Linux | 256 / 24 | 665 → 711 | 101.01 → 104.39 |

Only two of six MTP response pairs matched. Draft acceptance varied across
the two control launches as well. These timings do not isolate a cost of
memory balancing on Qwen4.

## Automatic CUDA prefill

Stock → automatic staging on a [Linux RTX 3070 8 GiB, i5-12400F](../2026-12-30-prefill-auto/).
Ordinary adaptive mode. The first two rows use three prompts and the third
uses one. Generation counts 15 client-side intervals. The controls are in
`runs/candidate`. Qwen4 uses the initial automatic result at 1024,
Qwen3.6 and LFM use the final automatic results. Responses varied in this mode.

| Model | Input / output | Prefill | Generation |
|---|---:|---:|---:|
| Qwen4 AD-IQ2_XS-PLE | 1024 / 16 | 1464 → 1739 | 98.7 → 108.3 |
| Qwen3.6 UD-Q3_K_M | 1024 / 16 | 1299 → 1391 | 70.9 → 100.6 |
| LFM2.5 UD-Q4_K_XL | 2048 / 16 | 2159 → 2714 | 125.7 → 131.0 |

Control switches disabling fast prefill → automatic selection in the
[Linux CUDA 13 release candidate](../2026-12-30-muse-nano-release/) on
an RTX 4090 24 GiB, Threadripper PRO 7995WX. Three prompts, medians.
Generation uses (emitted tokens − 1) divided by the worker's generation
time. One Muse response ended after eight tokens in both runs.

| Model | Input / output limit | Prefill | Generation |
|---|---:|---:|---:|
| Muse Glimmer 1.5 IQ2_XXS_XS | 1025 / 64 | 2123 → 2368 | 83.4 → 84.3 |
| Nano IQ2_M | 1024 / 64 | 854 → 2370 | 249.0 → 252.1 |

## Deterministic CUDA prefill

Stock → early expert uploads. Fresh 1024-token inputs, 64 outputs.
[Linux RTX machines](../2026-12-30-prefill-vast/) and
[Windows laptop](../2026-12-30-qwen4-deterministic-prefill/).
Both Qwen models used MTP. LFM ran without drafts. The 5060 Ti held
all Qwen4 experts unless explicitly capped.

| Model | GPU | Prefill | Generation |
|---|---|---:|---:|
| Qwen4 AD-IQ2_XS | 4070 Laptop 8 GiB | 1169 → 1735 | 83.8 → 83.2 |
| Qwen4 AD-IQ2_XS-PLE | 3070 8 GiB | 1284 → 1927 | 63 → 69 |
| Qwen4 AD-IQ2_XS-PLE | 5070 12 GiB | 3219 → 4225 | 219 → 223 |
| Qwen4 AD-IQ2_XS-PLE | 5060 Ti 16 GiB | 3152 → 3151 | 159 → 159 |
| Qwen4 AD-IQ2_XS-PLE | 5060 Ti 16 GiB, 4776 slots | 1022 → 1270 | 71 → 71 |
| Qwen3.6 UD-Q3_K_M | 3070 8 GiB | 959 → 1197 | 41 → 42 |
| Qwen3.6 UD-Q3_K_M | 5070 12 GiB | 1845 → 2347 | 85 → 85 |
| Qwen3.6 UD-Q3_K_M | 5060 Ti 16 GiB | 2120 → 2945 | 134 → 134 |
| LFM2.5 UD-Q4_K_XL | 3070 8 GiB | 1074 → 1425 | 36 → 36 |

## Metal grouping

[Before → after stabilizing MoE grouping](../2026-12-30-metal-agg/),
macOS, M4 Max 48 GiB, deterministic, automatic staging, 2048 / 64.
This experiment changed grouping on Metal, independently of CUDA memory policy.

| Model | Prefill | Generation |
|---|---:|---:|
| Qwen4 AD-IQ2_XS, MTP | 1401.6 → 1401.5 | 55.44 → 54.90 |
| LFM2.5 24B, no draft | 2030.2 → 2053.5 | 59.03 → 58.51 |
