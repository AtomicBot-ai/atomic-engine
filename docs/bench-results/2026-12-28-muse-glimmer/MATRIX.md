# Muse Glimmer on individual prompts

Each cell gives prompt processing / generation in tokens per second. Each run used a 500-token output limit with no prompt reuse. A dash means no measurement. These are individual requests. See [ten short requests](SHORT.md) and [three longer code requests](README.md) for medians.

The Auto column uses the measurements corresponding to the current selection. The previous column uses the earlier profile before automatic graph replay, fast prefill and early transfers on the 3070. On the Mac the previous column already includes the ring optimization. The rows come from individual experiments, including earlier controls and builds with explicit settings. Small differences can reflect clock variation. These are development measurements from PR #27, not a rerun of every device on one binary.

The final 8,192-token RTX 3090, 5060 Ti and 5090 runs used Auto without environment overrides. The 3090 and 5060 Ti changes were measured separately against saved controls before integration. Each matched its own control on all 500 output IDs. The [setup guide](../../MUSE_GLIMMER.md) describes how Auto selects the networks and kernels.

[All rates and output lengths](matrix.csv) · [Side-by-side CSV](overview.csv) · [Worker log excerpts](WORKER.md) · [CUDA experiments](CUDA.md) · [Memory and context sizes](CONTEXT.md)

## code-115, 494 input tokens

| Hardware | atomic-engine Auto | atomic-engine previous | llama.cpp | Strata | Magnitude | Basalt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 5090 | 3122.63 / 183.13 | 3126.58 / 168.81 | 3926.96 / 136.58 | 5560.08 / 142.06 | 3682.21 / 159.42 | 2721.76 / 466.51 |
| RTX 4090 | 2193.61 / 229.36 | 2212.27 / 213.17 | 2421.92 / 95.67 | 3335.79 / 80.51 | 2592.39 / 144.73 | — |
| RTX 3090 | 1045.72 / 115.46 | 1048.39 / 110.44 | 1473.03 / 98.09 | 1254.50 / 62.43 | 1226.96 / 90.36 | — |
| RTX 5060 Ti | 797.16 / 62.46 | 794.21 / 59.82 | 1042.63 / 35.71 | 1677.41 / 55.87 | 958.86 / 59.46 | 1170.62 / 179.30 |
| RTX 3070 | 307.85 / 53.02 | 261.60 / 34.34 | 839.35 / 36.89 | 7.81 / 1.95 | 723.19 / 28.35 | — |
| RTX 3060 | 349.64 / 32.34 | 349.64 / 32.34 | 507.77 / 18.56 | 317.68 / 17.64 | 430.94 / 30.99 | — |
| NVIDIA GB10 | 724.13 / 57.57 | 727.75 / 54.29 | 1048.63 / 40.30 | 648.92 / 26.51 | 1039.57 / 68.58 | 842.00 / 126.82 |
| M4 Max | 205.23 / 114.70 | 205.23 / 114.70 | 223.98 / 17.85 | 228.47 / 42.95 | 334.78 / 56.26 | — |

### CUDA variants

| Hardware | Base | Paired FFN | Graph | Both |
| --- | ---: | ---: | ---: | ---: |
| RTX 5090 | 3128.56 / 161.73 | 3126.58 / 168.81 | 3122.63 / 174.04 | 3122.63 / 183.13 |
| RTX 4090 | 2209.30 / 203.15 | 2212.27 / 213.17 | 2225.23 / 217.32 | 2193.61 / 229.36 |
| RTX 3090 | 1048.16 / 104.40 | 1048.39 / 110.44 | 1044.18 / 108.87 | 1045.72 / 115.46 |
| RTX 5060 Ti | 798.45 / 55.31 | 794.21 / 59.82 | 798.32 / 56.63 | 793.45 / 61.45 |
| RTX 3070 | 261.60 / 34.34 | 260.69 / 34.50 | 260.47 / 34.51 | 260.59 / 34.73 |
| RTX 3060 | 349.46 / 31.04 | 349.64 / 32.34 | 348.45 / 31.01 | 348.89 / 32.37 |
| NVIDIA GB10 | 730.99 / 53.52 | 727.75 / 54.29 | 734.79 / 56.53 | 724.13 / 57.57 |

## BigCodeBench/760, 8,192 input tokens

| Hardware | atomic-engine Auto | atomic-engine previous | llama.cpp | Strata | Magnitude | Basalt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 5090 | 3600.09 / 148.84 | 3263.48 / 142.60 | 4275.78 / 125.35 | 11706.22 / 103.56 | 4042.66 / 176.95 | 4969.97 / 217.06 |
| RTX 4090 | 2395.88 / 138.02 | 2385.42 / 132.61 | 3413.25 / 92.45 | 4237.34 / 64.64 | 2980.96 / 126.38 | — |
| RTX 3090 | 1177.71 / 66.56 | 1060.33 / 66.50 | 1573.03 / 54.23 | 1742.73 / 57.29 | 1320.48 / 81.33 | — |
| RTX 5060 Ti | 843.13 / 51.06 | 834.67 / 48.59 | 1123.67 / 38.03 | 2630.69 / 31.72 | 969.68 / 56.99 | 1328.06 / 82.82 |
| RTX 3060 | 355.09 / 24.25 | 355.09 / 24.25 | 543.72 / 19.67 | 317.51 / 17.87 | 417.78 / 29.16 | — |
| NVIDIA GB10 | 796.28 / 41.77 | 795.29 / 39.85 | 1153.66 / 40.20 | 1559.45 / 24.20 | 1063.94 / 42.41 | 1269.68 / 58.26 |
| M4 Max | 198.10 / 51.93 | 198.10 / 51.93 | 224.34 / 8.91 | 216.32 / 13.23 | 257.17 / 27.12 | — |

### CUDA variants

| Hardware | Base | Paired FFN | Graph | Both |
| --- | ---: | ---: | ---: | ---: |
| RTX 5090 | 3260.63 / 136.53 | 3263.48 / 142.60 | 3256.61 / 143.85 | 3253.50 / 150.14 |
| RTX 4090 | 2401.15 / 126.75 | 2385.42 / 132.61 | 2407.57 / 131.40 | 2395.88 / 138.02 |
| RTX 3090 | 1061.88 / 63.44 | 1060.33 / 66.50 | 1060.11 / 63.14 | 1060.37 / 66.15 |
| RTX 5060 Ti | 837.79 / 45.33 | 834.67 / 48.59 | 839.26 / 45.47 | 836.67 / 48.63 |
| RTX 3060 | 355.13 / 23.46 | 355.09 / 24.25 | 354.61 / 23.48 | 355.02 / 24.40 |
| NVIDIA GB10 | 798.61 / 39.42 | 795.29 / 39.85 | 796.41 / 41.03 | 796.28 / 41.77 |

## RTX 3070, BigCodeBench/760, 3,584 input tokens

| Hardware | atomic-engine Auto | atomic-engine previous | llama.cpp | Strata | Magnitude | Basalt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3070 | 329.41 / 39.55 | 277.77 / 25.10 | 909.91 / 33.69 | 8.04 / 1.26 | 729.06 / 28.16 | — |

### CUDA variants

| Hardware | Base | Paired FFN | Graph | Both |
| --- | ---: | ---: | ---: | ---: |
| RTX 3070 | 277.77 / 25.10 | 277.37 / 25.05 | 276.79 / 25.27 | 277.06 / 25.23 |

## Time for the prompt and 500 output tokens

Estimated seconds from the two rates, excluding loading and warm-up. We add the prompt length divided by the prompt rate to 499 divided by the generation rate. Each engine reports its own timings. Basalt generation uses the interval between the first and last output events. This omits client overhead and can differ from wall time.

| Hardware | Input | atomic-engine Auto | atomic-engine previous | llama.cpp | Strata | Magnitude | Basalt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 5090 | 494 | 2.88 | 3.11 | 3.78 | 3.60 | 3.26 | 1.25 |
| RTX 4090 | 494 | 2.40 | 2.56 | 5.42 | 6.35 | 3.64 | — |
| RTX 3090 | 494 | 4.79 | 4.99 | 5.42 | 8.39 | 5.92 | — |
| RTX 5060 Ti | 494 | 8.61 | 8.96 | 14.45 | 9.23 | 8.91 | 3.20 |
| RTX 3070 | 494 | 11.02 | 16.42 | 14.12 | 318.68 | 18.28 | — |
| RTX 3060 | 494 | 16.84 | 16.84 | 27.85 | 29.84 | 17.25 | — |
| NVIDIA GB10 | 494 | 9.35 | 9.87 | 12.85 | 19.59 | 7.75 | 4.52 |
| M4 Max | 494 | 6.76 | 6.76 | 30.17 | 13.78 | 10.34 | — |
| RTX 5090 | 8192 | 5.63 | 6.01 | 5.90 | 5.52 | 4.85 | 3.95 |
| RTX 4090 | 8192 | 7.03 | 7.20 | 7.80 | 9.65 | 6.70 | — |
| RTX 3090 | 8192 | 14.45 | 15.23 | 14.41 | 13.41 | 12.34 | — |
| RTX 5060 Ti | 8192 | 19.49 | 20.08 | 20.41 | 18.84 | 17.20 | 12.19 |
| RTX 3060 | 8192 | 43.65 | 43.65 | 40.44 | 53.73 | 36.72 | — |
| NVIDIA GB10 | 8192 | 22.23 | 22.82 | 19.52 | 25.87 | 19.47 | 15.02 |
| M4 Max | 8192 | 50.96 | 50.96 | 92.53 | 75.58 | 50.25 | — |
| RTX 3070 | 3584 | 23.50 | 32.78 | 18.75 | 842.65 | 22.64 | — |

## Generation per verification step

Each cell shows steps / output tokens per step / milliseconds per step. The first token belongs to prompt processing. We divide 499 tokens and generation time by the step count. The atomic-engine column uses the selected Auto profiles. Magnitude reports rounds in its worker log. Basalt counts the first token as a window, so we subtract one. Different output sequences and quantizations can affect acceptance.

| Hardware | Input | atomic-engine | Magnitude | Basalt |
| --- | ---: | ---: | ---: | ---: |
| RTX 5090 | 494 | 148 / 3.37 / 18.41 | 214 / 2.33 / 14.63 | 73 / 6.84 / 14.65 |
| RTX 4090 | 494 | 101 / 4.94 / 21.54 | 143 / 3.49 / 24.11 | — |
| RTX 3090 | 494 | 101 / 4.94 / 42.79 | 167 / 2.99 / 33.07 | — |
| RTX 5060 Ti | 494 | 148 / 3.37 / 53.98 | 167 / 2.99 / 50.25 | 73 / 6.84 / 38.12 |
| RTX 3070 | 494 | 327 / 1.53 / 28.78 | 499 / 1.00 / 35.27 | — |
| RTX 3060 | 494 | 363 / 1.37 / 42.51 | 190 / 2.63 / 84.75 | — |
| NVIDIA GB10 | 494 | 148 / 3.37 / 58.57 | 117 / 4.26 / 62.19 | 73 / 6.84 / 53.90 |
| M4 Max | 494 | 81 / 6.16 / 53.71 | 112 / 4.46 / 79.19 | — |
| RTX 5090 | 8192 | 156 / 3.20 / 21.49 | 185 / 2.70 / 15.24 | 140 / 3.56 / 16.42 |
| RTX 4090 | 8192 | 146 / 3.42 / 24.76 | 168 / 2.97 / 23.50 | — |
| RTX 3090 | 8192 | 146 / 3.42 / 51.35 | 179 / 2.79 / 34.28 | — |
| RTX 5060 Ti | 8192 | 154 / 3.24 / 63.46 | 170 / 2.94 / 51.51 | 140 / 3.56 / 43.04 |
| RTX 3060 | 8192 | 446 / 1.12 / 46.14 | 198 / 2.52 / 86.43 | — |
| NVIDIA GB10 | 8192 | 173 / 2.88 / 69.05 | 192 / 2.60 / 61.28 | 140 / 3.56 / 61.18 |
| M4 Max | 8192 | 144 / 3.47 / 66.73 | 188 / 2.65 / 97.87 | — |

Magnitude ran without a drafter on the RTX 3070. We count each generated token after the first as one step there. On the RTX 5090 the short input shows a large difference in tokens per step against Basalt. At 8,192 tokens the larger difference is step time. In the Strata log for that GPU, 315 IQ matrices were repacked, the prompt chunk was 4,096 and device allocation was 23.34 GiB. The atomic-engine prompt batch was 512. These differences do not establish the individual contribution of each setting.

To reproduce Auto on the [8,192-token input](CONTEXT.md#reproduction), use `python3 "$BENCH/bench.py" "$WORKER" "$MODEL"` in a fresh directory with the prepared inputs. The optional `--full-graph` forces the graph on supported hardware, including the 3090 long case, and checks replay after warm-up. The 3060 and 3070 tail graphs were separate experiments.

## Additional decode experiments

On the RTX 3070 with 50 resident FFNs, Auto starts copying layers 25 and 51 from RAM while earlier layers run. The two copies stay in GGUF order. The generation step took 28.78 and 29.21 ms, down from 46.42 and 46.56 ms. The generated sequences changed. The two requests took 11.02 and 23.50 seconds, down from 16.42 and 32.78. The worker reported 815 MiB free at exit with a reserve of 768 MiB. A separate version that repacked layer 25 matched the original IDs and reached 51.04 and 37.32 tokens/s. Each input was measured once per variant.

On the RTX 3060 all 52 FFNs fit in GPU memory. Streaming layers 25 and 51 gave 22.71 and 15.63 tokens/s. Keeping them on the GPU but using the same GGUF kernels gave 36.86 and 24.38 tokens/s. On the short input, the changed output took 305 steps instead of 363, but each step slowed from 42.51 to 44.39 ms. On 8,192 tokens, total time improved by only 0.12%. Auto keeps paired FFN with all layers resident.

On the RTX 3090 at 8,192 tokens, atomic-engine used 146 verification steps compared with 179 for Magnitude. Each step cost 51.35 vs 34.28 ms. Prompt processing accounted for 0.75 s of the 2.11 s total gap. On the RTX 5060 Ti the respective step counts were 154 vs 170, at 63.46 vs 51.51 ms. Prompt processing accounted for 1.27 s of the 2.29 s gap. The short and long inputs are different tasks. These measurements do not isolate any one kernel.

On the RTX 5060 Ti, reading pairs of cached values in the graph raised generation from 49.43 to 51.06 tokens/s on 8,192 input tokens. The run took 19.49 seconds vs 19.84 for the earlier control. Both produced the same 500 IDs and used 154 graph replays. The candidate started cooler. This was one run per build.

The 5060 Ti Auto profile adds paired IQ2_XXS attention projections to paired FFN and the full graph. The short and long runs improved from 61.45 to 62.46 and from 48.63 to 49.43 tokens/s, with identical IDs and step counts. The variant tables above retain the measurements from before this addition.

The 3060 trial with a dynamic price for wider repeat windows improved generation from 24.25 to 24.69 tokens/s at 8,192 input tokens. The request saved 0.50% overall. The short request showed no overall gain. We left this trial out of Auto.

On the RTX 3060, DFlash2 with paired FFN, shared keys and the 52-layer graph cut the step count from 363 to 154 on the 494-token prompt and from 446 to 155 on the 8,192-token prompt. However, step time increased from 42.51 to 118.43 ms and from 46.15 to 142.94 ms. Generation fell from 32.34 to 27.36 and from 24.25 to 22.52 tokens/s. The two requests took 19.67 and 45.55 seconds. Auto keeps MUSERP01 and paired FFN on this device.

On the RTX 4090, using 70,659 draft IDs plus recent history with the full target vocabulary increased generation from 229.36 to 232.73 and from 138.02 to 139.38 tokens/s. It needs an extra 122.83 MiB and remains experimental.

On the RTX 5060 Ti we also tried using exact prompt matches in the seven-node selector with paired FFN and graph replay. The selected trees changed on four short and fourteen long steps. Both requests took one extra step and returned identical IDs. We kept the original selector.

## Additional prefill experiments

Each row below is a separate comparison on the 8,192-token input. The first two RTX 5090 experiments used CUDA event profiling on the candidates without a graph. The second starts from the result of the first. The last row compares two builds with the full graph.

| Hardware | Change | Prompt tokens/s | Generated tokens/s | Total seconds | Verification steps |
| --- | --- | ---: | ---: | ---: | ---: |
| M4 Max | 128 FFN rows instead of 64, vectorized ring | 198.10 → 183.48 | 51.93 → 51.87 | 50.96 → 54.27 | 144 → 144 |
| RTX 3090 | 128 × 128 FFN tile without Flash Attention | 1060.33 → 1177.71 | 66.50 → 66.56 | 15.23 → 14.45 | 146 → 146 |
| RTX 4090 | Flash Attention for sliding windows | 2385.42 → 2609.25 | 132.61 → 112.51 | 7.20 → 7.57 | 146 → 173 |
| RTX 5090 | Flash Attention for sliding windows | 3261.41 → 3473.98 | 142.58 → 141.08 | 6.01 → 5.90 | 154 → 156 |
| RTX 5090 | 128 × 128 FFN tile with Flash Attention | 3473.98 → 3601.99 | 141.08 → 141.17 | 5.90 → 5.81 | 156 → 156 |
| RTX 5090 | Both prefill changes with paired FFN and graph replay | 3253.50 → 3605.63 | 150.14 → 148.69 | 5.84 → 5.63 | 154 → 156 |

On the RTX 3090, the larger FFN tile saved 770 ms of prompt processing with all 500 output IDs matching the saved control. No graph ran during the measured long request. The graph ran only on the warm-up. On the RTX 5090 with the full graph, the combined build replayed all 156 steps and saved 214 ms overall. It changed the generated IDs. A subsequent run with both options selected automatically took 5.628 s and matched all 500 IDs from the explicitly enabled combination. See the [source build options](../../MUSE_GLIMMER.md).

The larger Metal tile kept all output IDs but cost 3.30 more seconds of prompt processing. The RTX 4090 sliding-window kernel passed spot checks against a CPU reference, including wrap and mask boundaries. Its generated sequence changed and the extra steps cost more than the time saved in prefill. The RTX 5090 FFN tile preserved all 500 IDs relative to the sliding-window kernel.

## Reading the measurements

The RTX 3060 and 3070 used the MUSERP01 selector with one to four positions. Their experimental graphs cover only the FFN tail of each resident layer, 52 on the 3060 and 50 on the 3070. The two streamed layers on the 3070 stay outside. On the 3060, paired FFN alone cut request time by 3.68% and 1.55%. On the 3070 neither the FFN pair nor the graph variants saved a full percent. We enabled paired FFN on the 3060. The 3070 uses the separate transfer optimization described above. The per-layer graphs remain experimental.

On the M4 Max, vectorized attention for wrapped KV rows raised generation from 40.80 to 51.93 tokens/s on 8,192 input tokens. The same 500 IDs took 144 steps at 84.94 and 66.73 ms per step. GPU frequency averaged 1,473 and 1,455 MHz. Prompt processing took 40.73 and 41.35 seconds, so total time fell from 52.96 to 50.96 seconds. This is one comparison on the 40-core M4 Max. The shorter prompt does not reach the end of the ring.

Base keeps the selected Auto path before paired FFN and graph replay. The 3090 and GB10 graph variants also reuse prefix keys on short inputs. The 4090, 5060 Ti and 5090 already used that optimization. The graph includes the 52 verification layers and uses tree attention even for linear steps. The 3090 finished the long request in 15.23 seconds with paired FFN alone and 15.27 with both. The difference is small enough to require more data.

All CUDA runs used the GSQ-RCO IQ2 target except Basalt, which used STQ and a different verification width. The Metal target used IQ4_XS. On the 8,192-token Mac run, llama.cpp recorded thermal state 1 while the other two peer engines recorded 0. Swap did not grow. Magnitude exposed the rendered prompt and length but did not return input IDs. The RTX 3070 uses a 4,096-token context, so its longer result is shown separately.
