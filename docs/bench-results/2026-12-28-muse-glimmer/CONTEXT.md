# Muse Glimmer with longer prompts on Linux CUDA

The old Auto policy turned off the packed IQ2 and MMQ profiles when
the configured context exceeded 4,096 tokens. This applied even to
shorter requests in a larger window. The new policy checks memory
for the whole window before selecting the profile.

Each row is one paired run of BigCodeBench/760 with a 500-token output
limit, temperature zero and no prompt reuse. The numbers go from the
old Auto policy to the new one. Input and output rates are tokens per
second. Time adds prompt and generation time, excluding loading and
warm-up. We compute speedup from the two times. See [raw timings,
settings and sampled free GPU memory](context.csv).

| GPU | Input | Output | Prompt rate | Generation rate | Time (s) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 5090 | 8,192 | 500 → 500 | 390.53 → 3,255.31 | 82.65 → 136.42 | 27.01 → 6.17 | 4.38× |
| RTX 4090 | 8,192 | 500 → 500 | 321.49 → 2,420.30 | 79.84 → 126.99 | 31.73 → 7.31 | 4.34× |
| RTX 3090 | 8,192 | 500 → 500 | 145.83 → 1,058.49 | 38.50 → 63.47 | 69.13 → 15.60 | 4.43× |
| RTX 5060 Ti | 8,192 | 500 → 500 | 105.65 → 833.67 | 30.42 → 45.28 | 93.94 → 20.85 | 4.51× |
| RTX 3060 | 8,192 | 500 → 500 | 49.86 → 355.36 | 13.73 → 23.47 | 200.64 → 44.31 | 4.53× |
| NVIDIA GB10 | 8,192 | 500 → 500 | 113.72 → 799.08 | 28.26 → 39.61 | 89.69 → 22.85 | 3.93× |
| RTX 5090 | 32,000 | 492 → 468 | 380.89 → 3,078.85 | 112.76 → 159.02 | 88.37 → 13.33 | 6.63× |

Both runs used atomic-engine Auto, the 7.46 GB GSQ-RCO IQ2 target and
the same files for both selectors and the Q4_0 assistant. The old
profile used a 128-token batch and linear DFlash2. The new profile uses
MMQ for prompt processing, a 512-token batch and a learned seven-node
DFlash2 tree on the larger GPUs. On the 3060 it uses a 128-token batch
and the MUSERP01 repeat tree. The measurements combine these changes.
The shared-prefix builds reuse each key across four queries. They keep
separate scores and account for each branch's position in the sliding
window. On the 5090 the 32,000-token request took 14.56 s with only
the placement change. Sharing keys then cut generation time from 4.11
to 2.94 s at the same output length. The original linear profile stopped
at 492 tokens. Both tree builds stopped at 468. The CSV includes the
intermediate builds. The larger batch can change generated tokens. This is a timing test,
with no quality evaluation or estimate of run-to-run variation.

The 8,192-token requests used a 16,384-token window. The 32,000-token
request used a 32,768-token window. The additional global KV budget
was 156 MiB and 364 MiB respectively. The planner also charges the
prompt workspace and keeps the caller's reserve, at least 768 MiB.
The GB10 memory sampler reported no separate free VRAM figure. These
experiments do not cover the 8 GB 3070, Windows or Metal.

## Reproduction

Use the [same dataset, tokenizer and worker setup](README.md#reproduce-atomic-engine-auto)
as for the 3,584-token prompts. In separate empty directories, pass
`8192` or `32000` as the last argument of `prepare.py`. The script
uses the first 48 or 128 examples as a source of prefix tokens and
cuts the prefix to fit. It preserves the final question. The input
file hash selects the window in `bench.py`. The log assertions in
that script check the updated profile.

```sh
python3 "$BENCH/prepare.py" "$IQ4" "$SPLIT" 8192
python3 "$BENCH/bench.py" "$WORKER" "$MODEL"
```
