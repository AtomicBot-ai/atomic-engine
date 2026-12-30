# Deterministic MoE grouping on Metal

On an M4 Max, switching the staging ring off changed the first logits
in 10 of 10 comparisons and generated IDs in 8 of 10 before this change.
Afterwards all 30 requests matched the original Auto reference for their
model and input. Both staging halves were used in every Auto request and
neither was used in Off. Keep the default double buffer.

## What changed

The [earlier experiment](../2026-12-30-metal-prefill/) isolated the
difference to grouped prefill. Each group contributes a rounded FP32 sum
in [moe_gather_add](../../../engine/metal/src/poly/basic.metal). Previously
the group boundaries depended on whether the CPU could fill both halves
of the staging buffer independently. The order also depended on which
groups were already in those halves.

In [atomic-engine](../../../engine/src/poly/engine.cpp), grouped Metal
prefill with `--deterministic` now uses the same half-buffer capacity in
either mode. Of two prefetched groups the one with fewer routed rows runs
first, with ties broken by group index. Later groups run in order. Auto
can still overlap transfers with computation. Off can copy two groups
together, then evaluate them separately. No change to sampling or precision.

## Measurements

Medians in tokens/s from warmed workers with no prefix reuse. Each Auto
cell covers four requests at 2048 or two at 3072 per build. Off covers
two and one respectively. Generation uses 63 intervals from token 1 to
token 64. Prefill uses newly read tokens divided by worker prompt time.

| Model | Staging | Input | Prefill before → after | Generation before → after |
| --- | --- | ---: | ---: | ---: |
| Qwen4 | Auto | 2048 | 1401.6 → 1401.5 | 55.44 → 54.90 |
| Qwen4 | Auto | 3072 | 1376.2 → 1371.7 | 55.51 → 55.35 |
| LFM2.5 | Auto | 2048 | 2030.2 → 2053.5 | 59.03 → 58.51 |
| LFM2.5 | Auto | 3072 | 1947.9 → 1953.5 | 56.36 → 55.80 |
| Qwen4 | Off | 2048 | 1337.0 → 1331.9 | 53.60 → 55.49 |
| Qwen4 | Off | 3072 | 1314.3 → 1330.1 | 55.43 → 56.56 |
| LFM2.5 | Off | 2048 | 1823.5 → 1835.2 | 58.26 → 52.88 |
| LFM2.5 | Off | 3072 | 1748.1 → 1708.8 | 56.78 → 54.34 |

Auto prefill changed by −0.32% to +1.15%. Generation was 0.28–1.00%
slower in these small Auto samples. LFM2.5 Off lost 9.24% in generation
at 2048. Its generated IDs changed on all five inputs, so the work during
generation also changed. These runs cannot establish a zero cost.

## Prefix reuse

The two 3072-token branches share 2128 IDs. The second restores 2048 and
reads 1024. Median Auto time from request to completion went from 1722 to
1719 ms for LFM2.5 and from 1931 to 3537 ms for Qwen4 (two per build).
One Qwen4 stream took 4187 ms between the first and last tokens, 5117 ms
for the whole request. The machine was using swap. The cause is unknown.

[Follow-up](branch.py) on Qwen4 with Auto, alternating branches eight
times per build after one fresh request, did not reproduce the stall.
Median total time was 1893 → 1896 ms, prefill 1268 → 1265 tokens/s
and generation 58.32 → 58.07 tokens/s. All 18 requests matched their
original reference, including both fresh requests. The fresh starts
took 6.7 and 11.2 seconds to read the prompt and are excluded from
the warm medians.

## Method and reproduction

Apple M4 Max, 40 GPU cores, 48 GiB unified memory, macOS 27.2.1,
AppleClang 21, Release, 11 CPU workers. Both builds used the b563bd21f
working tree with local memory and deterministic mode changes. The
follow-up build also limits half-buffer sizing to models supporting
aggregation. Both tested models support it.

- Qwen4-35B-A3B AD-IQ2_XS with embedded MTP window 2, mmap PLE,
  `qwen4exp-40x256.prof`, 768/10496 experts cached, 262 MiB staging.
- LFM2.5-24B-A2B, local GGUF of 14,876,901,632 bytes matching the
  UD-Q4_K_XL size, no draft, 512/2432 cached, 421.5 MiB staging.

We fixed slot counts with `STRATA_GPU_EXPERTS` and checked the expert
fingerprint across processes. Auto uses the default ring. Off adds
`--stage-ring 0`. Both use temperature zero, `--deterministic`,
4096 context, 1024 prompt batch and `--ram-experts-mib -1`.
Each worker ran a 2048-token warmup, two new 2048-token prompts and
two branches in alternating order across Auto trials. Checks include
the warmup, every first-token FP32 logit, 64 generated IDs and the
counts of accepted and offered drafts. Later logit vectors, other
hardware, other placements and ungrouped execution are outside this check.

Use the [Metal build instructions and measurement patch](../2026-12-30-metal-prefill/)
in separate copies before and after the grouping change. Put the instrumented
executables in a fresh directory as `build/before` and `build/after`,
with the profile beside them and `q4.gguf` and `lfm.gguf` in the directory.
Use `build/final` for the follow-up. From that directory, with `study`
set to the absolute path of this report, run

```sh
python3 -B "$study/compare.py" q4 lfm
python3 -B "$study/branch.py"
```

To inspect the [saved records](runs/) without a GPU, run
`python3 -B check.py runs` and `python3 -B branch.py runs` here.
[check.py](check.py) expects to reproduce the original Off difference.
