# Deterministic CUDA prefill on three RTX cards

For 1024 fresh tokens, early expert uploads reduced time to the first token
on every tested configuration that needed weights from system RAM. This
supports a conditional default for these model packs on a single CUDA GPU
with partial expert placement and deterministic decoding. Keep the existing
settings for full residency and untested configurations. This study leaves
defaults unchanged.

## Repeatability

The 144 requests with staging matched their controls within each card,
model and slot configuration. We compared SHA-256 of the entire first-token
FP32 logits buffer, all 64 generated token IDs and accepted and proposed
draft totals. Qwen4 and Qwen3.6 used embedded MTP. LFM2.5 had no drafts.
Both control launches were checked as well. This includes warmups, exact
repeats and both orders of the shared prefix. It does not establish equality
of later logits or across hardware. Non-deterministic mode, cancellation,
concurrent clients, context lengths beyond 4096 and answer quality were
outside this comparison.

## Fresh 1024-token prompts

Medians are shown as stock → staged. The last column counts expert uploads during prefill.

| Model | RTX | GPU slots | Prefill, tok/s | Change | First token, ms | 64 tokens, ms | Generation, tok/s | GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | 3070 | 4776/10496 | 1284 → 1927 | +50.2% | 800 → 534 | 1800 → 1443 | 63 → 69 | 3.74 → 4.75 |
| Qwen4 | 5070 | 8683/10496 | 3219 → 4225 | +31.2% | 330 → 251 | 623 → 548 | 219 → 223 | 1.05 → 1.59 |
| Qwen4 | 5060 Ti capped | 4776/10496 | 1022 → 1270 | +24.3% | 1005 → 809 | 1888 → 1688 | 71 → 71 | 3.78 → 4.75 |
| Qwen4 | 5060 Ti | 10496/10496 | 3152 → 3151 | 0.0% | 332 → 332 | 724 → 725 | 159 → 159 | 0.00 → 0.00 |
| Qwen3.6 | 3070 | 3331/10496 | 959 → 1197 | +24.9% | 1070 → 863 | 2597 → 2354 | 41 → 42 | 7.68 → 8.18 |
| Qwen3.6 | 5070 | 6175/10496 | 1845 → 2347 | +27.2% | 564 → 439 | 1303 → 1182 | 85 → 85 | 4.64 → 5.14 |
| Qwen3.6 | 5060 Ti | 9123/10496 | 2120 → 2945 | +38.9% | 489 → 352 | 954 → 820 | 134 → 134 | 1.46 → 1.73 |
| LFM2.5 | 3070 | 1057/2432 | 1074 → 1425 | +32.8% | 955 → 719 | 2680 → 2473 | 36 → 36 | 7.20 → 7.27 |

## Other input lengths

Change in median prefill rate. The branch reads 1024 new tokens after reusing 2048.

| Model | RTX | 1025 | 2048 | 3072 | Branch |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4 | 3070 | +22.7% | +6.2% | +17.6% | +45.1% |
| Qwen4 | 5070 | +4.6% | +1.4% | +11.2% | +29.3% |
| Qwen4 | 5060 Ti capped | +15.7% | +4.8% | +9.8% | +23.3% |
| Qwen4 | 5060 Ti | -0.2% | -0.4% | -0.2% | 0.0% |
| Qwen3.6 | 3070 | +15.3% | +18.2% | +19.7% | +25.2% |
| Qwen3.6 | 5070 | +20.5% | +79.7% | +58.1% | +29.9% |
| Qwen3.6 | 5060 Ti | +13.4% | +14.2% | +30.9% | +40.6% |
| LFM2.5 | 3070 | +19.7% | +78.5% | +58.1% | +33.9% |

The 5060 Ti held every Qwen4 expert. Its uploads were zero and both
configurations took 332 ms to the first token. The separate capped run
forced the same slot count as the 3070 to exercise uploads. Keep the
full cache when it fits. The capped run took 809 ms even with staging.

For Qwen3.6 at 2048 tokens the 5070 uploaded 5.46 GiB with staging
versus 10.58 GiB with stock settings. The 3070 went from 16.80 to
17.44 GiB. The large 5070 gain does not predict the result on other cards.
Exact repeats have only one token to read. On the 3070 the Qwen3.6
repeat took 46 ms to the first token versus 41 ms in the control,
with two observations per mode.

| RTX | VRAM | Host CPU | CPU workers | Driver |
| --- | ---: | --- | ---: | --- |
| 3070 | 8 GiB | Xeon E5-2673 v4 | 9 | 620.85.02 |
| 5070 | 12 GiB | Ryzen 9 3950X | 15 | 610.57.04 |
| 5060 Ti | 16 GiB | Xeon E5-2683 v4 | 15 | 595.112.07 |

The hosts and their PCIe links differ. Compare modes on the same host.
The link fields in the hardware reports are maxima reported by the driver.

## What changed

Both runs use atomic-engine with `--serve --deterministic --max-context 4096`,
a 1024-row prompt batch, temperature zero, no grammar and 64 output tokens.
Qwen4 uses `--ple-io mmap` and the bundled
[expert profile](../../../terminal/data/profiles/qwen4exp-40x256.prof).
The control uses the worker's stock staging settings. The other run adds
the same four options as the [4070 Laptop study](../2026-12-30-qwen4-deterministic-prefill/).

```text
--stage-ring 1 --stage-next 1 --stage-ahead 1023 --stage-read-mib 256
```

The last token is evaluated separately. For a 1024-token input this leaves
1023 rows, one below the usual threshold for loading experts early. The
ring splits the upload buffer into two halves. The single-call path that
loads the next layer while computing the current one is specific to Qwen4
with embedded MTP and a partial cache. Qwen3.6 and LFM do not use that
single-call path. The 256 MiB setting limits buffer growth on longer reads.
The comparison measures the combined effect of the options. Expert bytes
count upload payloads reported by the worker, excluding other PCIe traffic.
The `layer_packs` field counts calls to the draft layer in the layer loop.

## Measurement

Linux on Vast, CUDA 12.8.93, Release build from b563bd21f with the working
tree's memory, determinism and Qwen4 staging changes. Each GPU used one
binary for both modes. We launched base, fast, fast, base in fresh processes.
On the 5070 the first Qwen4 control chose 8696 slots. We kept it under
[excluded](runs/rtx5070/excluded/) and replaced only that launch at the
8683 slots used by the other three. Slot counts, CPU worker counts and
vocabulary sizes are checked within each comparison.

Each process ran a 256-token warmup, three distinct synthetic 1024-token
requests, an immediate repeat, fresh 1025 and 2048 inputs and two 3072-token
branches sharing 2128 IDs. We reversed branch order on the second launch
of each mode. The repeat reused 1023 tokens and the second branch reused
2048. Each median uses six observations per mode at 1024 and two per mode
elsewhere. Small differences may be noise.

Prefill uses newly read tokens divided by the worker's prompt time.
First-token and total latency start when the client sends the request.
Generation uses 63 intervals from the first to last token. Writing first
logits after sending the first token adds overhead to generation and total
time in both modes. Loading the model is excluded.

## Reproduction

Run `python3 summary.py runs` here to compare the [records](runs/).
For a new run, apply the [measurement patch](../2026-12-30-qwen4-deterministic-prefill/measure.patch)
in a disposable source copy. Build `strata-poly` with CMake Release,
`STRATA_ENABLE_CUDA=ON`, `STRATA_GEOMETRY=q4_lite`,
`STRATA_BUILD_POLY=ON`, `STRATA_POLY_NEMOCHONK=ON` and CUDA architecture
`86-real` for the 3070 or `120-real` for the other two. Put the executable
and profile in `build/` in a fresh run directory. Place these GGUFs beside
that directory's `build/` folder.

- [Qwen4-35B-A3B AD-IQ2_XS-PLE](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/tree/d6be179a3b6b9611b4a9e220afe36ac774a41db3) in two shards with original filenames.
- [Qwen3.6-35B-A3B MTP UD-Q3_K_M](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/tree/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d) as `q36.gguf`.
- [LFM2.5-24B-A2B UD-Q4_K_XL](https://huggingface.co/unsloth/LFM2.5-24B-A2B-GGUF/tree/aacc77834f6aa568c93b4dbd6d295059736be98c) as `lfm.gguf` for the 3070.

From the run directory invoke `python3 /path/to/bench.py q4`, then use
`q36` or `lfm` for the other models. Keep [bench.py](bench.py) in the
repository for its [prompt generator](../2026-12-29-memory-speed/measure.py).
For the 5060 Ti partial-cache comparison use a separate directory and
`EXPERT_CAP=4776 python3 /path/to/bench.py q4`. The harness skips existing
JSON files. The [summary script](summary.py) reads directories with a
`hardware.txt` record. Use a name ending in `-capped` for the Qwen4-only run.
