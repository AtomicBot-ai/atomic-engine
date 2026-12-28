# NemoChonk Nano 95B A7B Preview — second CUDA round, 28 December 2026

We rebuilt PolyStrata from one source snapshot on four Vast.ai GPUs. Each host
ran IQ2_M and MXFP4_MOE with the same executable. The experimental options
below were enabled. Round 1 is the [first combined build](../README.md).
We reused the same day's Strata 464a7bde and llama.cpp b13747 results on the
same machines. Strata rejected IQ2_M in the [original comparison](../README.md#iq2_m-before-optimization).

After 4,096 input tokens, Round 2 had the highest median generation speed in all
eight comparisons. Prompt processing was fastest in five. Strata still processed
MXFP4_MOE prompts faster on the 3090. llama.cpp processed long IQ2_M prompts
faster on the 48 GB 4090 and the 5090. At 512 tokens, Strata also generated
faster on the 24 GB 4090 with MXFP4_MOE.

## Time to receive all 128 tokens

Each cell shows median seconds for **512 / 4096** input tokens. Lower is better.
For each request we used `ttft_ms / 1000 + 127 / wall_tps` before taking the
median. This includes client overhead from local HTTP for llama.cpp and pipes
for the other engines. It excludes server startup and model loading.

| Model | RTX | Round 1 | Round 2 | Strata | llama.cpp |
|:---|:---|---:|---:|---:|---:|
| IQ2_M | 3090 24 GB | 3.406 / 14.834 | 1.751 / 4.621 | — | 2.978 / 7.397 |
| IQ2_M | 4090 24 GB | 2.774 / 11.180 | 1.398 / 2.679 | — | 3.496 / 8.816 |
| IQ2_M | 4090 48 GB | 1.381 / 4.247 | 1.131 / 2.414 | — | 1.237 / 2.415 |
| IQ2_M | 5090 32 GB | 1.226 / 4.559 | 0.878 / 2.352 | — | 1.261 / 2.344 |
| MXFP4_MOE | 3090 24 GB | 3.051 / 11.398 | 2.798 / 8.828 | 2.664 / 6.353 | 5.195 / 16.082 |
| MXFP4_MOE | 4090 24 GB | 3.337 / 6.119 | 3.066 / 5.081 | 2.319 / 5.692 | 5.931 / 17.640 |
| MXFP4_MOE | 4090 48 GB | 1.330 / 2.220 | 1.217 / 2.090 | 3.193 / 6.188 | 2.634 / 4.162 |
| MXFP4_MOE | 5090 32 GB | 1.869 / 2.818 | 1.190 / 2.133 | 1.341 / 2.509 | 2.440 / 6.721 |

With IQ2_M at 4,096 tokens, the 48 GB 4090 and 5090 finished within 10 ms of
llama.cpp. Their higher generation rates offset most or all of the extra time
to the first token. Small differences are uncertain with three prompts.

## Reading the measurements

**TTFT** is client time to the first token in milliseconds. **pp** and **tg**
are engine-reported prompt and generation rates in tokens/s. Each column is
a separate median of three different requests. Click a build name for raw data.
The matching `.stderr` file records the Round 2 execution plan.

## IQ2_M

| RTX | Build | 512 TTFT | 512 pp | 512 tg | 4096 TTFT | 4096 pp | 4096 tg |
|:---|:---|---:|---:|---:|---:|---:|---:|
| 3090 24 GB | [Round 1](../combined/3090/iq/combined.jsonl) | 1715.98 | 298.40 | 73.15 | 12935.08 | 316.67 | 66.86 |
| 3090 24 GB | [Round 2](3090/iq.jsonl) | 392.93 | 1303.46 | 93.51 | 3163.71 | 1294.81 | 86.97 |
| 3090 24 GB | [llama.cpp](../combined/3090/iq/llama.jsonl) | 772.09 | 664.32 | 57.56 | 5157.43 | 794.68 | 56.68 |
| 4090 24 GB | [Round 1](../combined/4090-24/iq/combined.jsonl) | 1309.89 | 390.93 | 86.73 | 9583.56 | 427.41 | 79.58 |
| 4090 24 GB | [Round 2](4090-24/iq.jsonl) | 276.96 | 1849.71 | 113.31 | 1493.91 | 2742.18 | 107.15 |
| 4090 24 GB | [llama.cpp](../g409024/llama.jsonl) | 874.05 | 586.41 | 48.32 | 6096.47 | 672.07 | 46.47 |
| 4090 48 GB | [Round 1](../combined/4090-48/iq/combined.jsonl) | 390.90 | 1310.47 | 128.30 | 3191.16 | 1283.77 | 120.22 |
| 4090 48 GB | [Round 2](4090-48/iq.jsonl) | 168.19 | 3047.62 | 131.84 | 1381.47 | 2965.97 | 123.09 |
| 4090 48 GB | [llama.cpp](../g4090/llama.jsonl) | 195.79 | 2635.82 | 122.00 | 1336.46 | 3072.10 | 117.64 |
| 5090 32 GB | [Round 1](../combined/5090/iq/combined.jsonl) | 460.23 | 1113.04 | 165.86 | 3707.01 | 1105.12 | 148.75 |
| 5090 32 GB | [Round 2](5090/iq.jsonl) | 172.83 | 2966.40 | 180.01 | 1492.88 | 2744.39 | 148.80 |
| 5090 32 GB | [llama.cpp](../combined/5090/iq/llama.jsonl) | 239.20 | 2156.77 | 126.14 | 1387.13 | 2959.34 | 132.76 |

## MXFP4_MOE

| RTX | Build | 512 TTFT | 512 pp | 512 tg | 4096 TTFT | 4096 pp | 4096 tg |
|:---|:---|---:|---:|---:|---:|---:|---:|
| 3090 24 GB | [Round 1](../combined/3090/mx/combined.jsonl) | 1510.20 | 339.05 | 82.44 | 9747.06 | 420.24 | 77.48 |
| 3090 24 GB | [Round 2](3090/mx.jsonl) | 1269.51 | 403.34 | 83.09 | 7186.49 | 569.97 | 77.59 |
| 3090 24 GB | [Strata](../combined/3090/mx/strata.jsonl) | 831.02 | 620.79 | 69.29 | 4281.71 | 958.18 | 59.47 |
| 3090 24 GB | [llama.cpp](../combined/3090/mx/llama.jsonl) | 1947.09 | 263.11 | 39.10 | 12839.84 | 319.06 | 39.17 |
| 4090 24 GB | [Round 1](../combined/4090-24/mx/combined.jsonl) | 1769.15 | 289.43 | 81.00 | 4422.17 | 926.30 | 74.03 |
| 4090 24 GB | [Round 2](4090-24/mx.jsonl) | 1493.63 | 342.84 | 80.76 | 3373.91 | 1214.13 | 74.19 |
| 4090 24 GB | [Strata](../g409024/mx/strata.jsonl) | 791.49 | 651.57 | 83.14 | 3965.02 | 1034.73 | 72.88 |
| 4090 24 GB | [llama.cpp](../g409024/mx/llama.jsonl) | 1955.05 | 261.96 | 31.94 | 13600.07 | 301.20 | 31.77 |
| 4090 48 GB | [Round 1](../combined/4090-48/mx/combined.jsonl) | 195.31 | 2624.30 | 112.08 | 1009.82 | 4057.45 | 104.85 |
| 4090 48 GB | [Round 2](4090-48/mx.jsonl) | 193.57 | 2648.73 | 124.07 | 1000.82 | 4093.95 | 116.58 |
| 4090 48 GB | [Strata](../g4090/mx/strata.jsonl) | 912.94 | 563.57 | 55.69 | 4705.47 | 871.44 | 81.89 |
| 4090 48 GB | [llama.cpp](../g4090/mx/llama.jsonl) | 337.85 | 1522.98 | 56.17 | 2067.88 | 1983.39 | 60.63 |
| 5090 32 GB | [Round 1](../combined/5090/mx/combined.jsonl) | 317.76 | 1612.09 | 81.89 | 1219.86 | 3362.06 | 79.39 |
| 5090 32 GB | [Round 2](5090/mx.jsonl) | 309.46 | 1655.89 | 144.04 | 1202.75 | 3406.52 | 135.84 |
| 5090 32 GB | [Strata](../combined/5090/mx/strata.jsonl) | 445.71 | 1159.18 | 135.50 | 1469.94 | 2795.39 | 122.28 |
| 5090 32 GB | [llama.cpp](../combined/5090/mx/llama.jsonl) | 845.68 | 606.12 | 79.66 | 5090.94 | 804.96 | 77.48 |

## What ran

- On both 24 GB cards, IQ2_M used 2,048-token batches with a GPU cache across
  layers. The engine shares expert weights across prompt tokens and transfers
  each missing matrix once per batch. Batched projections and recurrent updates
  keep the reduction order. Cache state matters. For example, [the 24 GB 4090](4090-24/iq.stderr)
  transferred 4,255, 1,668 and 1,440 MiB in the three 512-token requests.
- IQ2_M on the 5090 kept [22,476 MiB of expert weights](5090/iq.stderr) in
  whole layers on the GPU. The GPU selects the experts for those layers.
  On the [48 GB 4090](4090-48/iq.stderr) all 27,888 MiB fit and the batch was 1,024.
- MXFP4_MOE on the 24 GB cards used 4,096-token batches, mapped 45,696 MiB
  of expert weights and started transfers during attention. The engine reads
  cached weights before reusing their slots. We left out the separate Linux HMM experiment.
- MXFP4_MOE on the [48 GB 4090](4090-48/mx.stderr) and [5090](5090/mx.stderr)
  used 2,048-token batches. During generation, the engine can upload selected
  experts from pinned host memory while the CPU processes others.

## Reproduce

Follow the [setup and model checks](../README.md#reproduce) and the
[host and CPU thread settings](../README.md#hosts-thread-counts-and-reproduction).
Use the Nano sources below on top of PolyStrata `7927c244`. Build `strata-poly`
for the host GPU in Release mode. Use fresh output directories and the
[IQ2_M](../bench.py) and [MXFP4_MOE](../mxbench.py) scripts.

```sh
POLY_NANO_IQ_STREAM=1 POLY_NANO_IQ_PREFILL=1 python3 -u bench.py poly
cd mx
ln -s ../bp ../poly .
POLY_NANO_MX_STREAM=1 python3 -u ../mxbench.py poly
```

We checked these SHA-256 digests in `engine/src/poly/` on every host.

```text
ea170957c2bd83af8dcbba3c9dac47ad749e1ba26e1065054119b05b1ee584fd  nemochonk.cu
d056a1133871db0bdee9e3e0ce1e09f8d3506fd35f90b695143c3ad8af060bcc  nemochonk_auto.hpp
601d6c28d4b0d7b587555d85bbd326f60e35df6ae89214fcfdf82541b20c69a8  nemochonk_cpu.cuh
7c0bd28f34ff7b7d64a8dbcc2032f2331774674dc7456786857ae7cf85242695  nemochonk_mx.cuh
```

The scripts used `--auto --no-draft --max-context 8192 --answer-reserve 0`
and temperature zero. Each series started with a 128-input, 16-output warmup
excluded from the medians. Input hashes matched across engines. Round 2 matched
all 6,272 Round 1 output IDs including warmups. This only checks greedy output
on these prompts. Logit equality, draft decoding, longer contexts, low host RAM
and other backends were outside this measurement. The 4090 hosts used different
CPU thread counts across engines, which can affect offload speed.
