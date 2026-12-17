# Qwen4-35B-A3B IQ2_XS on CUDA · Atomic Engine r7 and Auto 3

Measured on 17 December 2026. Each GPU ran three 8,192-token prompts three times on each build, for 72 completed requests. The two configurations used the same target file on each machine.

- **r7** used the [published CUDA worker](https://github.com/AtomicBot-ai/atomic-engine/releases/tag/atomic-v0.1.66-r7) from `a03c157fe`. The [Atomic Chat production manifest](https://github.com/AtomicBot-ai/atomic-chat-conf/blob/main/backends/atomic-engine-manifest.json) listed this version for Core 0.26.0 and up on the test date. Default settings selected embedded MTP and BasinKV.
- **Auto 3** used `bbb9c2547` with `--spec-auto`, a Q4_0 DFlash2 draft loaded from a directory and the [expert placement profile](../../../terminal/data/profiles/qwen4exp-40x256.prof). The worker chose the decoding mode, KV layout and memory settings. [Launch instructions](../../../README.md#qwen4-auto-3) cover both platforms.

These results measure the combined effect of the new build and configuration. They include the effect of making DFlash2 available, changing the initial expert placement and letting the worker choose its settings. The comparison cannot isolate the contribution of any one change.

## Generation speed

For each GPU, divide 1,152 output intervals by their combined decode time. This gives slower requests their full weight. The last column shows how many of the nine requests reached 100 tokens/s. Arrows run from r7 to Auto 3 throughout.

| GPU | r7 (tok/s) | Auto 3 (tok/s) | Change | Runs ≥100 tok/s (out of 9) |
| --- | ---: | ---: | ---: | ---: |
| RTX 4070 Laptop 8 GB | 59.72 | 91.00 | +52.4% | 0 → 5 |
| RTX 4060 Ti 16 GB | 106.21 | 122.04 | +14.9% | 6 → 8 |
| RTX 4070 12 GB | 113.23 | 134.60 | +18.9% | 6 → 8 |
| RTX 3090 24 GB | 137.64 | 190.66 | +38.5% | 9 → 9 |

Auto 3 was faster in 32 of 36 pairs. It reached 100 tokens/s in 30 requests, up from 21 on r7. On the 4060 Ti, the event log went from 115.99 to 114.50 tokens/s. The highest Auto 3 result was 234.62 tokens/s on the RTX 3090 with Python.

## Prompt processing and total time

Lower times are better. The prompt rate uses total input tokens divided by total prompt time. Prompt plus decode is the average of each worker's two reported phases, reconstructed from rounded rates. Process time is the mean wall time of starting the executable, loading the model, answering one request and exiting. The process measurement also includes launch overhead and any effect of the OS file cache. On the 3090, Auto 3 finished prompt processing and generation sooner, but starting a new process for each request made the overall run slower.

| GPU | Prompt (tok/s) | Prompt + decode (s) | Time change | Process (s) |
| --- | ---: | ---: | ---: | ---: |
| RTX 4070 Laptop 8 GB | 1585 → 1379 | 7.313 → 7.347 | +0.5% | 15.811 → 18.130 |
| RTX 4060 Ti 16 GB | 2136 → 2528 | 5.041 → 4.289 | −14.9% | 7.579 → 7.584 |
| RTX 4070 12 GB | 1623 → 2833 | 6.179 → 3.843 | −37.8% | 16.901 → 15.595 |
| RTX 3090 24 GB | 3576 → 3742 | 3.221 → 2.861 | −11.2% | 5.200 → 5.451 |

On the laptop, average decode time fell from 2.143 s to 1.407 s while prompt time rose from 5.169 s to 5.941 s. Longer answers and reused prompts may shift that balance. This run started a new process for each prompt and disabled prompt and conversation caches.

## By prompt

Each row combines the three repeats of one prompt. The decode change uses pooled speeds. The median gives the middle of the three individual speeds.

| GPU | Prompt | Decode (tok/s) | Change | Median (tok/s) | Runs ≥100 (out of 3) | Prompt + decode (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4070 Laptop 8 GB | Python | 64.01 → 100.84 | +57.5% | 65.76 → 102.56 | 0 → 2 | 7.21 → 7.21 |
| RTX 4070 Laptop 8 GB | Event log | 66.52 → 106.14 | +59.5% | 66.49 → 107.39 | 0 → 3 | 7.04 → 6.95 |
| RTX 4070 Laptop 8 GB | Technical manual | 51.07 → 73.38 | +43.7% | 50.35 → 73.78 | 0 → 0 | 7.69 → 7.88 |
| RTX 4060 Ti 16 GB | Python | 124.17 → 162.53 | +30.9% | 124.11 → 159.62 | 3 → 3 | 4.90 → 4.06 |
| RTX 4060 Ti 16 GB | Event log | 115.99 → 114.50 | −1.3% | 115.91 → 114.96 | 3 → 3 | 4.89 → 4.28 |
| RTX 4060 Ti 16 GB | Technical manual | 86.43 → 103.14 | +19.3% | 86.42 → 106.48 | 0 → 2 | 5.33 → 4.53 |
| RTX 4070 12 GB | Python | 137.89 → 190.32 | +38.0% | 137.37 → 188.14 | 3 → 3 | 6.49 → 3.62 |
| RTX 4070 12 GB | Event log | 112.03 → 128.90 | +15.1% | 112.05 → 138.33 | 3 → 3 | 4.84 → 3.72 |
| RTX 4070 12 GB | Technical manual | 96.94 → 107.81 | +11.2% | 96.94 → 112.86 | 0 → 2 | 7.21 → 4.19 |
| RTX 3090 24 GB | Python | 126.76 → 224.96 | +77.5% | 126.60 → 234.16 | 3 → 3 | 3.32 → 2.77 |
| RTX 3090 24 GB | Event log | 175.12 → 194.87 | +11.3% | 175.36 → 195.49 | 3 → 3 | 2.99 → 2.81 |
| RTX 3090 24 GB | Technical manual | 122.01 → 162.39 | +33.1% | 121.81 → 177.90 | 3 → 3 | 3.35 → 3.00 |

## Individual repeats

All rates below are generated tokens/s as reported by the single-request worker. The mode column lists the three Auto 3 choices in the same order.

| GPU | Prompt | Run 1 | Run 2 | Run 3 | Auto 3 modes in order |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 4070 Laptop 8 GB | Python | 67.13 → 93.11 | 65.76 → 107.99 | 59.64 → 102.56 | DFlash2, DFlash2, DFlash2 |
| RTX 4070 Laptop 8 GB | Event log | 65.48 → 107.52 | 66.49 → 107.39 | 67.64 → 103.60 | DFlash2, DFlash2, DFlash2 |
| RTX 4070 Laptop 8 GB | Technical manual | 53.63 → 73.78 | 49.42 → 71.79 | 50.35 → 74.63 | DFlash2, DFlash2, MTP |
| RTX 4060 Ti 16 GB | Python | 124.38 → 159.62 | 124.11 → 168.75 | 124.03 → 159.56 | DFlash2, DFlash2, DFlash2 |
| RTX 4060 Ti 16 GB | Event log | 116.18 → 115.23 | 115.91 → 114.96 | 115.87 → 113.32 | DFlash2, DFlash2, MTP |
| RTX 4060 Ti 16 GB | Technical manual | 86.48 → 97.00 | 86.38 → 106.48 | 86.42 → 106.53 | DFlash2, MTP, MTP |
| RTX 4070 12 GB | Python | 137.37 → 196.05 | 139.00 → 188.14 | 137.31 → 187.02 | DFlash2, DFlash2, DFlash2 |
| RTX 4070 12 GB | Event log | 112.13 → 138.33 | 112.05 → 148.22 | 111.91 → 107.54 | DFlash2, DFlash2, Native |
| RTX 4070 12 GB | Technical manual | 96.92 → 112.86 | 96.96 → 98.70 | 96.94 → 113.18 | DFlash2, MTP, DFlash2 |
| RTX 3090 24 GB | Python | 127.31 → 208.22 | 126.60 → 234.62 | 126.36 → 234.16 | DFlash2, MTP, MTP |
| RTX 3090 24 GB | Event log | 175.68 → 195.49 | 175.36 → 195.72 | 174.32 → 193.41 | DFlash2, DFlash2, MTP |
| RTX 3090 24 GB | Technical manual | 122.59 → 138.00 | 121.81 → 178.37 | 121.63 → 177.90 | DFlash2, MTP, MTP |

## Auto 3 settings

| GPU | Threads | Prompt batch | Reserve (MiB) | Window cap | KV choices | Decoding choices |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4070 Laptop 8 GB | 13 | 256 | 1280 | 6 | 1 × BasinKV, 8 × FP16 | 8 × DFlash2, 1 × MTP |
| RTX 4060 Ti 16 GB | 15 | 512 | 1024 | 8 | 9 × FP16 | 6 × DFlash2, 3 × MTP |
| RTX 4070 12 GB | 15 | 512 | 1024 | 6 | 9 × FP16 | 7 × DFlash2, 1 × MTP, 1 × Native |
| RTX 3090 24 GB | 30 | 512 | 1024 | 8 | 9 × FP16 | 4 × DFlash2, 5 × MTP |

## Method and limitations

- Windows used a Legion with a Core i7-14700HX, 64 GB of RAM and RTX 4070 Laptop. Linux used a Ryzen 9 5950X with RTX 4060 Ti, a 3950X with RTX 4070 and a 7950X with RTX 3090. The rented machines had different CPU quotas. Compare builds within each row.
- Windows used the original single-file IQ2_XS GGUF. The Linux hosts used the same target tensors with a different embedded MTP head. The two builds on a given host used byte-identical GGUF files. The Windows worker binaries used the same installed CUDA 13 libraries. Linux r7 used its packaged CUDA libraries.
- The inputs were Python source, an event log and a technical manual. The order was Python, log, manual / log, manual, Python / manual, Python, log. The Auto 3 timing directory was empty before the first request on each machine and carried forward across all nine requests. The expert placement profile is a separate, fixed input.
- Eight Auto 3 requests ran before the first r7 request on their respective hosts (two on the laptop, one on the 4060 Ti, two on the 4070 and three on the 3090). They stayed in order with their original profiles. Five preliminary requests on a different development build were excluded. The remaining requests alternated build order within each machine where possible. See [pair order and output comparisons](pairs.csv).
- The common counter is the worker's `generated … tok/s` value. Both revisions use 128 intervals for a 129-token answer, excluding prompt processing. Per-token debug timings were collected on Auto 3 only and are excluded from the comparison. The table uses elapsed time reconstructed from the common rates rounded to two decimals.
- The two workers produced identical token IDs in 0 of 36 pairs. Greedy decoding can still yield different continuations when attention precision, expert placement or verification width changes. This is a throughput comparison. It does not evaluate answer quality. Three repeats of a single prompt per category give limited evidence about other workloads.

## Reproducing the settings

Use a separate working directory for each build. Set `worker` to the corresponding executable, `model` to the target GGUF and `input` to a comma-separated file of 8,192 token IDs. Set `draft` to the DFlash2 directory and `profile` to a fresh timing directory shared across the nine Auto 3 processes. Place `qwen4exp-40x256.prof` next to the Auto 3 executable. Use the same model and token IDs in each pair.

```sh
# r7, default CUDA settings
"$worker" --model "$model" --max-context 8448 --tokens "@$input" \
  --max-new 129 --temperature 0 --prompt-cache 0 --conversation-cache-mib 0

# Auto 3
"$worker" --spec-auto --model "$model" --qwen4-dflash2 "$draft" \
  --spec-auto-dir "$profile" --max-context 8448 --tokens "@$input" \
  --max-new 129 --temperature 0 --prompt-cache 0 --conversation-cache-mib 0
```

[Individual measurements](runs.csv) · [Paired comparisons](pairs.csv) · [Aggregates](summary.csv) · [SHA-256 checksums](checksums.json)
